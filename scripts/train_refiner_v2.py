#!/usr/bin/env python3
"""Adim 3 (v2): Parazitsiz Kosullu HiFi-GAN Refiner
- Upsample(linear) + Conv1d (ConvTranspose1d checkerboard paraziti yok)
- Multi-Resolution STFT Loss (512, 1024, 2048) + 80-Mel L1 + MPD/MSD GAN
- 2x Tesla T4 GPU (DataParallel) + FP16 Mixed Precision (Tensor Core)
- Daha guclu jenerator (base_ch=512) ve daha uzun kesit (seg_frames=64 ~ 0.68 sn)
"""

import argparse
import datetime
import glob
import json
import os
import random
import tarfile
import time
import urllib.request
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, Dataset


DEFAULT_DATASET_URL = (
    "https://github.com/Aktarya/Seslab/releases/download/"
    "dataset-v1/seslab_vtl_dataset_50m.tar.gz"
)
SR = 24000
HOP_LENGTH = 256
N_FFT = 1024
WIN_LENGTH = 1024
N_MELS = 80


def write_wav_24k(path: str, audio_f32: np.ndarray) -> None:
    arr = np.clip(audio_f32, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=12000.0):
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            fb[m - 1, f_left:f_center] = (np.arange(f_left, f_center) - f_left) / (f_center - f_left)
        if f_right > f_center:
            fb[m - 1, f_center:f_right] = (f_right - np.arange(f_center, f_right)) / (f_right - f_center)
    return torch.from_numpy(fb)


class LogMelExtractor(nn.Module):
    def __init__(self, sr=SR, n_fft=N_FFT, hop=HOP_LENGTH, win=WIN_LENGTH, n_mels=N_MELS):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.register_buffer("mel_fb", build_mel_filterbank(sr, n_fft, n_mels))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            w = wav.float()
            pad = (self.n_fft - self.hop) // 2
            wav_p = F.pad(w.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            spec = torch.stft(
                wav_p,
                n_fft=self.n_fft,
                hop_length=self.hop,
                win_length=self.win,
                window=self.window,
                center=False,
                return_complex=True,
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
            mel = torch.matmul(self.mel_fb, mag)
            return torch.log(torch.clamp(mel, min=1e-5))


class MultiResSTFTLoss(nn.Module):
    """512, 1024, 2048 cozunurluklerinde spektral yakinsama + log-genlik L1 kaybi."""

    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(128, 256, 512), win_lengths=(512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p = pred.float()
            t = target.float()
            total = 0.0
            for i, (n_fft, hop, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                win = getattr(self, f"win_{i}")
                sp = torch.stft(p, n_fft, hop, wl, window=win, return_complex=True)
                st = torch.stft(t, n_fft, hop, wl, window=win, return_complex=True)
                mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
                mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)
                sc_loss = torch.norm(mt - mp, p="fro") / (torch.norm(mt, p="fro") + 1e-7)
                log_loss = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
                total = total + (sc_loss + log_loss)
            return total / len(self.fft_sizes)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=(kernel_size * d - d) // 2))
            for d in dilations
        ])
        self.convs2 = nn.ModuleList([
            weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=(kernel_size - 1) // 2))
            for _ in dilations
        ])

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            xt = c2(xt)
            x = x + xt
        return x


class CleanHiFiGANGeneratorV2(nn.Module):
    """Upsample(linear) + Conv1d tabanli parazitsiz jenerator (base_ch=512)."""

    def __init__(self, in_channels: int = 110, base_ch: int = 512):
        super().__init__()
        self.conv_pre = weight_norm(nn.Conv1d(in_channels, base_ch, 7, 1, padding=3))
        upsample_rates = [8, 8, 2, 2]  # 8*8*2*2 = 256 = HOP_LENGTH
        conv_kernels = [15, 15, 5, 5]
        res_kernels = [3, 7, 11]

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = base_ch
        for u, k in zip(upsample_rates, conv_kernels):
            next_ch = ch // 2
            self.ups.append(nn.Sequential(
                nn.Upsample(scale_factor=u, mode="linear", align_corners=False),
                weight_norm(nn.Conv1d(ch, next_ch, k, 1, padding=k // 2)),
            ))
            for rk in res_kernels:
                self.resblocks.append(ResBlock1D(next_ch, rk, (1, 3, 5)))
            ch = next_ch
        self.num_kernels = len(res_kernels)
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, x):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = 0
            for j in range(self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x, 0.1)
        x = self.conv_post(x)
        return torch.tanh(x)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1), padding=(2, 0))),
            weight_norm(nn.Conv2d(512, 512, (5, 1), (1, 1), padding=(2, 0))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(512, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, f_rs, f_gs = [], [], [], []
        for d in self.discs:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_d_rs.append(yr)
            y_d_gs.append(yg)
            f_rs.append(fr)
            f_gs.append(fg)
        return y_d_rs, y_d_gs, f_rs, f_gs


class ScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv1d(1, 64, 15, 1, padding=7)),
            weight_norm(nn.Conv1d(64, 128, 41, 2, groups=4, padding=20)),
            weight_norm(nn.Conv1d(128, 256, 41, 2, groups=16, padding=20)),
            weight_norm(nn.Conv1d(256, 512, 41, 4, groups=16, padding=20)),
            weight_norm(nn.Conv1d(512, 512, 5, 1, padding=2)),
        ])
        self.conv_post = weight_norm(nn.Conv1d(512, 1, 3, 1, padding=1))

    def forward(self, x):
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList([ScaleDiscriminator(), ScaleDiscriminator(), ScaleDiscriminator()])
        self.pools = nn.ModuleList([nn.AvgPool1d(4, 2, padding=2), nn.AvgPool1d(4, 2, padding=2)])

    def forward(self, y, y_hat):
        y_d_rs, y_d_gs, f_rs, f_gs = [], [], [], []
        for i, d in enumerate(self.discs):
            if i > 0:
                y = self.pools[i - 1](y)
                y_hat = self.pools[i - 1](y_hat)
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_d_rs.append(yr)
            y_d_gs.append(yg)
            f_rs.append(fr)
            f_gs.append(fg)
        return y_d_rs, y_d_gs, f_rs, f_gs


def feature_loss(fmap_r, fmap_g):
    loss = 0.0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl.detach() - gl))
    return loss * 2.0


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0.0
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(dg ** 2)
    return loss


def generator_loss(disc_outputs):
    loss = 0.0
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg) ** 2)
    return loss


class SeslabNPZDataset(Dataset):
    def __init__(self, clip_paths, m_mean, m_std, seg_frames=64):
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.m_mean = m_mean.astype(np.float32)
        self.m_std = m_std.astype(np.float32)
        self.items = []
        for p in clip_paths:
            d = np.load(p)
            real = d["real_int16"].astype(np.float32) / 32768.0
            vtl = d["vtl_int16"].astype(np.float32) / 32768.0
            mot = d["motor30_f16"].astype(np.float32)
            n_f = min(len(mot), len(real) // HOP_LENGTH, len(vtl) // HOP_LENGTH)
            if n_f >= seg_frames + 2:
                self.items.append((real[: n_f * HOP_LENGTH], vtl[: n_f * HOP_LENGTH], mot[:n_f]))

    def __len__(self):
        return len(self.items) * 6

    def __getitem__(self, idx):
        real, vtl, mot = self.items[idx % len(self.items)]
        n_f = len(mot)
        start_f = random.randint(0, n_f - self.seg_frames)
        s0 = start_f * HOP_LENGTH
        s1 = s0 + self.seg_samples
        real_seg = real[s0:s1]
        vtl_seg = vtl[s0:s1]
        mot_seg = (mot[start_f : start_f + self.seg_frames] - self.m_mean) / self.m_std
        return (
            torch.from_numpy(vtl_seg.copy()),
            torch.from_numpy(mot_seg.T.copy()),
            torch.from_numpy(real_seg.copy()),
        )


def compute_motor_stats(clip_paths):
    sums = np.zeros(30, dtype=np.float64)
    sq_sums = np.zeros(30, dtype=np.float64)
    count = 0
    for p in clip_paths:
        m = np.load(p)["motor30_f16"].astype(np.float64)
        sums += m.sum(axis=0)
        sq_sums += (m ** 2).sum(axis=0)
        count += len(m)
    mean = sums / max(1, count)
    std = np.sqrt(np.maximum(sq_sums / max(1, count) - mean ** 2, 1e-6))
    return mean.astype(np.float32), std.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--data-dir", default="work_train_data")
    parser.add_argument("--out-dir", default="out_refiner_v2")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seg-frames", type=int, default=64)
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if n_gpus else "CPU"
    batch_size = args.batch_size if n_gpus >= 2 else min(args.batch_size, 24)
    print(f"Device: {device} ({gpu_name}) | batch_size={batch_size} | seg_frames={args.seg_frames} | FP16={use_cuda}", flush=True)

    # 1) Veri paketini indir ve ac
    clips_dir = os.path.join(args.data_dir, "clips")
    if not os.path.isdir(clips_dir) or not glob.glob(os.path.join(clips_dir, "*.npz")):
        tar_path = os.path.join(args.data_dir, "dataset.tar.gz")
        req = urllib.request.Request(args.dataset_url, headers={"User-Agent": "Seslab-Refiner-V2"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tar_path, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(args.data_dir)
        os.remove(tar_path)

    all_clips = sorted(glob.glob(os.path.join(clips_dir, "*.npz")))
    if len(all_clips) < 5:
        raise RuntimeError(f"Yetersiz klip sayisi: {len(all_clips)}")

    val_clips = all_clips[-6:]
    train_clips = all_clips[:-6]
    m_mean, m_std = compute_motor_stats(train_clips)
    train_ds = SeslabNPZDataset(train_clips, m_mean, m_std, seg_frames=args.seg_frames)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=use_cuda)

    mel_fn = LogMelExtractor().to(device)
    mrstft_fn = MultiResSTFTLoss().to(device)
    gen = CleanHiFiGANGeneratorV2(in_channels=N_MELS + 30, base_ch=512).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    if n_gpus >= 2:
        gen = nn.DataParallel(gen)
        mpd = nn.DataParallel(mpd)
        msd = nn.DataParallel(msd)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), lr=args.lr, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.998)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.998)

    scaler_g = torch.amp.GradScaler("cuda", enabled=use_cuda)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_cuda)

    mel_hist, stft_hist = [], []
    print(f"Training v2: {len(train_clips)} train clips, {len(val_clips)} val clips, {args.epochs} epochs", flush=True)

    for epoch in range(1, args.epochs + 1):
        gen.train()
        mpd.train()
        msd.train()
        ep_mel, ep_stft, steps = 0.0, 0.0, 0

        for vtl_wav, mot30, real_wav in loader:
            vtl_wav = vtl_wav.to(device, non_blocking=True)
            mot30 = mot30.to(device, non_blocking=True)
            real_wav = real_wav.to(device, non_blocking=True)

            with torch.no_grad():
                vtl_mel = mel_fn(vtl_wav)[:, :, : args.seg_frames]
                real_mel = mel_fn(real_wav)[:, :, : args.seg_frames]
            cond = torch.cat([vtl_mel, mot30], dim=1)
            real_wav_c = real_wav.unsqueeze(1)

            # 1) Discriminator step (FP16)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                fake_wav = gen(cond)
                y_df_r, y_df_g, _, _ = mpd(real_wav_c, fake_wav.detach())
                y_ds_r, y_ds_g, _, _ = msd(real_wav_c, fake_wav.detach())
                loss_d = discriminator_loss(y_df_r, y_df_g) + discriminator_loss(y_ds_r, y_ds_g)
            scaler_d.scale(loss_d).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            # 2) Generator step (FP16 + FP32 STFT/Mel)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                y_df_r, y_df_g, f_df_r, f_df_g = mpd(real_wav_c, fake_wav)
                y_ds_r, y_ds_g, f_ds_r, f_ds_g = msd(real_wav_c, fake_wav)
                loss_fm = feature_loss(f_df_r, f_df_g) + feature_loss(f_ds_r, f_ds_g)
                loss_adv = generator_loss(y_df_g) + generator_loss(y_ds_g)
            fake_mel = mel_fn(fake_wav.squeeze(1))[:, :, : args.seg_frames]
            loss_mel = F.l1_loss(fake_mel, real_mel)
            loss_stft = mrstft_fn(fake_wav.squeeze(1), real_wav)
            loss_g = (loss_mel * 45.0) + (loss_stft * 10.0) + loss_fm + loss_adv
            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            steps += 1

        sched_g.step()
        sched_d.step()
        mel_hist.append(ep_mel / max(1, steps))
        stft_hist.append(ep_stft / max(1, steps))
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Epoch {epoch:3d}/{args.epochs} | Mel={mel_hist[-1]:.4f} | MR-STFT={stft_hist[-1]:.4f} | VRAM={vram_gb:.2f}GB", flush=True)

    # 3) Gorulmemis dogrulama klibi uzerinde test
    raw_gen = gen.module if isinstance(gen, nn.DataParallel) else gen
    raw_gen.eval()
    val_d = np.load(val_clips[0])
    v_real = val_d["real_int16"].astype(np.float32) / 32768.0
    v_vtl = val_d["vtl_int16"].astype(np.float32) / 32768.0
    v_mot = val_d["motor30_f16"].astype(np.float32)
    n_vf = min(len(v_mot), len(v_real) // HOP_LENGTH, len(v_vtl) // HOP_LENGTH)
    v_real = v_real[: n_vf * HOP_LENGTH]
    v_vtl = v_vtl[: n_vf * HOP_LENGTH]
    v_mot_n = ((v_mot[:n_vf] - m_mean) / m_std).T

    with torch.no_grad():
        vt_t = torch.from_numpy(v_vtl).unsqueeze(0).to(device)
        vm_t = torch.from_numpy(v_mot_n).unsqueeze(0).to(device)
        v_mel = mel_fn(vt_t)[:, :, :n_vf]
        v_cond = torch.cat([v_mel, vm_t], dim=1)
        v_out = raw_gen(v_cond).squeeze().cpu().numpy()

        r_mel = mel_fn(torch.from_numpy(v_real).unsqueeze(0).to(device))[:, :, :n_vf]
        o_mel = mel_fn(torch.from_numpy(v_out).unsqueeze(0).to(device))[:, :, :n_vf]
        val_vtl_mel = float(F.l1_loss(v_mel, r_mel).item())
        val_ref_mel = float(F.l1_loss(o_mel, r_mel).item())

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_vtl_girdi.wav"), v_vtl)
    write_wav_24k(os.path.join(args.out_dir, "val_refiner_v2_cikti.wav"), v_out)

    ckpt_path = os.path.join(args.out_dir, "refiner_v2_gen.pt")
    torch.save({
        "arch": "CleanHiFiGANGeneratorV2",
        "state_dict": raw_gen.cpu().state_dict(),
        "m_mean": m_mean,
        "m_std": m_std,
        "sr": SR,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "in_channels": N_MELS + 30,
        "base_ch": 512,
    }, ckpt_path)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(mel_hist, color="#134e4a", linewidth=2.0, label="Mel L1 Kaybi")
    ax.plot(stft_hist, color="#c2410c", linewidth=1.6, linestyle="--", label="Multi-Res STFT Kaybi")
    ax.set_title(f"Adim 3 (v2) Refiner ({args.epochs} Epoch | Val Mel: {val_vtl_mel:.3f} -> {val_ref_mel:.3f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Kayip")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_v2_loss_grafik.png"), dpi=140)
    plt.close(fig)

    vram_peak = round((torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if use_cuda else 0.0
    dt_min = round((time.perf_counter() - t0) / 60.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "v2 (Upsample+Conv1d + MR-STFT + FP16 + 2xT4 + base_ch=512)",
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": vram_peak,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "seg_frames": args.seg_frames,
        "final_train_mel_l1": round(mel_hist[-1], 4),
        "final_train_mrstft": round(stft_hist[-1], 4),
        "val_vtl_mel_l1": round(val_vtl_mel, 4),
        "val_refiner_mel_l1": round(val_ref_mel, 4),
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": dt_min,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE V2:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
