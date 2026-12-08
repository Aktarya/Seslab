#!/usr/bin/env python3
"""Adim 3 (v3): Vocos-Pro Refiner (Residual STFT + AdaLN 30-Param + MRD/MPD + EMA + Warmup)
- Upsampling yok -> 8.6-12 kHz checkerboard paraziti yapisal olarak sifir
- Residual Log-Magnitude (VTL spektrumunun ustune insan dokusu farki) + Faz tahmini -> iSTFT
- AdaLN ile 30 dinamik VTL parametresi her ConvNeXt1D bloguna enjekte edilir
- dim=768, 12 blok (~25M param), seg_frames=96 (~1.02 sn), batch_size=64 (2x T4 + FP16)
- MRD (2D Multi-Resolution Spectrogram Discriminator) + MPD (Multi-Period Discriminator)
- Ilk 10 epoch Mel+MR-STFT isinma (warmup) + EMA (0.999) + 85 dk guvenli kayit siniri
"""

import argparse
import copy
import datetime
import glob
import json
import math
import gc
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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


DEFAULT_DATASET_V2 = (
    "https://github.com/Aktarya/Seslab/releases/download/"
    "dataset-v2/seslab_vtl_dataset_50m_pro.tar.gz"
)
DEFAULT_DATASET_V1 = (
    "https://github.com/Aktarya/Seslab/releases/download/"
    "dataset-v1/seslab_vtl_dataset_50m.tar.gz"
)
SR = 24000
HOP_LENGTH = 256
N_FFT = 1024
WIN_LENGTH = 1024
N_MELS = 80
N_FREQ = N_FFT // 2 + 1  # 513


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
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            fb[m - 1, fl:fc] = (np.arange(fl, fc) - fl) / (fc - fl)
        if fr > fc:
            fb[m - 1, fc:fr] = (fr - np.arange(fc, fr)) / (fr - fc)
    return torch.from_numpy(fb)


class STFTAndMel(nn.Module):
    def __init__(self, sr=SR, n_fft=N_FFT, hop=HOP_LENGTH, win=WIN_LENGTH, n_mels=N_MELS):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.register_buffer("mel_fb", build_mel_filterbank(sr, n_fft, n_mels))

    def stft_mag(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            w = wav.float()
            spec = torch.stft(w, self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mag = self.stft_mag(wav)
        mel = torch.matmul(self.mel_fb, mag)
        return torch.log(torch.clamp(mel, min=1e-5))

    def istft(self, log_mag: torch.Tensor, phase_cos: torch.Tensor, phase_sin: torch.Tensor, length: int) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            mag = torch.exp(torch.clamp(log_mag.float(), min=-11.5, max=4.5))
            norm = torch.sqrt(phase_cos.float().pow(2) + phase_sin.float().pow(2) + 1e-7)
            real = mag * (phase_cos.float() / norm)
            imag = mag * (phase_sin.float() / norm)
            spec = torch.complex(real, imag)
            return torch.istft(spec, self.n_fft, self.hop, self.win, window=self.window, center=True, length=length)


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(128, 256, 512), win_lengths=(512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p, t = pred.float(), target.float()
            total = 0.0
            for i, (nf, hp, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
                win = getattr(self, f"win_{i}")
                sp = torch.stft(p, nf, hp, wl, window=win, return_complex=True)
                st = torch.stft(t, nf, hp, wl, window=win, return_complex=True)
                mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
                mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)
                sc = torch.norm(mt - mp, p="fro") / (torch.norm(mt, p="fro") + 1e-7)
                lg = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
                total = total + (sc + lg)
            return total / len(self.fft_sizes)


class AdaLNConvNeXtBlock(nn.Module):
    """30 dinamik VTL parametresini AdaLN (gamma, beta) ile her bloga enjekte eden ConvNeXt1D."""

    def __init__(self, dim: int, intermediate_dim: int, cond_dim: int = 30):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.cond_proj = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, dim, T), cond: (B, 30, T)
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)  # (B, T, dim)
        x = self.norm(x)
        gb = self.cond_proj(cond.transpose(1, 2))  # (B, T, 2*dim)
        scale, shift = gb.chunk(2, dim=-1)
        x = x * (1.0 + scale) + shift
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        return residual + x.transpose(1, 2)


class VocosProGenerator(nn.Module):
    """Residual Log-Magnitude + Phase iSTFT Vocos-Pro (~25M param)."""

    def __init__(self, in_channels: int = N_MELS + 30, dim: int = 768, intermediate_dim: int = 2048, num_layers: int = 12):
        super().__init__()
        self.embed = nn.Conv1d(in_channels, dim, kernel_size=7, padding=3)
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList([AdaLNConvNeXtBlock(dim, intermediate_dim, cond_dim=30) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        # Cikis: 513 delta_log_mag + 513 cos(phase) + 513 sin(phase) = 1539
        self.head = nn.Linear(dim, N_FREQ * 3)
        self.stft = STFTAndMel()

    def forward(self, vtl_mel: torch.Tensor, mot30: torch.Tensor, vtl_log_mag: torch.Tensor, wav_len: int) -> torch.Tensor:
        # vtl_mel: (B, 80, T), mot30: (B, 30, T), vtl_log_mag: (B, 513, T)
        x = torch.cat([vtl_mel, mot30], dim=1)
        x = self.embed(x)
        x = self.norm_in(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x, mot30)
        x = self.norm_out(x.transpose(1, 2))
        out = self.head(x).transpose(1, 2)  # (B, 1539, T)
        delta_mag, p_cos, p_sin = out.chunk(3, dim=1)
        # Residual: VTL log-genligi + yumusak sinirli (tanh) insan dokusu farki
        delta_mag = 5.0 * torch.tanh(delta_mag / 5.0)
        log_mag = vtl_log_mag + delta_mag
        wav = self.stft.istft(log_mag, p_cos, p_sin, length=wav_len)
        return torch.clamp(wav, -1.0, 1.0).unsqueeze(1)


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

    def forward(self, y, y_hat, mode: str = "disc"):
        if mode == "disc":
            loss_d = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(y)
                yg, _ = d(y_hat)
                loss_d = loss_d + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return loss_d.unsqueeze(0)
        else:
            loss_adv = y.new_zeros(())
            loss_fm = y.new_zeros(())
            for d in self.discs:
                with torch.no_grad():
                    _, fr = d(y)
                yg, fg = d(y_hat)
                loss_adv = loss_adv + torch.mean((1.0 - yg) ** 2)
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + torch.mean(torch.abs(rl.detach() - gl)) * 2.0
            return loss_adv.unsqueeze(0), loss_fm.unsqueeze(0)


class SpectrogramDiscriminator(nn.Module):
    """2D Spektrogram Ayirt Edicisi (Vocos MRD parcasi)."""

    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(64, 128, (3, 9), stride=(2, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(128, 128, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(128, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        # x: (B, 1, T)
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(x.squeeze(1).float(), self.n_fft, self.hop, self.win, window=self.window, return_complex=True)
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7).unsqueeze(1)
        mag = mag.to(x.dtype)
        fmap = []
        h = mag
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return torch.flatten(h, 1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.discs = nn.ModuleList([SpectrogramDiscriminator(*r) for r in resolutions])

    def forward(self, y, y_hat, mode: str = "disc"):
        if mode == "disc":
            loss_d = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(y)
                yg, _ = d(y_hat)
                loss_d = loss_d + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return loss_d.unsqueeze(0)
        else:
            loss_adv = y.new_zeros(())
            loss_fm = y.new_zeros(())
            for d in self.discs:
                with torch.no_grad():
                    _, fr = d(y)
                yg, fg = d(y_hat)
                loss_adv = loss_adv + torch.mean((1.0 - yg) ** 2)
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + torch.mean(torch.abs(rl.detach() - gl)) * 2.0
            return loss_adv.unsqueeze(0), loss_fm.unsqueeze(0)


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
    def __init__(self, clip_paths, m_mean, m_std, seg_frames=96):
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.m_mean = m_mean.astype(np.float32)
        self.m_std = m_std.astype(np.float32)
        self.items = []
        for p in clip_paths:
            d = np.load(p)
            real_i16 = d["real_int16"]
            vtl_i16 = d["vtl_int16"]
            mot_f16 = d["motor30_f16"]
            n_f = min(len(mot_f16), len(real_i16) // HOP_LENGTH, len(vtl_i16) // HOP_LENGTH)
            if n_f >= seg_frames + 2:
                self.items.append((real_i16[: n_f * HOP_LENGTH].copy(), vtl_i16[: n_f * HOP_LENGTH].copy(), mot_f16[:n_f].copy()))
        # 50dk (~193 klip) -> 6x, 5 saat (~1050 klip) -> 2x
        self.crops_per_clip = 6 if len(self.items) < 400 else 2

    def __len__(self):
        return len(self.items) * self.crops_per_clip

    def __getitem__(self, idx):
        real_i16, vtl_i16, mot_f16 = self.items[idx % len(self.items)]
        n_f = len(mot_f16)
        start_f = random.randint(0, n_f - self.seg_frames)
        s0 = start_f * HOP_LENGTH
        s1 = s0 + self.seg_samples
        real_seg = real_i16[s0:s1].astype(np.float32) / 32768.0
        vtl_seg = vtl_i16[s0:s1].astype(np.float32) / 32768.0
        mot_seg = (mot_f16[start_f : start_f + self.seg_frames].astype(np.float32) - self.m_mean) / self.m_std
        return (
            torch.from_numpy(vtl_seg),
            torch.from_numpy(mot_seg.T.copy()),
            torch.from_numpy(real_seg),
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


def update_ema(ema_model, src_model, decay=0.999):
    with torch.no_grad():
        for ep, sp in zip(ema_model.parameters(), src_model.parameters()):
            ep.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-url", default="")
    parser.add_argument("--dataset-tag", default="")
    parser.add_argument("--data-dir", default="work_vocos_data")
    parser.add_argument("--out-dir", default="out_vocos_pro")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seg-frames", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-minutes", type=float, default=85.0)
    parser.add_argument("--resume-url", default="")
    parser.add_argument("--backup-release", default="")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if n_gpus else "CPU"
    batch_size = args.batch_size if n_gpus >= 2 else min(args.batch_size, 32)
    print(f"Vocos-Pro | Device: {gpu_name} | batch={batch_size} | seg_frames={args.seg_frames} (~{args.seg_frames*HOP_LENGTH/SR:.2f}s)", flush=True)

    # 1) Coklu parca (dataset-5h) veya tekli veri paketi indir
    clips_dir = os.path.join(args.data_dir, "clips")
    used_ds_url = args.dataset_url or args.dataset_tag or DEFAULT_DATASET_V2
    gh_token_env = os.environ.get("GH_TOKEN", "")
    repo_env = os.environ.get("REPO", "Aktarya/Seslab")

    def download_and_extract(url, tag_name=""):
        tp = os.path.join(args.data_dir, "dl_part.tar.gz")
        print(f"Downloading dataset part: {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Seslab-Vocos-Pro"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tp, "wb") as f:
            while True:
                ch = r.read(1024 * 1024)
                if not ch:
                    break
                f.write(ch)
        with tarfile.open(tp, "r:gz") as tf:
            tf.extractall(args.data_dir)
        os.remove(tp)

    if not os.path.isdir(clips_dir) or not glob.glob(os.path.join(clips_dir, "*.npz")):
        downloaded = False
        if args.dataset_tag:
            try:
                rel_api = f"https://api.github.com/repos/{repo_env}/releases/tags/{args.dataset_tag}"
                hdrs = {"Accept": "application/vnd.github+json", "User-Agent": "Seslab-Vocos-Pro"}
                if gh_token_env:
                    hdrs["Authorization"] = f"Bearer {gh_token_env}"
                rel_j = json.loads(urllib.request.urlopen(urllib.request.Request(rel_api, headers=hdrs), timeout=60).read().decode())
                tar_assets = sorted([a for a in rel_j.get("assets", []) if a["name"].endswith(".tar.gz")], key=lambda x: x["name"])
                if tar_assets:
                    for a in tar_assets:
                        download_and_extract(a["browser_download_url"])
                    used_ds_url = f"release:{args.dataset_tag} ({len(tar_assets)} parts)"
                    downloaded = True
            except Exception as e:
                print(f"Release tag ({args.dataset_tag}) fallback: {e}", flush=True)
        if not downloaded:
            candidates = [args.dataset_url] if args.dataset_url else [DEFAULT_DATASET_V2, DEFAULT_DATASET_V1]
            for cand in candidates:
                try:
                    download_and_extract(cand)
                    used_ds_url = cand
                    downloaded = True
                    break
                except Exception as e:
                    print(f"Dataset fallback ({cand}): {e}", flush=True)
        if not downloaded:
            raise RuntimeError("Veri paketi indirilemedi.")

    all_clips = sorted(glob.glob(os.path.join(clips_dir, "*.npz")))
    val_clips = all_clips[-6:]
    train_clips = all_clips[:-6]
    m_mean, m_std = compute_motor_stats(train_clips)
    train_ds = SeslabNPZDataset(train_clips, m_mean, m_std, seg_frames=args.seg_frames)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    stft_fn = STFTAndMel().to(device)
    mrstft_fn = MultiResSTFTLoss().to(device)
    gen_raw = VocosProGenerator(in_channels=N_MELS + 30, dim=768, intermediate_dim=2048, num_layers=12).to(device)
    if args.resume_url:
        try:
            r_path = os.path.join(args.data_dir, "resume_ckpt.pt")
            req_r = urllib.request.Request(args.resume_url, headers={"User-Agent": "Seslab-Vocos-Pro"})
            with urllib.request.urlopen(req_r, timeout=300) as r, open(r_path, "wb") as f:
                f.write(r.read())
            ck = torch.load(r_path, map_location="cpu", weights_only=False)
            gen_raw.load_state_dict(ck["state_dict"], strict=False)
            print(f"Resume checkpoint yuklendi: {args.resume_url}", flush=True)
        except Exception as e:
            print(f"Resume yukleme uyarisi (sifirdan baslaniyor): {e}", flush=True)
    ema_gen = copy.deepcopy(gen_raw).eval()
    mpd_raw = MultiPeriodDiscriminator().to(device)
    mrd_raw = MultiResolutionDiscriminator().to(device)

    n_params_m = sum(p.numel() for p in gen_raw.parameters()) / 1e6
    print(f"Vocos-Pro Generator params: {n_params_m:.2f}M", flush=True)

    gen = nn.DataParallel(gen_raw) if n_gpus >= 2 else gen_raw
    mpd = nn.DataParallel(mpd_raw) if n_gpus >= 2 else mpd_raw
    mrd = nn.DataParallel(mrd_raw) if n_gpus >= 2 else mrd_raw

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-5)

    scaler_g = torch.amp.GradScaler("cuda", enabled=use_cuda)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_cuda)

    mel_hist, stft_hist = [], []
    completed_epochs = 0
    wav_seg_len = args.seg_frames * HOP_LENGTH

    for epoch in range(1, args.epochs + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            print(f"Guvenli sure sinirina ({args.max_minutes} dk) ulasildi, Epoch {epoch-1}'de temiz kayit yapiliyor.", flush=True)
            break
        gen.train(); mpd.train(); mrd.train()
        use_gan = epoch > args.warmup_epochs
        ep_mel, ep_stft, steps = 0.0, 0.0, 0

        for vtl_wav, mot30, real_wav in loader:
            vtl_wav = vtl_wav.to(device, non_blocking=True)
            mot30 = mot30.to(device, non_blocking=True)
            real_wav = real_wav.to(device, non_blocking=True)

            with torch.no_grad():
                vtl_mag = stft_fn.stft_mag(vtl_wav)  # (B, 513, T_stft)
                T_stft = vtl_mag.shape[-1]
                vtl_log_mag = torch.log(torch.clamp(vtl_mag, min=1e-5))
                vtl_mel = torch.log(torch.clamp(torch.matmul(stft_fn.mel_fb, vtl_mag), min=1e-5))
                real_mel = stft_fn.log_mel(real_wav)
                # mot30'u T_stft uzunluguna (genelde seg_frames+1) hizala
                mot_stft = F.interpolate(mot30, size=T_stft, mode="linear", align_corners=False)

            real_wav_c = real_wav.unsqueeze(1)

            with torch.amp.autocast("cuda", enabled=use_cuda):
                fake_wav = gen(vtl_mel, mot_stft, vtl_log_mag, wav_seg_len)

            # 1) Discriminator (warmup sonrasi)
            if use_gan:
                for p in mpd_raw.parameters():
                    p.requires_grad_(True)
                for p in mrd_raw.parameters():
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    ld_p = mpd(real_wav_c, fake_wav.detach(), mode="disc").mean()
                    ld_m = mrd(real_wav_c, fake_wav.detach(), mode="disc").mean()
                    loss_d = ld_p + ld_m
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()

            # 2) Generator
            opt_g.zero_grad(set_to_none=True)
            fake_mel = stft_fn.log_mel(fake_wav.squeeze(1))
            loss_mel = F.l1_loss(fake_mel, real_mel)
            loss_stft = mrstft_fn(fake_wav.squeeze(1), real_wav)
            if use_gan:
                for p in mpd_raw.parameters():
                    p.requires_grad_(False)
                for p in mrd_raw.parameters():
                    p.requires_grad_(False)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    adv_p, fm_p = mpd(real_wav_c, fake_wav, mode="gen")
                    adv_m, fm_m = mrd(real_wav_c, fake_wav, mode="gen")
                    loss_fm = fm_p.mean() + fm_m.mean()
                    loss_adv = adv_p.mean() + adv_m.mean()
                loss_g = (loss_mel * 45.0) + (loss_stft * 12.0) + loss_fm + loss_adv
            else:
                loss_g = (loss_mel * 45.0) + (loss_stft * 12.0)

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            update_ema(ema_gen, gen_raw, decay=0.999 if epoch > 5 else 0.98)
            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            steps += 1

        sched_g.step()
        if use_gan:
            sched_d.step()
        completed_epochs = epoch
        mel_hist.append(ep_mel / max(1, steps))
        stft_hist.append(ep_stft / max(1, steps))
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            el_m = (time.perf_counter() - t0) / 60.0
            print(f"Epoch {epoch:3d}/{args.epochs} | Mel={mel_hist[-1]:.4f} | MR-STFT={stft_hist[-1]:.4f} | VRAM={vram_gb:.2f}GB | {el_m:.1f}dk", flush=True)
            if epoch % 25 == 0:
                torch.save({
                    "arch": "VocosProGenerator",
                    "state_dict": {k: v.detach().cpu() for k, v in ema_gen.state_dict().items()},
                    "m_mean": m_mean,
                    "m_std": m_std,
                    "sr": SR,
                    "hop_length": HOP_LENGTH,
                    "n_fft": N_FFT,
                    "n_mels": N_MELS,
                    "dim": 768,
                    "intermediate_dim": 2048,
                    "num_layers": 12,
                    "epoch": epoch,
                }, os.path.join(args.out_dir, "vocos_pro_gen.pt"))
                if args.backup_release and gh_token_env and epoch % 50 == 0:
                    try:
                        r_api = f"https://api.github.com/repos/{repo_env}/releases/tags/{args.backup_release}"
                        hdrs = {"Authorization": f"Bearer {gh_token_env}", "Accept": "application/vnd.github+json", "User-Agent": "Seslab-Vocos-Pro"}
                        rj = json.loads(urllib.request.urlopen(urllib.request.Request(r_api, headers=hdrs), timeout=60).read().decode())
                        for a in rj.get("assets", []):
                            if a["name"] == "vocos_pro_gen.pt":
                                urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo_env}/releases/assets/{a['id']}", method="DELETE", headers=hdrs), timeout=60)
                        ub = rj["upload_url"].split("{")[0]
                        with open(os.path.join(args.out_dir, "vocos_pro_gen.pt"), "rb") as bf:
                            bdata = bf.read()
                        up_hdrs = {"Authorization": f"Bearer {gh_token_env}", "Content-Type": "application/octet-stream", "User-Agent": "Seslab-Vocos-Pro"}
                        urllib.request.urlopen(urllib.request.Request(f"{ub}?name=vocos_pro_gen.pt", data=bdata, method="POST", headers=up_hdrs), timeout=300)
                        print(f"[Canli Yedek] Epoch {epoch} modeli {args.backup_release} surumune yuklendi.", flush=True)
                    except Exception as be:
                        print(f"[Canli Yedek Uyarisi] {be}", flush=True)
                gc.collect()

    # 3) EMA modeliyle gorulmemis dogrulama klibi testi
    ema_gen.eval()
    val_d = np.load(val_clips[0])
    v_real = val_d["real_int16"].astype(np.float32) / 32768.0
    v_vtl = val_d["vtl_int16"].astype(np.float32) / 32768.0
    v_mot = val_d["motor30_f16"].astype(np.float32)
    n_vf = min(len(v_mot), len(v_real) // HOP_LENGTH, len(v_vtl) // HOP_LENGTH)
    L_val = n_vf * HOP_LENGTH
    v_real = v_real[:L_val]
    v_vtl = v_vtl[:L_val]
    v_mot_n = ((v_mot[:n_vf] - m_mean) / m_std).T

    with torch.no_grad():
        vt_t = torch.from_numpy(v_vtl).unsqueeze(0).to(device)
        vm_t = torch.from_numpy(v_mot_n).unsqueeze(0).to(device)
        v_mag = stft_fn.stft_mag(vt_t)
        T_v = v_mag.shape[-1]
        v_lmag = torch.log(torch.clamp(v_mag, min=1e-5))
        v_mel = torch.log(torch.clamp(torch.matmul(stft_fn.mel_fb, v_mag), min=1e-5))
        vm_stft = F.interpolate(vm_t, size=T_v, mode="linear", align_corners=False)
        v_out = ema_gen(v_mel, vm_stft, v_lmag, L_val).squeeze().cpu().numpy()

        r_mel = stft_fn.log_mel(torch.from_numpy(v_real).unsqueeze(0).to(device))
        o_mel = stft_fn.log_mel(torch.from_numpy(v_out).unsqueeze(0).to(device))
        val_vtl_mel = float(F.l1_loss(v_mel, r_mel).item())
        val_ref_mel = float(F.l1_loss(o_mel, r_mel).item())

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_vtl_girdi.wav"), v_vtl)
    write_wav_24k(os.path.join(args.out_dir, "val_vocos_pro_cikti.wav"), v_out)

    ckpt_path = os.path.join(args.out_dir, "vocos_pro_gen.pt")
    torch.save({
        "arch": "VocosProGenerator",
        "state_dict": ema_gen.cpu().state_dict(),
        "m_mean": m_mean,
        "m_std": m_std,
        "sr": SR,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "n_mels": N_MELS,
        "dim": 768,
        "intermediate_dim": 2048,
        "num_layers": 12,
    }, ckpt_path)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(mel_hist, color="#134e4a", linewidth=2.0, label="Mel L1 Kaybi")
    ax.plot(stft_hist, color="#c2410c", linewidth=1.6, linestyle="--", label="Multi-Res STFT Kaybi")
    ax.axvline(args.warmup_epochs, color="#64748b", linestyle=":", label="GAN Baslangici")
    ax.set_title(f"Vocos-Pro ({completed_epochs} Epoch | Val Mel: {val_vtl_mel:.3f} -> {val_ref_mel:.3f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Kayip")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_vocos_pro_grafik.png"), dpi=140)
    plt.close(fig)

    vram_peak = round((torch.cuda.max_memory_allocated() / (1024 ** 3)), 2) if use_cuda else 0.0
    dt_min = round((time.perf_counter() - t0) / 60.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "Vocos-Pro (Residual iSTFT + AdaLN 30-param + MRD/MPD + EMA + 10ep Warmup)",
        "dataset_url": used_ds_url,
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": vram_peak,
        "generator_params_m": round(n_params_m, 2),
        "epochs_completed": completed_epochs,
        "batch_size": batch_size,
        "seg_frames": args.seg_frames,
        "final_train_mel_l1": round(mel_hist[-1], 4),
        "final_train_mrstft": round(stft_hist[-1], 4),
        "val_vtl_mel_l1": round(val_vtl_mel, 4),
        "val_vocos_pro_mel_l1": round(val_ref_mel, 4),
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": dt_min,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_vocos_pro_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE VOCOS-PRO:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
