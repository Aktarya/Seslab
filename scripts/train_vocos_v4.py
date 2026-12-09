#!/usr/bin/env python3
"""Seslab Adim 3 (v4) - Vocos-Pro v4 (Anti-Wrapping Phase + Free Spectrum + Clean F0/Voicing/Energy + AdaLN 33-ch)."""

import argparse
import copy
import datetime
import gc
import glob
import json
import math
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

SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
N_FREQ = N_FFT // 2 + 1  # 513

DEFAULT_DATASET_V2 = "https://github.com/Aktarya/Seslab/releases/download/dataset-v2/seslab_vtl_dataset_50m_pro.tar.gz"


def write_wav_24k(path: str, arr: np.ndarray):
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def extract_f0_voicing_energy(wav_f32: np.ndarray, n_frames: int, sr: int = SR, hop: int = HOP_LENGTH, win: int = 960) -> np.ndarray:
    """Vektorel FFT otokorelasyon ile temiz (log_f0, voicing, log_rms) cikarimi -> (n_frames, 3)."""
    pad = win // 2
    xp = np.pad(wav_f32, (pad, pad + win), mode="reflect")
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = xp[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    log_rms = np.log(rms + 1e-5).astype(np.float32)

    f0_in = frames - np.mean(frames, axis=1, keepdims=True)
    n_fft_ac = 2048
    spec = np.fft.rfft(f0_in, n=n_fft_ac, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft_ac, axis=1)[:, :win]
    ac_norm = ac / (ac[:, 0:1] + 1e-8)

    min_lag = int(sr / 420)
    max_lag = int(sr / 70)
    sub = ac_norm[:, min_lag:max_lag]
    best_rel = np.argmax(sub, axis=1)
    best_val = sub[np.arange(n_frames), best_rel]
    best_lag = best_rel + min_lag

    voiced = ((best_val > 0.42) & (rms > 0.015)).astype(np.float32)
    f0_hz = np.where(voiced > 0.5, sr / np.maximum(best_lag, 1), 0.0)
    log_f0 = np.where(voiced > 0.5, np.log(np.maximum(f0_hz, 50.0)), 0.0).astype(np.float32)
    return np.stack([log_f0, voiced, log_rms], axis=1)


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

    def stft_complex(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            return torch.stft(wav.float(), self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)

    def stft_mag(self, wav: torch.Tensor) -> torch.Tensor:
        spec = self.stft_complex(wav)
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


class AntiWrappingPhaseLoss(nn.Module):
    """APNet2 / Vocos Anti-Wrapping Faz Kaybi (Anlik Faz + Grup Gecikmesi + Zaman Turevi)."""

    def __init__(self, n_fft=N_FFT, hop=HOP_LENGTH, win=WIN_LENGTH):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))

    @staticmethod
    def _aw(x: torch.Tensor) -> torch.Tensor:
        two_pi = 2.0 * math.pi
        return torch.abs(x - two_pi * torch.round(x / two_pi))

    def forward(self, fake_wav: torch.Tensor, real_wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            sr = torch.stft(real_wav.float(), self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            sg = torch.stft(fake_wav.float(), self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            pr = torch.atan2(sr.imag + 1e-7, sr.real + 1e-7)
            pg = torch.atan2(sg.imag + 1e-7, sg.real + 1e-7)

            # 1) Anlik Faz (IP)
            loss_ip = torch.mean(self._aw(pr - pg))
            # 2) Grup Gecikmesi (GD - frekans ekseni turevi)
            gd_r = pr[:, 1:, :] - pr[:, :-1, :]
            gd_g = pg[:, 1:, :] - pg[:, :-1, :]
            loss_gd = torch.mean(self._aw(gd_r - gd_g))
            # 3) Anlik Acisal Frekans (IAF - zaman ekseni turevi; 93.75 Hz viziltisini keser)
            iaf_r = pr[:, :, 1:] - pr[:, :, :-1]
            iaf_g = pg[:, :, 1:] - pg[:, :, :-1]
            loss_iaf = torch.mean(self._aw(iaf_r - iaf_g))
            return (loss_ip + loss_gd + loss_iaf) / 3.0


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(128, 256, 512), win_lengths=(512, 1024, 2048)):
        super().__init__()
        self.configs = list(zip(fft_sizes, hop_sizes, win_lengths))
        for i, (_, _, wl) in enumerate(self.configs):
            self.register_buffer(f"win_{i}", torch.hann_window(wl))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            xf, yf = x.float(), y.float()
            loss = 0.0
            for i, (n_fft, hop, wl) in enumerate(self.configs):
                win = getattr(self, f"win_{i}")
                sx = torch.stft(xf, n_fft, hop, wl, window=win, return_complex=True)
                sy = torch.stft(yf, n_fft, hop, wl, window=win, return_complex=True)
                mx = torch.sqrt(sx.real.pow(2) + sx.imag.pow(2) + 1e-7)
                my = torch.sqrt(sy.real.pow(2) + sy.imag.pow(2) + 1e-7)
                sc = torch.norm(my - mx, p="fro", dim=(-2, -1)) / (torch.norm(my, p="fro", dim=(-2, -1)) + 1e-6)
                lm = F.l1_loss(torch.log(torch.clamp(mx, min=1e-5)), torch.log(torch.clamp(my, min=1e-5)))
                loss = loss + sc.mean() + lm
            return loss / len(self.configs)


class AdaLNConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 768, intermediate_dim: int = 2048, cond_dim: int = 33):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.ada = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        res = x
        h = self.dwconv(x).transpose(1, 2)
        h = self.norm(h)
        scale, shift = self.ada(cond.transpose(1, 2)).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        h = (h * self.gamma).transpose(1, 2)
        return res + h


class VocosV4Generator(nn.Module):
    """Serbest Log-Genlik + Faz iSTFT Vocos-Pro v4 (33 kanal AdaLN: 30 motor + F0 + Voicing + Enerji)."""

    def __init__(self, in_channels: int = N_MELS + 33, dim: int = 768, intermediate_dim: int = 2048, num_layers: int = 12, cond_dim: int = 33):
        super().__init__()
        self.embed = nn.Conv1d(in_channels, dim, kernel_size=7, padding=3)
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList([AdaLNConvNeXtBlock(dim, intermediate_dim, cond_dim=cond_dim) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, N_FREQ * 3)
        self.stft = STFTAndMel()

    def forward(self, vtl_mel: torch.Tensor, cond33: torch.Tensor, wav_len: int) -> torch.Tensor:
        x = torch.cat([vtl_mel, cond33], dim=1)
        x = self.embed(x)
        x = self.norm_in(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x, cond33)
        x = self.norm_out(x.transpose(1, 2))
        out = self.head(x).transpose(1, 2)
        log_mag, p_cos, p_sin = out.chunk(3, dim=1)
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


class SeslabV4Dataset(Dataset):
    """Kompakt RAM depolamali 33-kanal (30 motor + temiz F0/Voicing/Enerji) veri seti."""

    def __init__(self, clip_paths, seg_frames=96):
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.items = []

        sums = np.zeros(33, dtype=np.float64)
        sq_sums = np.zeros(33, dtype=np.float64)
        count = 0

        t_load = time.perf_counter()
        for p in clip_paths:
            d = np.load(p)
            real_i16 = d["real_int16"]
            vtl_i16 = d["vtl_int16"]
            mot_f16 = d["motor30_f16"]
            n_f = min(len(mot_f16), len(real_i16) // HOP_LENGTH, len(vtl_i16) // HOP_LENGTH)
            if n_f < seg_frames + 2:
                continue
            L = n_f * HOP_LENGTH
            real_cut = real_i16[:L].copy()
            vtl_cut = vtl_i16[:L].copy()
            real_f32 = real_cut.astype(np.float32) / 32768.0
            f0_v_e = extract_f0_voicing_energy(real_f32, n_f)  # (n_f, 3)
            cond33 = np.concatenate([mot_f16[:n_f].astype(np.float32), f0_v_e], axis=1)  # (n_f, 33)
            sums += cond33.sum(axis=0)
            sq_sums += (cond33 ** 2).sum(axis=0)
            count += n_f
            self.items.append((real_cut, vtl_cut, cond33.astype(np.float16)))

        self.c_mean = (sums / max(1, count)).astype(np.float32)
        self.c_std = np.sqrt(np.maximum(sq_sums / max(1, count) - self.c_mean ** 2, 1e-6)).astype(np.float32)
        self.crops_per_clip = 6 if len(self.items) < 400 else 2
        print(f"SeslabV4Dataset yuklendi: {len(self.items)} klip, 33-kanal F0+Enerji cikarimi {time.perf_counter()-t_load:.1f}s surdu.", flush=True)

    def __len__(self):
        return len(self.items) * self.crops_per_clip

    def __getitem__(self, idx):
        real_i16, vtl_i16, cond_f16 = self.items[idx % len(self.items)]
        n_f = len(cond_f16)
        start_f = random.randint(0, n_f - self.seg_frames)
        s0 = start_f * HOP_LENGTH
        s1 = s0 + self.seg_samples
        real_seg = real_i16[s0:s1].astype(np.float32) / 32768.0
        vtl_seg = vtl_i16[s0:s1].astype(np.float32) / 32768.0
        cond_seg = (cond_f16[start_f : start_f + self.seg_frames].astype(np.float32) - self.c_mean) / self.c_std
        return (
            torch.from_numpy(vtl_seg),
            torch.from_numpy(cond_seg.T.copy()),
            torch.from_numpy(real_seg),
        )


def update_ema(ema_model, src_model, decay=0.999):
    with torch.no_grad():
        for ep, sp in zip(ema_model.parameters(), src_model.parameters()):
            ep.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--data-dir", default="work_vocos_v4_data")
    parser.add_argument("--out-dir", default="out_vocos_v4")
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seg-frames", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-minutes", type=float, default=75.0)
    parser.add_argument("--resume-url", default="")
    parser.add_argument("--backup-release", default="vocos-pro-v4")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if n_gpus else "CPU"
    batch_size = args.batch_size if n_gpus >= 2 else min(args.batch_size, 32)
    print(f"Vocos-Pro v4 | Device: {gpu_name} | batch={batch_size} | seg_frames={args.seg_frames} | Anti-Wrapping Phase + Free Spec + F0/Voicing/Energy", flush=True)

    gh_token_env = os.environ.get("GH_TOKEN", "")
    repo_env = os.environ.get("REPO", "Aktarya/Seslab")

    def download_and_extract(url):
        tp = os.path.join(args.data_dir, "dl_part.tar.gz")
        print(f"Downloading dataset part: {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Seslab-Vocos-v4"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tp, "wb") as f:
            while True:
                ch = r.read(1024 * 1024)
                if not ch:
                    break
                f.write(ch)
        with tarfile.open(tp, "r:gz") as tf:
            tf.extractall(args.data_dir)
        os.remove(tp)

    clips_dir = os.path.join(args.data_dir, "clips")
    used_ds_url = f"release:{args.dataset_tag}"
    if not os.path.isdir(clips_dir) or not glob.glob(os.path.join(clips_dir, "*.npz")):
        rel_api = f"https://api.github.com/repos/{repo_env}/releases/tags/{args.dataset_tag}"
        hdrs = {"Accept": "application/vnd.github+json", "User-Agent": "Seslab-Vocos-v4"}
        if gh_token_env:
            hdrs["Authorization"] = f"Bearer {gh_token_env}"
        rel_j = json.loads(urllib.request.urlopen(urllib.request.Request(rel_api, headers=hdrs), timeout=60).read().decode())
        tar_assets = sorted([a for a in rel_j.get("assets", []) if a["name"].endswith(".tar.gz")], key=lambda x: x["name"])
        for a in tar_assets:
            download_and_extract(a["browser_download_url"])
        used_ds_url = f"release:{args.dataset_tag} ({len(tar_assets)} parts)"

    all_clips = sorted(glob.glob(os.path.join(clips_dir, "*.npz")))
    val_clips = all_clips[-6:]
    train_clips = all_clips[:-6]
    train_ds = SeslabV4Dataset(train_clips, seg_frames=args.seg_frames)
    c_mean, c_std = train_ds.c_mean, train_ds.c_std
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    stft_fn = STFTAndMel().to(device)
    mrstft_fn = MultiResSTFTLoss().to(device)
    phase_fn = AntiWrappingPhaseLoss().to(device)

    gen_raw = VocosV4Generator(in_channels=N_MELS + 33, dim=768, intermediate_dim=2048, num_layers=12, cond_dim=33).to(device)
    if args.resume_url:
        try:
            r_path = os.path.join(args.data_dir, "resume_v4.pt")
            req_r = urllib.request.Request(args.resume_url, headers={"User-Agent": "Seslab-Vocos-v4"})
            with urllib.request.urlopen(req_r, timeout=300) as r, open(r_path, "wb") as f:
                f.write(r.read())
            ck = torch.load(r_path, map_location="cpu", weights_only=False)
            gen_raw.load_state_dict(ck["state_dict"], strict=False)
            print(f"Resume v4 yuklendi: {args.resume_url}", flush=True)
        except Exception as e:
            print(f"Resume uyarisi: {e}", flush=True)

    ema_gen = copy.deepcopy(gen_raw).eval()
    mpd_raw = MultiPeriodDiscriminator().to(device)
    mrd_raw = MultiResolutionDiscriminator().to(device)

    n_params_m = sum(p.numel() for p in gen_raw.parameters()) / 1e6
    print(f"Vocos-Pro v4 Generator params: {n_params_m:.2f}M", flush=True)

    gen = nn.DataParallel(gen_raw) if n_gpus >= 2 else gen_raw
    mpd = nn.DataParallel(mpd_raw) if n_gpus >= 2 else mpd_raw
    mrd = nn.DataParallel(mrd_raw) if n_gpus >= 2 else mrd_raw

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-5)

    scaler_g = torch.amp.GradScaler("cuda", enabled=use_cuda)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_cuda)

    mel_hist, stft_hist, phase_hist = [], [], []
    completed_epochs = 0
    wav_seg_len = args.seg_frames * HOP_LENGTH

    for epoch in range(1, args.epochs + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            print(f"Guvenli sure sinirina ({args.max_minutes} dk) ulasildi, Epoch {epoch-1}'de temiz kayit yapiliyor.", flush=True)
            break
        gen.train(); mpd.train(); mrd.train()
        use_gan = epoch > args.warmup_epochs
        ep_mel, ep_stft, ep_ph, steps = 0.0, 0.0, 0.0, 0

        for vtl_wav, cond33, real_wav in loader:
            vtl_wav = vtl_wav.to(device)
            cond33 = cond33.to(device)
            real_wav = real_wav.to(device)

            with torch.no_grad():
                vtl_mel = stft_fn.log_mel(vtl_wav)
                T_stft = vtl_mel.shape[-1]
                real_mel = stft_fn.log_mel(real_wav)
                cond_stft = F.interpolate(cond33, size=T_stft, mode="linear", align_corners=False)

            real_wav_c = real_wav.unsqueeze(1)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                fake_wav = gen(vtl_mel, cond_stft, wav_seg_len)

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

            opt_g.zero_grad(set_to_none=True)
            fake_1d = fake_wav.squeeze(1)
            fake_mel = stft_fn.log_mel(fake_1d)
            loss_mel = F.l1_loss(fake_mel, real_mel)
            loss_stft = mrstft_fn(fake_1d, real_wav)
            loss_phase = phase_fn(fake_1d, real_wav)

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
                loss_g = (loss_mel * 35.0) + (loss_stft * 8.0) + (loss_phase * 20.0) + (loss_fm * 2.0) + (loss_adv * 2.0)
            else:
                loss_g = (loss_mel * 35.0) + (loss_stft * 8.0) + (loss_phase * 20.0)

            scaler_g.scale(loss_g).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            update_ema(ema_gen, gen_raw, decay=0.999 if epoch > 5 else 0.98)
            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            ep_ph += float(loss_phase.item())
            steps += 1

        sched_g.step()
        if use_gan:
            sched_d.step()
        completed_epochs = epoch
        mel_hist.append(ep_mel / max(1, steps))
        stft_hist.append(ep_stft / max(1, steps))
        phase_hist.append(ep_ph / max(1, steps))

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            el_m = (time.perf_counter() - t0) / 60.0
            print(f"Epoch {epoch:3d}/{args.epochs} | Mel={mel_hist[-1]:.4f} | MR-STFT={stft_hist[-1]:.4f} | Phase={phase_hist[-1]:.4f} | VRAM={vram_gb:.2f}GB | {el_m:.1f}dk", flush=True)
            if epoch % 50 == 0:
                ck_obj = {
                    "arch": "VocosV4Generator",
                    "state_dict": {k: v.detach().cpu() for k, v in ema_gen.state_dict().items()},
                    "c_mean": c_mean,
                    "c_std": c_std,
                    "sr": SR,
                    "hop_length": HOP_LENGTH,
                    "n_fft": N_FFT,
                    "n_mels": N_MELS,
                    "dim": 768,
                    "intermediate_dim": 2048,
                    "num_layers": 12,
                    "cond_dim": 33,
                    "epoch": epoch,
                }
                ck_file = os.path.join(args.out_dir, "vocos_v4_gen.pt")
                torch.save(ck_obj, ck_file)
                if args.backup_release and gh_token_env:
                    try:
                        r_api = f"https://api.github.com/repos/{repo_env}/releases/tags/{args.backup_release}"
                        hdrs = {"Authorization": f"Bearer {gh_token_env}", "Accept": "application/vnd.github+json", "User-Agent": "Seslab-Vocos-v4"}
                        rj = json.loads(urllib.request.urlopen(urllib.request.Request(r_api, headers=hdrs), timeout=60).read().decode())
                        for a in rj.get("assets", []):
                            if a["name"] == "vocos_v4_gen.pt":
                                urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo_env}/releases/assets/{a['id']}", method="DELETE", headers=hdrs), timeout=60)
                        ub = rj["upload_url"].split("{")[0]
                        with open(ck_file, "rb") as bf:
                            bdata = bf.read()
                        up_hdrs = {"Authorization": f"Bearer {gh_token_env}", "Content-Type": "application/octet-stream", "User-Agent": "Seslab-Vocos-v4"}
                        urllib.request.urlopen(urllib.request.Request(f"{ub}?name=vocos_v4_gen.pt", data=bdata, method="POST", headers=up_hdrs), timeout=300)
                        print(f"[Canli Yedek] Epoch {epoch} modeli {args.backup_release} surumune yuklendi.", flush=True)
                    except Exception as be:
                        print(f"[Canli Yedek Uyarisi] {be}", flush=True)
                gc.collect()

    # Gorulmemis dogrulama klibi testi (ayni clip_c4_0994!)
    ema_gen.eval()
    val_d = np.load(val_clips[0])
    v_real = val_d["real_int16"].astype(np.float32) / 32768.0
    v_vtl = val_d["vtl_int16"].astype(np.float32) / 32768.0
    v_mot = val_d["motor30_f16"].astype(np.float32)
    n_vf = min(len(v_mot), len(v_real) // HOP_LENGTH, len(v_vtl) // HOP_LENGTH)
    L_val = n_vf * HOP_LENGTH
    v_real = v_real[:L_val]
    v_vtl = v_vtl[:L_val]
    v_f0ve = extract_f0_voicing_energy(v_real, n_vf)
    v_cond = np.concatenate([v_mot[:n_vf], v_f0ve], axis=1)
    v_cond_n = ((v_cond - c_mean) / c_std).T

    with torch.no_grad():
        rt = torch.from_numpy(v_real).unsqueeze(0).to(device)
        vt = torch.from_numpy(v_vtl).unsqueeze(0).to(device)
        vc = torch.from_numpy(v_cond_n).unsqueeze(0).to(device)
        v_mel = stft_fn.log_mel(vt)
        T_v = v_mel.shape[-1]
        vc_stft = F.interpolate(vc, size=T_v, mode="linear", align_corners=False)
        v_out_t = ema_gen(v_mel, vc_stft, L_val).squeeze(1)
        v_out = v_out_t.squeeze(0).cpu().numpy()

        r_mel = stft_fn.log_mel(rt)
        o_mel = stft_fn.log_mel(v_out_t)
        val_vtl_mel = float(F.l1_loss(v_mel, r_mel).item())
        val_out_mel = float(F.l1_loss(o_mel, r_mel).item())
        val_vtl_stft = float(mrstft_fn(vt, rt).item())
        val_out_stft = float(mrstft_fn(v_out_t, rt).item())

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_vtl_girdi.wav"), v_vtl)
    write_wav_24k(os.path.join(args.out_dir, "val_vocos_v4_cikti.wav"), v_out)

    ckpt_path = os.path.join(args.out_dir, "vocos_v4_gen.pt")
    torch.save({
        "arch": "VocosV4Generator",
        "state_dict": ema_gen.cpu().state_dict(),
        "c_mean": c_mean,
        "c_std": c_std,
        "sr": SR,
        "hop_length": HOP_LENGTH,
        "n_fft": N_FFT,
        "n_mels": N_MELS,
        "dim": 768,
        "intermediate_dim": 2048,
        "num_layers": 12,
        "cond_dim": 33,
        "epoch": completed_epochs,
    }, ckpt_path)

    fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=180)
    eps = list(range(1, len(mel_hist) + 1))
    ax.plot(eps, mel_hist, lw=2.2, color="#059669", label="Egitim Mel L1")
    ax.plot(eps, stft_hist, lw=1.8, color="#2563EB", label="Egitim MR-STFT")
    ax.plot(eps, phase_hist, lw=1.8, color="#D97706", label="Egitim Anti-Wrapping Faz")
    ax.set_title(f"Vocos-Pro v4 ({completed_epochs} Epoch) | Val Mel: {val_vtl_mel:.3f} -> {val_out_mel:.3f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Kayip")
    ax.grid(True, alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_vocos_v4_grafik.png"), dpi=180)

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "Vocos-Pro v4 (Anti-Wrapping Phase + Free Spectrum + F0/Voicing/Energy + AdaLN 33-ch)",
        "dataset_url": used_ds_url,
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": peak_vram,
        "generator_params_m": round(n_params_m, 2),
        "epochs_completed": completed_epochs,
        "batch_size": batch_size,
        "final_train_mel_l1": round(mel_hist[-1], 4),
        "final_train_mrstft": round(stft_hist[-1], 4),
        "final_train_phase": round(phase_hist[-1], 4),
        "val_vtl_mel_l1": round(val_vtl_mel, 4),
        "val_vocos_v4_mel_l1": round(val_out_mel, 4),
        "val_vtl_mrstft": round(val_vtl_stft, 4),
        "val_vocos_v4_mrstft": round(val_out_stft, 4),
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": elapsed_min,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_vocos_v4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE VOCOS-V4:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
