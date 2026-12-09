#!/usr/bin/env python3
"""
Seslab Adim 3 (v6): NSF-HiFiGAN v6 (Resize-Conv + RMS-Gated Source + Snake1d + MPD/MRD + EMA)
Kaggle 2x T4 DataParallel & Otomatik Devam (Otopilot 450 Epoch) uyumlu.

v5 -> v6 Cerrahi Duzeltmeler:
1. ConvTranspose1d -> Upsample(linear) + Conv1d (Resize-Conv): 93.75 Hz (+24.74 dB) dama-tahtasi cizirtisini yok eder.
2. RMS-Gated SourceModuleHnNSF: Sessizliklerde (rms <= 0.006) beyaz gurultuyu sifirlar, dip hisirtisini keser.
3. 2x T4 DataParallel guvenli: klasik weight_norm, on-device skaler kayip, grad_ckpt, 25-epoch canli yedek.
"""

import os
import sys
import math
import glob
import time
import wave
import json
import copy
import shutil
import random
import tarfile
import argparse
import datetime
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80


def write_wav_24k(path: str, wav_f32: np.ndarray):
    w = np.clip(wav_f32, -0.99, 0.99)
    pcm = (w * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def extract_f0_voicing_energy(wav_f32: np.ndarray, n_frames: int, sr: int = SR, hop: int = HOP_LENGTH, win: int = 960):
    """Vektorel FFT otokorelasyon -> (f0_hz, log_f0, voicing, log_rms, rms) -> (n_frames, 5)."""
    pad = win // 2
    xp = np.pad(wav_f32, (pad, pad + win), mode="reflect")
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = xp[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10).astype(np.float32)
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
    f0_hz = np.where(voiced > 0.5, sr / np.maximum(best_lag, 1), 0.0).astype(np.float32)
    log_f0 = np.where(voiced > 0.5, np.log(np.maximum(f0_hz, 50.0)), 0.0).astype(np.float32)
    return np.stack([f0_hz, log_f0, voiced, log_rms, rms], axis=1)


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


class MelTransform(nn.Module):
    def __init__(self, sr=SR, n_fft=N_FFT, hop=HOP_LENGTH, win=WIN_LENGTH, n_mels=N_MELS):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.register_buffer("mel_fb", build_mel_filterbank(sr, n_fft, n_mels))

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            w = wav.float()
            pad = (self.n_fft - self.hop) // 2
            w_pad = F.pad(w.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
            spec = torch.stft(
                w_pad, self.n_fft, self.hop, self.win,
                window=self.window, center=False, return_complex=True
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7)
            mel = torch.matmul(self.mel_fb, mag)
            return torch.log(torch.clamp(mel, min=1e-5))


class MultiResSTFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.configs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        for i, (_, _, w) in enumerate(self.configs):
            self.register_buffer(f"win_{i}", torch.hann_window(w))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        with torch.amp.autocast("cuda", enabled=False):
            p, t = pred.float(), target.float()
            for i, (n_fft, hop, win_len) in enumerate(self.configs):
                w = getattr(self, f"win_{i}")
                sp = torch.stft(p, n_fft, hop, win_len, window=w, center=True, return_complex=True)
                st = torch.stft(t, n_fft, hop, win_len, window=w, center=True, return_complex=True)
                mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
                mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)
                sc = torch.norm(mt - mp, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-6)
                lm = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
                loss = loss + sc.mean() + lm
        return loss / len(self.configs)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.clamp(-2.3, 2.3))
        return x + (1.0 / (alpha + 1e-6)) * torch.sin(alpha * x).pow(2)


class ResBlockSnake(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilations=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        self.acts1 = nn.ModuleList()
        self.acts2 = nn.ModuleList()
        for d in dilations:
            pad1 = (kernel_size * d - d) // 2
            pad2 = (kernel_size - 1) // 2
            self.acts1.append(Snake1d(channels))
            self.convs1.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=pad1)))
            self.acts2.append(Snake1d(channels))
            self.convs2.append(weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=pad2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a1, c1, a2, c2 in zip(self.acts1, self.convs1, self.acts2, self.convs2):
            xt = c1(a1(x))
            xt = c2(a2(xt))
            x = x + xt
        return x


class ResizeConvUpsample(nn.Module):
    """Dama-tahtasi (checkerboard) cizirtisini matematiksel olarak yok eden Linear Upsample + Conv1d."""
    def __init__(self, in_ch: int, out_ch: int, scale: int, kernel_size: int = 7):
        super().__init__()
        self.scale = scale
        self.conv = weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, stride=1, padding=(kernel_size - 1) // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=self.scale, mode="linear", align_corners=False)
        return self.conv(x)


class SourceModuleHnNSFGated(nn.Module):
    """
    RMS-Kapili Surekli Fazli Harmonik Kaynak (v6):
    - Otumlu karelerde: 8 harmonik surekli sinus + cok hafif nefes.
    - Otumsuz konusma harflerinde (rms > 0.006): temiz nefes/surttunme gurultusu.
    - Sessizliklerde (rms <= 0.006): MUTLAK SIFIR (dip cizirtisini tamamen keser!).
    """
    def __init__(self, sr: int = SR, harmonic_num: int = 7, sine_amp: float = 0.1, noise_std: float = 0.003):
        super().__init__()
        self.sr = sr
        self.dim = harmonic_num + 1
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.merge = nn.Linear(self.dim, 1)

    def forward(self, f0_hz: torch.Tensor, voicing: torch.Tensor, rms: torch.Tensor, total_samples: int) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            f0_up = F.interpolate(f0_hz.float(), size=total_samples, mode="linear", align_corners=False)
            uv_up = F.interpolate(voicing.float(), size=total_samples, mode="nearest")
            rms_up = F.interpolate(rms.float(), size=total_samples, mode="linear", align_corners=False)

            # Yumusak sessizlik kapisi: rms <= 0.006 -> 0.0, rms >= 0.018 -> 1.0
            speech_gate = torch.clamp((rms_up - 0.006) / 0.012, 0.0, 1.0)

            B = f0_up.shape[0]
            harm_mult = torch.arange(1, self.dim + 1, device=f0_up.device, dtype=torch.float32).view(1, self.dim, 1)
            f0_harm = f0_up * harm_mult
            nyq_mask = (f0_harm < (self.sr * 0.48)).float()

            rad_per_sample = (f0_harm / self.sr) % 1.0
            if self.training:
                init_phase = torch.rand(B, self.dim, 1, device=f0_up.device)
                init_phase[:, 0, :] = 0.0
            else:
                init_phase = torch.zeros(B, self.dim, 1, device=f0_up.device)

            phase = 2.0 * math.pi * (torch.cumsum(rad_per_sample, dim=-1) + init_phase)
            sines = torch.sin(phase) * self.sine_amp * nyq_mask * uv_up * speech_gate

            # Sessizlikte noise_amp = 0.0! Sadece aktif konusmada nefes gurultusu verilir.
            noise_amp = speech_gate * (uv_up * self.noise_std + (1.0 - uv_up) * (self.sine_amp / 3.0))
            noise = torch.randn_like(sines) * noise_amp
            sig = sines + noise

            merged = torch.tanh(self.merge(sig.transpose(1, 2))).transpose(1, 2) * speech_gate
        return merged


class NSFHiFiGANv6Generator(nn.Module):
    def __init__(self, in_ch: int = 113, upsample_initial_channel: int = 512,
                 upsample_rates=(8, 4, 4, 2), upsample_kernels=(7, 7, 5, 5),
                 resblock_kernels=(3, 7, 11), resblock_dilations=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.upsample_rates = upsample_rates
        self.num_kernels = len(resblock_kernels)
        self.source = SourceModuleHnNSFGated(sr=SR, harmonic_num=7)

        self.conv_pre = weight_norm(nn.Conv1d(in_ch, upsample_initial_channel, 7, 1, padding=3))

        self.ups = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels)):
            out_ch = ch // 2
            self.ups.append(ResizeConvUpsample(ch, out_ch, scale=u, kernel_size=k))

            stride_f0 = 1
            for r in upsample_rates[i + 1:]:
                stride_f0 *= r
            if stride_f0 > 1:
                self.noise_convs.append(nn.Conv1d(1, out_ch, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
            else:
                self.noise_convs.append(nn.Conv1d(1, out_ch, kernel_size=1, stride=1, padding=0))

            for rk, rd in zip(resblock_kernels, resblock_dilations):
                self.resblocks.append(ResBlockSnake(out_ch, rk, rd))
            ch = out_ch

        self.act_post = Snake1d(ch)
        self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(self, cond: torch.Tensor, f0_hz: torch.Tensor, voicing: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        T = cond.shape[-1]
        total_samples = T * HOP_LENGTH
        har_source = self.source(f0_hz, voicing, rms, total_samples).to(cond.dtype)

        x = self.conv_pre(cond)
        for i, (up, nconv) in enumerate(zip(self.ups, self.noise_convs)):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            x_src = nconv(har_source)
            if x_src.shape[-1] != x.shape[-1]:
                x_src = F.interpolate(x_src, size=x.shape[-1], mode="linear", align_corners=False)
            x = x + x_src

            xs = None
            for j in range(self.num_kernels):
                blk = self.resblocks[i * self.num_kernels + j]
                rb = grad_ckpt(blk, x, use_reentrant=False) if self.training else blk(x)
                xs = rb if xs is None else (xs + rb)
            x = xs / self.num_kernels

        x = self.act_post(x)
        x = torch.tanh(self.conv_post(x)).squeeze(1)
        return x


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

    def forward(self, x: torch.Tensor):
        fmap = []
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            T = T + n_pad
        x = x.view(B, C, T // self.period, self.period)
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(self, y, y_hat, mode: str = "disc"):
        y_in = y.unsqueeze(1)
        yh_in = y_hat.unsqueeze(1)
        if mode == "disc":
            loss_d = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(y_in)
                yg, _ = d(yh_in)
                loss_d = loss_d + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return (loss_d / len(self.discs)).unsqueeze(0)
        else:
            loss_adv = y.new_zeros(())
            loss_fm = y.new_zeros(())
            n_maps = 0
            for d in self.discs:
                with torch.no_grad():
                    _, fr = d(y_in)
                yg, fg = d(yh_in)
                loss_adv = loss_adv + torch.mean((1.0 - yg) ** 2)
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + F.l1_loss(gl, rl.detach())
                    n_maps += 1
            return (loss_adv / len(self.discs)).unsqueeze(0), (loss_fm / max(1, n_maps)).unsqueeze(0)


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

    def forward(self, x: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                x.squeeze(1).float(), self.n_fft, self.hop, self.win,
                window=self.window, center=True, return_complex=True
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7).unsqueeze(1)
        h = mag.to(x.dtype)
        fmap = []
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class MultiResolutionDiscriminator(nn.Module):
    def __init__(self, resolutions=((512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.discs = nn.ModuleList([SpectrogramDiscriminator(*r) for r in resolutions])

    def forward(self, y, y_hat, mode: str = "disc"):
        y_in = y.unsqueeze(1)
        yh_in = y_hat.unsqueeze(1)
        if mode == "disc":
            loss_d = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(y_in)
                yg, _ = d(yh_in)
                loss_d = loss_d + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return (loss_d / len(self.discs)).unsqueeze(0)
        else:
            loss_adv = y.new_zeros(())
            loss_fm = y.new_zeros(())
            n_maps = 0
            for d in self.discs:
                with torch.no_grad():
                    _, fr = d(y_in)
                yg, fg = d(yh_in)
                loss_adv = loss_adv + torch.mean((1.0 - yg) ** 2)
                for rl, gl in zip(fr, fg):
                    loss_fm = loss_fm + F.l1_loss(gl, rl.detach())
                    n_maps += 1
            return (loss_adv / len(self.discs)).unsqueeze(0), (loss_fm / max(1, n_maps)).unsqueeze(0)


class AlignedNSFv6Dataset(Dataset):
    def __init__(self, npz_files, seg_frames=96):
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.items = []

        t0 = time.time()
        all_m, all_f = [], []
        for idx, fp in enumerate(npz_files):
            d = np.load(fp)
            if "real_int16" in d:
                r16 = d["real_int16"].astype(np.int16)
                v16 = d["vtl_int16"].astype(np.int16)
            else:
                r16 = (np.clip(d["real_wav"], -1.0, 1.0) * 32767.0).astype(np.int16)
                v16 = (np.clip(d["vtl_wav"], -1.0, 1.0) * 32767.0).astype(np.int16)
            m16 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float16)

            n_frames = min(len(m16), len(r16) // HOP_LENGTH, len(v16) // HOP_LENGTH)
            if n_frames < seg_frames + 4:
                continue
            r16 = r16[:n_frames * HOP_LENGTH]
            v16 = v16[:n_frames * HOP_LENGTH]
            m16 = m16[:n_frames]

            r_f32 = r16.astype(np.float32) / 32768.0
            f5 = extract_f0_voicing_energy(r_f32, n_frames).astype(np.float16)  # (f0, log_f0, uv, log_rms, rms)

            self.items.append((r16, v16, m16, f5, os.path.basename(fp)))
            if idx % 10 == 0:
                all_m.append(m16.astype(np.float32))
                all_f.append(f5[:, 1:4].astype(np.float32))

        m_cat = np.concatenate(all_m, axis=0)
        f_cat = np.concatenate(all_f, axis=0)
        c33 = np.concatenate([m_cat, f_cat], axis=1)
        self.c33_mean = c33.mean(axis=0).astype(np.float32)
        self.c33_std = np.maximum(c33.std(axis=0), 1e-4).astype(np.float32)
        print(f"Dataset hazir: {len(self.items)} klip ({time.time() - t0:.1f} sn).", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        r16, v16, m16, f5, _ = self.items[idx]
        n_frames = len(m16)
        start = random.randint(0, n_frames - self.seg_frames)
        s0 = start * HOP_LENGTH
        s1 = s0 + self.seg_samples

        real = torch.from_numpy(r16[s0:s1].astype(np.float32) / 32768.0)
        vtl = torch.from_numpy(v16[s0:s1].astype(np.float32) / 32768.0)
        m_seg = m16[start:start + self.seg_frames].astype(np.float32)
        f_seg = f5[start:start + self.seg_frames].astype(np.float32)

        f0_hz = torch.from_numpy(f_seg[:, 0:1].T.copy())      # [1, T]
        voicing = torch.from_numpy(f_seg[:, 2:3].T.copy())    # [1, T]
        rms = torch.from_numpy(f_seg[:, 4:5].T.copy())        # [1, T]
        c33 = np.concatenate([m_seg, f_seg[:, 1:4]], axis=1)  # [T, 33]
        c33 = (c33 - self.c33_mean) / self.c33_std
        c33 = torch.from_numpy(c33.T.copy())                  # [33, T]
        return real, vtl, c33, f0_hz, voicing, rms


def download_dataset(repo: str, tag: str, data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if len(existing) >= 50:
        return existing
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-NSF-v6"})
    rel = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    tar_assets = [a for a in rel.get("assets", []) if a["name"].endswith(".tar.gz")]
    for a in sorted(tar_assets, key=lambda x: x["name"]):
        dst = os.path.join(data_dir, a["name"])
        if not os.path.isfile(dst):
            req_dl = urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-NSF-v6"})
            with urllib.request.urlopen(req_dl, timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(data_dir)
    return sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))


def upload_release_asset(repo: str, tag: str, token: str, filename: str, data_bytes: bytes, content_type="application/octet-stream"):
    if not token or not tag:
        return
    hdrs = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "User-Agent": "Seslab-NSF-v6"}
    rel = json.loads(urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=hdrs), timeout=60).read().decode())
    for a in rel.get("assets", []):
        if a["name"] == filename:
            try:
                urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/assets/{a['id']}", headers=hdrs, method="DELETE"), timeout=60)
            except Exception:
                pass
    up_url = rel["upload_url"].split("{")[0] + f"?name={filename}"
    up_hdrs = {"Authorization": f"Bearer {token}", "Content-Type": content_type, "User-Agent": "Seslab-NSF-v6"}
    urllib.request.urlopen(urllib.request.Request(up_url, data=data_bytes, method="POST", headers=up_hdrs), timeout=300).read()


def acoustic_diagnostic(w_real: np.ndarray, w_gen: np.ndarray):
    def _one(wav):
        env = np.abs(wav)
        freqs = np.fft.rfftfreq(len(env), d=1.0 / SR)
        ef = np.abs(np.fft.rfft(env - np.mean(env)))
        ef_db = 20.0 * np.log10(ef + 1e-12)
        m_pk = (freqs >= 92.5) & (freqs <= 95.0)
        m_bg = ((freqs >= 75.0) & (freqs <= 90.0)) | ((freqs >= 98.0) & (freqs <= 115.0))
        buzz = float(np.max(ef_db[m_pk]) - np.median(ef_db[m_bg]))
        n_fr = max(1, (len(wav) - 960) // HOP_LENGTH)
        f5 = extract_f0_voicing_energy(wav, n_fr)
        voiced = f5[:, 2] > 0.5
        return buzz, int(voiced.sum()), f5[:, 0], voiced

    br, vr, f0r, mr = _one(w_real)
    bg, vg, f0g, mg = _one(w_gen)
    both = mr & mg
    f0_corr = float(np.corrcoef(f0r[both], f0g[both])[0, 1]) if both.sum() > 10 else 0.0
    f0_err = float(np.median(np.abs(f0r[both] - f0g[both]))) if both.sum() > 10 else 0.0
    return {
        "real_buzz_93_db": round(br, 2),
        "gen_buzz_93_db": round(bg, 2),
        "real_voiced": vr,
        "gen_voiced": vg,
        "f0_corr": round(f0_corr, 3),
        "f0_med_err_hz": round(f0_err, 2),
        "clip_samples": int(np.sum(np.abs(w_gen) > 0.985)),
    }


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("REPO", "Aktarya/Seslab"))
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--data-dir", default="work_nsf_v6_data")
    parser.add_argument("--out-dir", default="out_nsf_v6")
    parser.add_argument("--target-epochs", type=int, default=450)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-minutes", type=float, default=75.0)
    parser.add_argument("--resume-url", default="")
    parser.add_argument("--backup-release", default="nsf-hifigan-v6")
    parser.add_argument("--backup-every", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gh_token = os.environ.get("GH_TOKEN", "").strip()
    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if use_cuda else "CPU"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if use_cuda:
        torch.backends.cudnn.benchmark = True

    print(f"NSF-HiFiGAN v6 | GPU: {gpu_name} | AMP: {amp_dtype} | batch={args.batch_size} | seg={args.seg_frames}", flush=True)

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    val_file = npz_files[-1]
    train_files = npz_files[:-1]

    ds = AlignedNSFv6Dataset(train_files, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    mel_fn = MelTransform().to(device)
    mr_stft = MultiResSTFTLoss().to(device)
    gen_raw = NSFHiFiGANv6Generator(in_ch=N_MELS + 33).to(device)
    gen_ema = NSFHiFiGANv6Generator(in_ch=N_MELS + 33).to(device).eval()
    gen_ema.load_state_dict(gen_raw.state_dict())
    mpd_raw = MultiPeriodDiscriminator().to(device)
    mrd_raw = MultiResolutionDiscriminator().to(device)

    n_params_g = sum(p.numel() for p in gen_raw.parameters()) / 1e6
    print(f"Generator: {n_params_g:.2f}M param", flush=True)

    opt_g = torch.optim.AdamW(gen_raw.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(
        list(mpd_raw.parameters()) + list(mrd_raw.parameters()),
        lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    start_epoch = 0
    mel_hist, stft_hist = [], []
    if args.resume_url:
        ck_dl = os.path.join(args.out_dir, "resume_in.pt")
        try:
            req_r = urllib.request.Request(args.resume_url, headers={"User-Agent": "Seslab-NSF-v6"})
            with urllib.request.urlopen(req_r, timeout=300) as r, open(ck_dl, "wb") as f:
                shutil.copyfileobj(r, f)
            ck = torch.load(ck_dl, map_location=device, weights_only=False)
            gen_raw.load_state_dict(ck["gen"])
            gen_ema.load_state_dict(ck.get("gen_ema", ck["gen"]))
            if "mpd" in ck:
                mpd_raw.load_state_dict(ck["mpd"])
            if "mrd" in ck:
                mrd_raw.load_state_dict(ck["mrd"])
            if "opt_g" in ck:
                opt_g.load_state_dict(ck["opt_g"])
            if "opt_d" in ck:
                opt_d.load_state_dict(ck["opt_d"])
            if "c33_mean" in ck:
                ds.c33_mean = ck["c33_mean"]
                ds.c33_std = ck["c33_std"]
            start_epoch = int(ck.get("epoch", 0))
            mel_hist = list(ck.get("mel_hist", []))
            stft_hist = list(ck.get("stft_hist", []))
            os.remove(ck_dl)
            print(f"Resume basarili! Epoch {start_epoch}/{args.target_epochs} noktasindan devam ediliyor.", flush=True)
        except Exception as e:
            print(f"Resume bulunamadi/basarisiz ({e}), sifirdan baslaniyor.", flush=True)

    gen = nn.DataParallel(gen_raw) if n_gpus >= 2 else gen_raw
    mpd = nn.DataParallel(mpd_raw) if n_gpus >= 2 else mpd_raw
    mrd = nn.DataParallel(mrd_raw) if n_gpus >= 2 else mrd_raw

    def set_cosine_lr(ep_now: int):
        prog = min(1.0, max(0.0, (ep_now - 1) / max(1, args.target_epochs - 1)))
        cur_lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_g.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_d.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def save_and_backup(cur_ep: int):
        ck_path = os.path.join(args.out_dir, "nsf_v6_ckpt.pt")
        torch.save({
            "gen": gen_raw.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "mpd": mpd_raw.state_dict(),
            "mrd": mrd_raw.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "c33_mean": ds.c33_mean,
            "c33_std": ds.c33_std,
            "epoch": cur_ep,
            "mel_hist": mel_hist,
            "stft_hist": stft_hist,
        }, ck_path)
        if args.backup_release and gh_token:
            try:
                with open(ck_path, "rb") as f:
                    upload_release_asset(args.repo, args.backup_release, gh_token, "nsf_v6_ckpt.pt", f.read())
                prog_js = json.dumps({
                    "epochs_total": cur_ep,
                    "target_epochs": args.target_epochs,
                    "done": cur_ep >= args.target_epochs,
                    "last_mel": round(mel_hist[-1], 4) if mel_hist else None,
                    "last_stft": round(stft_hist[-1], 4) if stft_hist else None,
                }, indent=2).encode("utf-8")
                upload_release_asset(args.repo, args.backup_release, gh_token, "nsf_v6_progress.json", prog_js, "application/json")
                print(f"  [Canli Yedek] Epoch {cur_ep}/{args.target_epochs} -> {args.backup_release}", flush=True)
            except Exception as e:
                print(f"  [Canli Yedek Uyarisi] {e}", flush=True)

    t_start = time.time()
    cur_epoch = start_epoch

    for ep in range(start_epoch + 1, args.target_epochs + 1):
        cur_lr = set_cosine_lr(ep)
        gen.train()
        mpd.train()
        mrd.train()
        ep_mel, ep_stft, steps = 0.0, 0.0, 0
        use_gan = ep > args.warmup_epochs

        for real, vtl, c33, f0_hz, voicing, rms in loader:
            real = real.to(device)
            vtl = vtl.to(device)
            c33 = c33.to(device)
            f0_hz = f0_hz.to(device)
            voicing = voicing.to(device)
            rms = rms.to(device)

            with torch.no_grad():
                vtl_mel = mel_fn.log_mel(vtl)
                T_min = min(vtl_mel.shape[-1], c33.shape[-1])
                vtl_mel = vtl_mel[..., :T_min]
                c33 = c33[..., :T_min]
                f0_hz = f0_hz[..., :T_min]
                voicing = voicing[..., :T_min]
                rms = rms[..., :T_min]
                real = real[..., :T_min * HOP_LENGTH]
                cond = torch.cat([vtl_mel, c33], dim=1)

            if use_gan:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    with torch.no_grad():
                        fake_det = gen(cond, f0_hz, voicing, rms)
                    ld_p = mpd(real, fake_det.detach(), "disc").mean()
                    ld_r = mrd(real, fake_det.detach(), "disc").mean()
                    loss_d = ld_p + ld_r
                opt_d.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss_d).backward()
                    scaler.step(opt_d)
                else:
                    loss_d.backward()
                    opt_d.step()

            for p in mpd_raw.parameters():
                p.requires_grad_(False)
            for p in mrd_raw.parameters():
                p.requires_grad_(False)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                fake = gen(cond, f0_hz, voicing, rms)
                loss_mel = F.l1_loss(mel_fn.log_mel(fake), mel_fn.log_mel(real))
                loss_stft = mr_stft(fake, real)
                loss_g = 45.0 * loss_mel + 10.0 * loss_stft
                if use_gan:
                    ap, fp = mpd(real, fake, "gen")
                    ar, fr = mrd(real, fake, "gen")
                    loss_g = loss_g + (ap.mean() + ar.mean()) + 2.0 * (fp.mean() + fr.mean())

            opt_g.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss_g).backward()
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(gen_raw.parameters(), 10.0)
                scaler.step(opt_g)
                scaler.update()
            else:
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen_raw.parameters(), 10.0)
                opt_g.step()

            for p in mpd_raw.parameters():
                p.requires_grad_(True)
            for p in mrd_raw.parameters():
                p.requires_grad_(True)

            update_ema(gen_ema, gen_raw, decay=0.999)
            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            steps += 1

        cur_epoch = ep
        m_avg = ep_mel / max(1, steps)
        s_avg = ep_stft / max(1, steps)
        mel_hist.append(m_avg)
        stft_hist.append(s_avg)
        elapsed_min = (time.time() - t_start) / 60.0

        if ep == start_epoch + 1 or ep % 5 == 0 or ep == args.target_epochs:
            vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Epoch {ep:3d}/{args.target_epochs} | Mel {m_avg:.4f} | STFT {s_avg:.4f} | lr {cur_lr:.2e} | VRAM {vram:.2f} GB | {elapsed_min:.1f} dk", flush=True)

        if ep % args.backup_every == 0 and ep < args.target_epochs:
            save_and_backup(ep)

        if elapsed_min >= args.max_minutes:
            print(f"Tur zaman tavani ({args.max_minutes} dk) doldu, temiz yedekleniyor...", flush=True)
            break

    # Final save & backup for this round
    save_and_backup(cur_epoch)

    # Validation with EMA weights
    gen_ema.eval()
    d = np.load(val_file)
    v_real = (d["real_int16"].astype(np.float32) / 32768.0) if "real_int16" in d else d["real_wav"].astype(np.float32)
    v_vtl = (d["vtl_int16"].astype(np.float32) / 32768.0) if "vtl_int16" in d else d["vtl_wav"].astype(np.float32)
    v_m = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
    n_fr = min(len(v_m), len(v_real) // HOP_LENGTH, len(v_vtl) // HOP_LENGTH)
    v_real = v_real[:n_fr * HOP_LENGTH]
    v_vtl = v_vtl[:n_fr * HOP_LENGTH]
    v_m = v_m[:n_fr]
    v_f5 = extract_f0_voicing_energy(v_real, n_fr)

    with torch.no_grad():
        t_real = torch.from_numpy(v_real).unsqueeze(0).to(device)
        t_vtl = torch.from_numpy(v_vtl).unsqueeze(0).to(device)
        v_mel = mel_fn.log_mel(t_vtl)[..., :n_fr]
        c33 = (np.concatenate([v_m, v_f5[:, 1:4]], axis=1) - ds.c33_mean) / ds.c33_std
        t_c33 = torch.from_numpy(c33.T.copy()).unsqueeze(0).to(device)
        t_f0 = torch.from_numpy(v_f5[:, 0:1].T.copy()).unsqueeze(0).to(device)
        t_uv = torch.from_numpy(v_f5[:, 2:3].T.copy()).unsqueeze(0).to(device)
        t_rms = torch.from_numpy(v_f5[:, 4:5].T.copy()).unsqueeze(0).to(device)
        t_cond = torch.cat([v_mel, t_c33], dim=1)

        t_out = gen_ema(t_cond, t_f0, t_uv, t_rms)
        val_vtl_mel = float(F.l1_loss(mel_fn.log_mel(t_vtl), mel_fn.log_mel(t_real)).item())
        val_out_mel = float(F.l1_loss(mel_fn.log_mel(t_out), mel_fn.log_mel(t_real)).item())
        val_vtl_stft = float(mr_stft(t_vtl, t_real).item())
        val_out_stft = float(mr_stft(t_out, t_real).item())
        v_out = t_out.squeeze(0).float().cpu().numpy()

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_vtl_girdi.wav"), v_vtl)
    write_wav_24k(os.path.join(args.out_dir, "val_nsf_v6_cikti.wav"), v_out)

    gen_only_path = os.path.join(args.out_dir, "nsf_v6_gen.pt")
    torch.save({
        "gen": gen_ema.state_dict(),
        "c33_mean": ds.c33_mean,
        "c33_std": ds.c33_std,
        "epoch": cur_epoch,
    }, gen_only_path)
    if args.backup_release and gh_token:
        try:
            with open(gen_only_path, "rb") as f:
                upload_release_asset(args.repo, args.backup_release, gh_token, "nsf_v6_gen.pt", f.read())
        except Exception as e:
            print(f"[Gen Yedek Uyarisi] {e}", flush=True)

    # Remove heavy full ckpt from out_dir so callback zip stays light (<60 MB -> <5 MB!)
    ck_local = os.path.join(args.out_dir, "nsf_v6_ckpt.pt")
    if os.path.isfile(ck_local):
        os.remove(ck_local)
    if os.path.isfile(gen_only_path):
        os.remove(gen_only_path)

    diag = acoustic_diagnostic(v_real, v_out)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = list(range(1, len(mel_hist) + 1))
    axes[0].plot(xs, mel_hist, label="Train Mel L1", color="#2563eb", lw=2)
    axes[0].axhline(val_out_mel, color="#16a34a", ls="--", label=f"Val Mel ({val_out_mel:.4f})")
    axes[0].set_title(f"NSF-HiFiGAN v6 Mel L1 (Epoch {cur_epoch})")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(xs, stft_hist, label="Train MR-STFT", color="#ea580c", lw=2)
    axes[1].axhline(val_out_stft, color="#16a34a", ls="--", label=f"Val MR-STFT ({val_out_stft:.4f})")
    axes[1].set_title(f"NSF-HiFiGAN v6 MR-STFT (Epoch {cur_epoch})")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_nsf_v6_grafik.png"), dpi=180)
    plt.close()

    elapsed_total = round((time.time() - t_start) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "NSF-HiFiGAN v6 (Resize-Conv + RMS-Gated Source + Snake1d + MPD/MRD + EMA)",
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": peak_vram,
        "generator_params_m": round(n_params_g, 2),
        "epochs_total": cur_epoch,
        "target_epochs": args.target_epochs,
        "done": cur_epoch >= args.target_epochs,
        "val_clip": os.path.basename(val_file),
        "val_vtl_mel_l1": round(val_vtl_mel, 4),
        "val_nsf_v6_mel_l1": round(val_out_mel, 4),
        "val_vtl_mrstft": round(val_vtl_stft, 4),
        "val_nsf_v6_mrstft": round(val_out_stft, 4),
        "acoustic_diag": diag,
        "round_elapsed_min": elapsed_total,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_nsf_v6_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE NSF-V6 ROUND:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
