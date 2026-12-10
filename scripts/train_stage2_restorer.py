#!/usr/bin/env python3
"""
Seslab Adim 3 (Katman 2): Turevlenebilir Cok-Bantli EQ/FIR Filtre + Hafif Restorasyon Agi
1. Donmus NSF-HiFiGAN v6 (373 ep) uzerinden 5 saatlik verinin seslerini ~3 dk'da uretir.
2. Hafif bozulma artirimi (tiz kisma, kazanc, hafif gurultu) ile 2. katmani egitir:
   - Dal 1: Zamanla degisen 513-bant turevlenebilir sifir-fazli EQ/FIR filtresi (v6 fazini ve F0'ini koruyarak tizleri/formantlari acar)
   - Dal 2: Hafif 1D dalga formu artik (residual) restorasyon agi (p/t/k/r gecisleri ve nefes dokusu)
   - Kosul: v6 Mel (80) + 33 fiziksel parametre (30 motor + log_f0 + voicing + log_rms)
"""

import os
import sys
import math
import glob
import time
import wave
import json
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
    pad = win // 2
    xp = np.pad(wav_f32, (pad, pad + win), mode="reflect")
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = xp[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10).astype(np.float32)
    log_rms = np.log(rms + 1e-5).astype(np.float32)

    f0_in = frames - np.mean(frames, axis=1, keepdims=True)
    spec = np.fft.rfft(f0_in, n=2048, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=2048, axis=1)[:, :win]
    ac_norm = ac / (ac[:, 0:1] + 1e-8)

    min_lag, max_lag = int(sr / 420), int(sr / 70)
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
            spec = torch.stft(w_pad, self.n_fft, self.hop, self.win, window=self.window, center=False, return_complex=True)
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


# ---- Frozen Stage-1 NSF-HiFiGAN v6 Generator (for fast synthesis of Stage-2 inputs) ----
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
            xt = c2(a2(c1(a1(x))))
            x = x + xt
        return x


class ResizeConvUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: int, kernel_size: int = 7):
        super().__init__()
        self.scale = scale
        self.conv = weight_norm(nn.Conv1d(in_ch, out_ch, kernel_size, stride=1, padding=(kernel_size - 1) // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=self.scale, mode="linear", align_corners=False))


class SourceModuleHnNSFGated(nn.Module):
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
            speech_gate = torch.clamp((rms_up - 0.006) / 0.012, 0.0, 1.0)
            B = f0_up.shape[0]
            harm_mult = torch.arange(1, self.dim + 1, device=f0_up.device, dtype=torch.float32).view(1, self.dim, 1)
            f0_harm = f0_up * harm_mult
            nyq_mask = (f0_harm < (self.sr * 0.48)).float()
            rad_per_sample = (f0_harm / self.sr) % 1.0
            phase = 2.0 * math.pi * torch.cumsum(rad_per_sample, dim=-1)
            sines = torch.sin(phase) * self.sine_amp * nyq_mask * uv_up * speech_gate
            noise_amp = speech_gate * (uv_up * self.noise_std + (1.0 - uv_up) * (self.sine_amp / 3.0))
            sig = sines + torch.randn_like(sines) * noise_amp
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

    def forward(self, cond, f0_hz, voicing, rms):
        total_samples = cond.shape[-1] * HOP_LENGTH
        har_source = self.source(f0_hz, voicing, rms, total_samples).to(cond.dtype)
        x = self.conv_pre(cond)
        for i, (up, nconv) in enumerate(zip(self.ups, self.noise_convs)):
            x = up(F.leaky_relu(x, 0.1))
            x_src = nconv(har_source)
            if x_src.shape[-1] != x.shape[-1]:
                x_src = F.interpolate(x_src, size=x.shape[-1], mode="linear", align_corners=False)
            x = x + x_src
            xs = None
            for j in range(self.num_kernels):
                rb = self.resblocks[i * self.num_kernels + j](x)
                xs = rb if xs is None else (xs + rb)
            x = xs / self.num_kernels
        return torch.tanh(self.conv_post(self.act_post(x))).squeeze(1)


# ---- Stage-2 Model: Differentiable Multi-Band EQ/FIR Filter + Lightweight Residual Restorer ----
class DilatedConvBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv1d(ch, ch, kernel_size=7, padding=3 * dilation, dilation=dilation, groups=ch)
        self.norm = nn.GroupNorm(8, ch)
        self.pw1 = nn.Conv1d(ch, ch * 2, 1)
        self.pw2 = nn.Conv1d(ch * 2, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.norm(h)
        h = F.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + h


class DiffEQRestorer(nn.Module):
    """
    Katman 2:
    1) Zamanla degisen 513-bant turevlenebilir sifir-fazli EQ/FIR filtresi:
       v6 sesinin temiz fazini ve F0'ini koruyup boguk tizleri/formantlari acar.
    2) Hafif dalga formu artik (residual) restorasyon agi:
       EQ ile geri getirilemeyen ince unsuz gecislerini ve nefes dokusunu ekler.
    """
    def __init__(self, cond_ch: int = N_MELS + 33, hidden: int = 256, n_layers: int = 6):
        super().__init__()
        self.n_fft = N_FFT
        self.hop = HOP_LENGTH
        self.win = WIN_LENGTH
        self.n_bins = N_FFT // 2 + 1
        self.register_buffer("window", torch.hann_window(WIN_LENGTH))

        # Frame-rate backbone (reads v6 Mel + 33 physical params)
        self.in_proj = nn.Conv1d(cond_ch, hidden, 5, padding=2)
        self.blocks = nn.ModuleList([DilatedConvBlock(hidden, dilation=2 ** (i % 3)) for i in range(n_layers)])
        self.norm_out = nn.GroupNorm(8, hidden)

        # Branch 1: Differentiable 513-band zero-phase EQ / FIR gain predictor (initialized near 0 -> identity EQ!)
        self.eq_head = nn.Conv1d(hidden, self.n_bins, 1)
        nn.init.zeros_(self.eq_head.weight)
        nn.init.zeros_(self.eq_head.bias)

        # Branch 2: Lightweight waveform residual restoration net conditioned on frame features
        self.cond_up = nn.Conv1d(hidden, 32, 1)
        self.wav_in = weight_norm(nn.Conv1d(1 + 32, 48, 7, padding=3))
        self.wav_blocks = nn.ModuleList([
            ResBlockSnake(48, kernel_size=3, dilations=(1, 3, 5)),
            ResBlockSnake(48, kernel_size=7, dilations=(1, 3, 5)),
        ])
        self.wav_act = Snake1d(48)
        self.wav_out = nn.Conv1d(48, 1, 7, padding=3)
        nn.init.zeros_(self.wav_out.weight)
        nn.init.zeros_(self.wav_out.bias)

    def forward(self, wav_in: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # wav_in: [B, L], cond: [B, 113, T]
        L = wav_in.shape[-1]
        h = self.in_proj(cond)
        for blk in self.blocks:
            h = blk(h)
        h = F.gelu(self.norm_out(h))

        # Branch 1: Differentiable Multi-Band EQ/FIR in STFT domain
        eq_log_gain = torch.clamp(self.eq_head(h), -2.5, 2.5)  # [B, 513, T]
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(wav_in.float(), self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            T_stft = spec.shape[-1]
            gain = F.interpolate(eq_log_gain.float(), size=T_stft, mode="linear", align_corners=False)
            gain = torch.exp(gain)
            spec_eq = spec * gain
            y_eq = torch.istft(spec_eq, self.n_fft, self.hop, self.win, window=self.window, center=True, length=L)

        # Branch 2: Lightweight Waveform Residual Detail
        c_up = F.interpolate(self.cond_up(h), size=L, mode="linear", align_corners=False)
        x = torch.cat([y_eq.to(c_up.dtype).unsqueeze(1), c_up], dim=1)
        x = self.wav_in(x)
        for wb in self.wav_blocks:
            x = wb(x)
        delta = 0.35 * torch.tanh(self.wav_out(self.wav_act(x)).squeeze(1))
        return torch.clamp(y_eq.to(delta.dtype) + delta, -0.99, 0.99)


# ---- Discriminators (2x T4 DataParallel safe) ----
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
        yi, yhi = y.unsqueeze(1), y_hat.unsqueeze(1)
        if mode == "disc":
            ld = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(yi)
                yg, _ = d(yhi)
                ld = ld + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return (ld / len(self.discs)).unsqueeze(0)
        adv, fm, nm = y.new_zeros(()), y.new_zeros(()), 0
        for d in self.discs:
            with torch.no_grad():
                _, fr = d(yi)
            yg, fg = d(yhi)
            adv = adv + torch.mean((1.0 - yg) ** 2)
            for rl, gl in zip(fr, fg):
                fm = fm + F.l1_loss(gl, rl.detach())
                nm += 1
        return (adv / len(self.discs)).unsqueeze(0), (fm / max(1, nm)).unsqueeze(0)


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win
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
            sp = torch.stft(x.squeeze(1).float(), self.n_fft, self.hop, self.win, window=self.window, center=True, return_complex=True)
            mag = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7).unsqueeze(1)
        h, fmap = mag.to(x.dtype), []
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
        yi, yhi = y.unsqueeze(1), y_hat.unsqueeze(1)
        if mode == "disc":
            ld = y.new_zeros(())
            for d in self.discs:
                yr, _ = d(yi)
                yg, _ = d(yhi)
                ld = ld + torch.mean((1.0 - yr) ** 2) + torch.mean(yg ** 2)
            return (ld / len(self.discs)).unsqueeze(0)
        adv, fm, nm = y.new_zeros(()), y.new_zeros(()), 0
        for d in self.discs:
            with torch.no_grad():
                _, fr = d(yi)
            yg, fg = d(yhi)
            adv = adv + torch.mean((1.0 - yg) ** 2)
            for rl, gl in zip(fr, fg):
                fm = fm + F.l1_loss(gl, rl.detach())
                nm += 1
        return (adv / len(self.discs)).unsqueeze(0), (fm / max(1, nm)).unsqueeze(0)


def apply_mild_degradation(wav: torch.Tensor) -> torch.Tensor:
    """
    2. katmanin sadece temiz egitim ciktilarini ezberlemesini onleyen hafif bozulma artirimi:
    - Rastgele tiz kisma (1. dereceden low-pass karisimi, %50 olasilik)
    - Rastgele kazanc (0.85 - 1.15)
    - Cok hafif beyaz gurultu (0 - 0.003)
    """
    B, L = wav.shape
    out = wav
    # 1. Random gentle gain
    gain = torch.empty(B, 1, device=wav.device).uniform_(0.85, 1.15)
    out = out * gain
    # 2. Random mild high-frequency rolloff (simulates unseen v6 muffling)
    if random.random() < 0.6:
        alpha = random.uniform(0.15, 0.45)
        shifted = F.pad(out[:, :-1], (1, 0), mode="replicate")
        out = (1.0 - alpha) * out + alpha * shifted
    # 3. Very subtle noise
    if random.random() < 0.5:
        n_std = random.uniform(0.0005, 0.003)
        out = out + torch.randn_like(out) * n_std
    return torch.clamp(out, -0.99, 0.99)


class Stage2Dataset(Dataset):
    def __init__(self, items, c33_mean, c33_std, seg_frames=128):
        self.items = items  # list of (real_i16, v6_i16, m16, f5_f16)
        self.c33_mean = c33_mean
        self.c33_std = c33_std
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        r16, v6_16, m16, f5 = self.items[idx]
        n_fr = len(m16)
        start = random.randint(0, n_fr - self.seg_frames)
        s0 = start * HOP_LENGTH
        s1 = s0 + self.seg_samples

        real = torch.from_numpy(r16[s0:s1].astype(np.float32) / 32768.0)
        v6 = torch.from_numpy(v6_16[s0:s1].astype(np.float32) / 32768.0)
        m_seg = m16[start:start + self.seg_frames].astype(np.float32)
        f_seg = f5[start:start + self.seg_frames].astype(np.float32)
        c33 = np.concatenate([m_seg, f_seg[:, 1:4]], axis=1)
        c33 = (c33 - self.c33_mean) / self.c33_std
        return real, v6, torch.from_numpy(c33.T.copy())


def download_dataset(repo: str, tag: str, data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if len(existing) >= 50:
        return existing
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    rel = json.loads(urllib.request.urlopen(urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-Stage2"}), timeout=60).read().decode())
    for a in sorted([x for x in rel.get("assets", []) if x["name"].endswith(".tar.gz")], key=lambda x: x["name"]):
        dst = os.path.join(data_dir, a["name"])
        if not os.path.isfile(dst):
            with urllib.request.urlopen(urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-Stage2"}), timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(data_dir)
    return sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))


def full_acoustic_report(w_real: np.ndarray, w_gen: np.ndarray):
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

    Sr = np.abs(np.fft.rfft(w_real)) ** 2
    Sg = np.abs(np.fft.rfft(w_gen)) ** 2
    fr = np.fft.rfftfreq(len(w_real), d=1.0 / SR)
    bands = {}
    for name, f1, f2 in [("0-1k", 0, 1000), ("1-4k", 1000, 4000), ("4-8k", 4000, 8000), ("8-12k", 8000, 12000)]:
        m = (fr >= f1) & (fr < f2)
        bands[name] = round(float(10.0 * np.log10((np.mean(Sg[m]) + 1e-12) / (np.mean(Sr[m]) + 1e-12))), 2)

    return {
        "real_buzz_93_db": round(br, 2),
        "gen_buzz_93_db": round(bg, 2),
        "real_voiced": vr,
        "gen_voiced": vg,
        "f0_corr": round(f0_corr, 3),
        "f0_med_err_hz": round(f0_err, 2),
        "rms_real": round(float(np.sqrt(np.mean(w_real ** 2))), 4),
        "rms_gen": round(float(np.sqrt(np.mean(w_gen ** 2))), 4),
        "band_diffs_db": bands,
        "clip_samples": int(np.sum(np.abs(w_gen) > 0.985)),
    }


@torch.no_grad()
def update_ema(ema_m: nn.Module, m: nn.Module, decay: float = 0.999):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_m.buffers(), m.buffers()):
        be.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("REPO", "Aktarya/Seslab"))
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--v6-url", default="https://github.com/Aktarya/Seslab/releases/download/nsf-hifigan-v6/nsf_v6_gen.pt")
    parser.add_argument("--data-dir", default="work_stage2_data")
    parser.add_argument("--out-dir", default="out_stage2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-minutes", type=float, default=70.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if use_cuda else "CPU"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    t0_all = time.time()
    print(f"Katman 2 (DiffEQ/FIR + Restorasyon) | GPU: {gpu_name} | epochs={args.epochs}", flush=True)

    # 1. Download dataset + frozen Stage-1 v6 generator
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    v6_ckpt_path = os.path.join(args.data_dir, "nsf_v6_gen.pt")
    if not os.path.isfile(v6_ckpt_path):
        print(f"Donmus Katman-1 (v6) indiriliyor: {args.v6_url}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(args.v6_url, headers={"User-Agent": "Seslab-Stage2"}), timeout=300) as r, open(v6_ckpt_path, "wb") as f:
            shutil.copyfileobj(r, f)

    v6_ck = torch.load(v6_ckpt_path, map_location=device, weights_only=False)
    c33_mean = v6_ck["c33_mean"].astype(np.float32)
    c33_std = v6_ck["c33_std"].astype(np.float32)
    v6_epoch = int(v6_ck.get("epoch", 0))
    mel_fn = MelTransform().to(device)
    gen_v6 = NSFHiFiGANv6Generator(in_ch=N_MELS + 33).to(device).eval()
    gen_v6.load_state_dict(v6_ck["gen"])
    print(f"Katman-1 v6 yuklendi (epoch {v6_epoch}). 5 saatlik veri v6'dan geciriliyor...", flush=True)

    # 2. Synthesize v6 outputs for all clips (~3 min)
    t_syn = time.time()
    all_items = []
    val_item = None
    val_file = npz_files[-1]

    with torch.no_grad():
        for idx, fp in enumerate(npz_files):
            d = np.load(fp)
            r16 = d["real_int16"].astype(np.int16)
            v16 = d["vtl_int16"].astype(np.int16)
            m16 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float16)
            n_fr = min(len(m16), len(r16) // HOP_LENGTH, len(v16) // HOP_LENGTH)
            if fp != val_file and n_fr < args.seg_frames + 4:
                continue
            r16 = r16[:n_fr * HOP_LENGTH]
            v16 = v16[:n_fr * HOP_LENGTH]
            m16 = m16[:n_fr]

            r_f32 = r16.astype(np.float32) / 32768.0
            v_f32 = v16.astype(np.float32) / 32768.0
            f5 = extract_f0_voicing_energy(r_f32, n_fr)

            t_vtl = torch.from_numpy(v_f32).unsqueeze(0).to(device)
            v_mel = mel_fn.log_mel(t_vtl)[..., :n_fr]
            c33 = (np.concatenate([m16.astype(np.float32), f5[:, 1:4]], axis=1) - c33_mean) / c33_std
            t_c33 = torch.from_numpy(c33.T.copy()).unsqueeze(0).to(device)
            t_f0 = torch.from_numpy(f5[:, 0:1].T.copy()).unsqueeze(0).to(device)
            t_uv = torch.from_numpy(f5[:, 2:3].T.copy()).unsqueeze(0).to(device)
            t_rms = torch.from_numpy(f5[:, 4:5].T.copy()).unsqueeze(0).to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                v6_out = gen_v6(torch.cat([v_mel, t_c33], dim=1), t_f0, t_uv, t_rms)
            v6_f32 = v6_out.squeeze(0).float().cpu().numpy()
            v6_i16 = (np.clip(v6_f32, -0.99, 0.99) * 32767.0).astype(np.int16)

            entry = (r16, v6_i16, m16, f5.astype(np.float16))
            if fp == val_file:
                val_item = entry
            else:
                all_items.append(entry)
            if (idx + 1) % 150 == 0:
                print(f"  v6 sentez: {idx + 1}/{len(npz_files)} klip ({time.time() - t_syn:.1f} sn)", flush=True)

    del gen_v6, v6_ck
    if use_cuda:
        torch.cuda.empty_cache()
    print(f"v6 sentez tamamlandi: {len(all_items)} egitim + 1 dogrulama ({(time.time() - t_syn)/60.0:.2f} dk).", flush=True)

    # 3. Build Stage-2 Restorer + Discriminators
    ds = Stage2Dataset(all_items, c33_mean, c33_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    mr_stft = MultiResSTFTLoss().to(device)
    rest_raw = DiffEQRestorer(cond_ch=N_MELS + 33, hidden=256, n_layers=6).to(device)
    rest_ema = DiffEQRestorer(cond_ch=N_MELS + 33, hidden=256, n_layers=6).to(device).eval()
    rest_ema.load_state_dict(rest_raw.state_dict())
    mpd_raw = MultiPeriodDiscriminator().to(device)
    mrd_raw = MultiResolutionDiscriminator().to(device)

    n_params = sum(p.numel() for p in rest_raw.parameters()) / 1e6
    print(f"Katman-2 DiffEQRestorer: {n_params:.2f}M param", flush=True)

    opt_g = torch.optim.AdamW(rest_raw.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(
        list(mpd_raw.parameters()) + list(mrd_raw.parameters()),
        lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4
    )
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=args.lr * 0.05)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    rest = nn.DataParallel(rest_raw) if n_gpus >= 2 else rest_raw
    mpd = nn.DataParallel(mpd_raw) if n_gpus >= 2 else mpd_raw
    mrd = nn.DataParallel(mrd_raw) if n_gpus >= 2 else mrd_raw

    mel_hist, stft_hist = [], []
    t_train = time.time()
    completed_ep = 0

    for ep in range(1, args.epochs + 1):
        rest.train()
        mpd.train()
        mrd.train()
        ep_mel, ep_stft, steps = 0.0, 0.0, 0
        use_gan = ep > args.warmup_epochs

        for real, v6, c33 in loader:
            real = real.to(device)
            v6 = v6.to(device)
            c33 = c33.to(device)

            with torch.no_grad():
                v6_aug = apply_mild_degradation(v6)
                v6_mel = mel_fn.log_mel(v6_aug)
                T_min = min(v6_mel.shape[-1], c33.shape[-1])
                v6_mel = v6_mel[..., :T_min]
                c33 = c33[..., :T_min]
                v6_aug = v6_aug[..., :T_min * HOP_LENGTH]
                real = real[..., :T_min * HOP_LENGTH]
                cond = torch.cat([v6_mel, c33], dim=1)

            if use_gan:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    with torch.no_grad():
                        fake_det = rest(v6_aug, cond)
                    loss_d = mpd(real, fake_det.detach(), "disc").mean() + mrd(real, fake_det.detach(), "disc").mean()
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
                fake = rest(v6_aug, cond)
                loss_mel = F.l1_loss(mel_fn.log_mel(fake), mel_fn.log_mel(real))
                loss_stft = mr_stft(fake, real)
                loss_g = 45.0 * loss_mel + 12.0 * loss_stft
                if use_gan:
                    ap, fp = mpd(real, fake, "gen")
                    ar, fr = mrd(real, fake, "gen")
                    loss_g = loss_g + (ap.mean() + ar.mean()) + 2.0 * (fp.mean() + fr.mean())

            if not torch.isfinite(loss_g):
                raise RuntimeError(f"NaN/Inf tespit edildi! Epoch {ep}, step {steps}, mel={loss_mel.item()}, stft={loss_stft.item()}")

            opt_g.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss_g).backward()
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(rest_raw.parameters(), 10.0)
                scaler.step(opt_g)
                scaler.update()
            else:
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(rest_raw.parameters(), 10.0)
                opt_g.step()

            for p in mpd_raw.parameters():
                p.requires_grad_(True)
            for p in mrd_raw.parameters():
                p.requires_grad_(True)

            update_ema(rest_ema, rest_raw, decay=0.999)
            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            steps += 1

        sched_g.step()
        sched_d.step()
        completed_ep = ep
        mel_hist.append(ep_mel / max(1, steps))
        stft_hist.append(ep_stft / max(1, steps))
        el_m = (time.time() - t_train) / 60.0

        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Epoch {ep:3d}/{args.epochs} | Mel {mel_hist[-1]:.4f} | STFT {stft_hist[-1]:.4f} | VRAM {vram:.2f} GB | {el_m:.1f} dk", flush=True)

        if (time.time() - t0_all) / 60.0 >= args.max_minutes:
            print(f"Zaman tavani ({args.max_minutes} dk) doldu, temiz kapanis.", flush=True)
            break

    # 4. Final validation on unseen clip (clip_c4_1064.npz)
    rest_ema.eval()
    vr16, vv6_16, vm16, vf5 = val_item
    v_real = vr16.astype(np.float32) / 32768.0
    v_v6 = vv6_16.astype(np.float32) / 32768.0
    n_fr = len(vm16)

    with torch.no_grad():
        t_real = torch.from_numpy(v_real).unsqueeze(0).to(device)
        t_v6 = torch.from_numpy(v_v6).unsqueeze(0).to(device)
        v6_mel = mel_fn.log_mel(t_v6)[..., :n_fr]
        c33 = (np.concatenate([vm16.astype(np.float32), vf5[:, 1:4].astype(np.float32)], axis=1) - c33_mean) / c33_std
        t_c33 = torch.from_numpy(c33.T.copy()).unsqueeze(0).to(device)
        t_out = rest_ema(t_v6, torch.cat([v6_mel, t_c33], dim=1))

        val_v6_mel = float(F.l1_loss(mel_fn.log_mel(t_v6), mel_fn.log_mel(t_real)).item())
        val_s2_mel = float(F.l1_loss(mel_fn.log_mel(t_out), mel_fn.log_mel(t_real)).item())
        val_v6_stft = float(mr_stft(t_v6, t_real).item())
        val_s2_stft = float(mr_stft(t_out, t_real).item())
        v_s2 = t_out.squeeze(0).float().cpu().numpy()

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_v6_girdi.wav"), v_v6)
    write_wav_24k(os.path.join(args.out_dir, "val_stage2_cikti.wav"), v_s2)

    ckpt_path = os.path.join(args.out_dir, "stage2_restorer_gen.pt")
    torch.save({
        "restorer": rest_ema.state_dict(),
        "c33_mean": c33_mean,
        "c33_std": c33_std,
        "v6_epoch": v6_epoch,
        "stage2_epoch": completed_ep,
    }, ckpt_path)

    diag_v6 = full_acoustic_report(v_real, v_v6)
    diag_s2 = full_acoustic_report(v_real, v_s2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = list(range(1, len(mel_hist) + 1))
    axes[0].plot(xs, mel_hist, label="Train Mel L1", color="#2563eb", lw=2)
    axes[0].axhline(val_v6_mel, color="#dc2626", ls=":", label=f"v6 Girdi ({val_v6_mel:.4f})")
    axes[0].axhline(val_s2_mel, color="#16a34a", ls="--", label=f"Katman-2 ({val_s2_mel:.4f})")
    axes[0].set_title("Katman-2 (DiffEQ/FIR + Restorasyon) Mel L1")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(xs, stft_hist, label="Train MR-STFT", color="#ea580c", lw=2)
    axes[1].axhline(val_v6_stft, color="#dc2626", ls=":", label=f"v6 Girdi ({val_v6_stft:.4f})")
    axes[1].axhline(val_s2_stft, color="#16a34a", ls="--", label=f"Katman-2 ({val_s2_stft:.4f})")
    axes[1].set_title("Katman-2 MR-STFT")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_stage2_grafik.png"), dpi=180)
    plt.close()

    elapsed_total = round((time.time() - t0_all) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "Katman-2 DiffEQ/FIR + Hafif Restorasyon Agi (v6 373ep uzerinde)",
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": peak_vram,
        "params_m": round(n_params, 2),
        "epochs_completed": completed_ep,
        "val_clip": os.path.basename(val_file),
        "val_v6_mel_l1": round(val_v6_mel, 4),
        "val_stage2_mel_l1": round(val_s2_mel, 4),
        "val_v6_mrstft": round(val_v6_stft, 4),
        "val_stage2_mrstft": round(val_s2_stft, 4),
        "diag_v6": diag_v6,
        "diag_stage2": diag_s2,
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": elapsed_total,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_stage2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE STAGE2:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
