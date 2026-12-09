#!/usr/bin/env python3
"""
Seslab Adim 3 (v5): NSF-HiFiGAN (Neural Source-Filter + BigVGAN Snake + MPD/MRD)
A100 40GB / Colab & Kaggle uyumlu, sifir-iSTFT surekli fazli harmonik ses sentezi.

Mimari ozeti:
- Girdi: 80-band VTL log-Mel + 30 motor + 3 prozodi (log_f0, voicing, log_rms) = 113 kanal (hop=256, 93.75 Hz)
- Source: Surekli fazli 8-harmonik sinus + nefes gurultusu (24 kHz, kare siniri ve 93.75 Hz viziltisi yok)
- Filter: HiFi-GAN v1 (512 kanal, upsample [8,4,4,2]) + Snake1d aktivasyon + her katmanda kaynak enjeksiyonu
- Discriminator: Multi-Period (2,3,5,7,11) + Multi-Resolution STFT (512,1024,2048)
- Kayip: 45*Mel + 10*MR-STFT + 2*FM + 1*LSGAN (tamamen faz-kaymasina duyarsiz!)
- A100 optimizasyonu: Native BF16 + TF32 + EMA(0.999) + seg_frames=128 (1.37 sn) + num_workers=4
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
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch.nn.utils.parametrizations import weight_norm, spectral_norm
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
    """Vektorel FFT otokorelasyon ile (f0_hz, log_f0, voicing, log_rms) cikarimi -> (n_frames, 4)."""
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
    f0_hz = np.where(voiced > 0.5, sr / np.maximum(best_lag, 1), 0.0).astype(np.float32)
    log_f0 = np.where(voiced > 0.5, np.log(np.maximum(f0_hz, 50.0)), 0.0).astype(np.float32)
    return np.stack([f0_hz, log_f0, voiced, log_rms], axis=1)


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
    """BigVGAN periyodik aktivasyonu: x + (1/alpha) * sin^2(alpha * x). Metalik tizligi yok eder."""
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


class SourceModuleHnNSF(nn.Module):
    """
    Surekli fazli harmonik ses teli uyaricisi (RVC / NSF-HiFiGAN).
    Kare siniri yoktur: 24 kHz ornek bazli kumulatif faz integrali ile 8 harmonik uretir.
    """
    def __init__(self, sr: int = SR, harmonic_num: int = 7, sine_amp: float = 0.1, noise_std: float = 0.003):
        super().__init__()
        self.sr = sr
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.merge = nn.Linear(self.dim, 1)

    def forward(self, f0_hz: torch.Tensor, voicing: torch.Tensor, total_samples: int) -> torch.Tensor:
        # f0_hz: [B, 1, T_frames], voicing: [B, 1, T_frames]
        with torch.amp.autocast("cuda", enabled=False):
            f0_up = F.interpolate(f0_hz.float(), size=total_samples, mode="linear", align_corners=False)
            uv_up = F.interpolate(voicing.float(), size=total_samples, mode="nearest")

            B = f0_up.shape[0]
            # Harmonik katlari: [1, 2, ..., harmonic_num+1]
            harm_mult = torch.arange(1, self.dim + 1, device=f0_up.device, dtype=torch.float32).view(1, self.dim, 1)
            f0_harm = f0_up * harm_mult  # [B, H, L]

            # Nyquist uzerindeki harmonikleri sustur (aliasing onleme)
            nyq_mask = (f0_harm < (self.sr * 0.48)).float()

            # Surekli kumulatif faz: 2*pi * cumsum(f / sr)
            rad_per_sample = (f0_harm / self.sr) % 1.0
            if self.training:
                init_phase = torch.rand(B, self.dim, 1, device=f0_up.device)
                init_phase[:, 0, :] = 0.0
            else:
                init_phase = torch.zeros(B, self.dim, 1, device=f0_up.device)

            phase = 2.0 * math.pi * (torch.cumsum(rad_per_sample, dim=-1) + init_phase)
            sines = torch.sin(phase) * self.sine_amp * nyq_mask * uv_up

            # Otumlu yerlerde cok hafif nefes, otumsuz yerlerde saf nefes/gurultu
            noise_amp = uv_up * self.noise_std + (1.0 - uv_up) * (self.sine_amp / 3.0)
            noise = torch.randn_like(sines) * noise_amp
            sig = sines + noise  # [B, H, L]

            merged = torch.tanh(self.merge(sig.transpose(1, 2))).transpose(1, 2)  # [B, 1, L]
        return merged


class NSFHiFiGANGenerator(nn.Module):
    def __init__(self, in_ch: int = 113, upsample_initial_channel: int = 512,
                 upsample_rates=(8, 4, 4, 2), upsample_kernels=(16, 8, 8, 4),
                 resblock_kernels=(3, 7, 11), resblock_dilations=((1, 3, 5), (1, 3, 5), (1, 3, 5))):
        super().__init__()
        self.upsample_rates = upsample_rates
        self.num_kernels = len(resblock_kernels)
        self.source = SourceModuleHnNSF(sr=SR, harmonic_num=7)

        self.conv_pre = weight_norm(nn.Conv1d(in_ch, upsample_initial_channel, 7, 1, padding=3))

        self.ups = nn.ModuleList()
        self.noise_convs = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        ch = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernels)):
            out_ch = ch // 2
            self.ups.append(weight_norm(nn.ConvTranspose1d(ch, out_ch, k, u, padding=(k - u) // 2)))

            # Kaynak sinyalini bu katmanin cozunurlugune indirgeyen stride hesapla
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

    def forward(self, cond: torch.Tensor, f0_hz: torch.Tensor, voicing: torch.Tensor) -> torch.Tensor:
        # cond: [B, 113, T], f0_hz: [B, 1, T], voicing: [B, 1, T]
        T = cond.shape[-1]
        total_samples = T * HOP_LENGTH
        har_source = self.source(f0_hz, voicing, total_samples).to(cond.dtype)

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


class DiscriminatorP(nn.Module):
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


class DiscriminatorR(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win))
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 3), padding=(1, 1))),
        ])
        self.conv_post = spectral_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        fmap = []
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                x.squeeze(1).float(), self.n_fft, self.hop, self.win,
                window=self.window, center=True, return_complex=True
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7).unsqueeze(1)
        h = mag.to(x.dtype)
        for c in self.convs:
            h = F.leaky_relu(c(h), 0.1)
            fmap.append(h)
        h = self.conv_post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class CombinedDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([DiscriminatorP(p) for p in [2, 3, 5, 7, 11]])
        self.mrd = nn.ModuleList([
            DiscriminatorR(1024, 120, 600),
            DiscriminatorR(2048, 240, 1200),
            DiscriminatorR(512, 50, 240),
        ])

    def forward(self, y: torch.Tensor):
        x = y.unsqueeze(1)
        outs, fmaps = [], []
        for d in self.mpd:
            o, f = d(x)
            outs.append(o)
            fmaps.append(f)
        for d in self.mrd:
            o, f = d(x)
            outs.append(o)
            fmaps.append(f)
        return outs, fmaps


def disc_loss_fn(real_outs, fake_outs):
    loss = 0.0
    for dr, df in zip(real_outs, fake_outs):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(df ** 2)
    return loss / len(real_outs)


def gen_adv_fm_loss(real_fmaps, fake_outs, fake_fmaps):
    adv = 0.0
    for df in fake_outs:
        adv = adv + torch.mean((1.0 - df) ** 2)
    adv = adv / len(fake_outs)

    fm = 0.0
    n_maps = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            fm = fm + F.l1_loss(ff, rf.detach())
            n_maps += 1
    fm = fm / max(1, n_maps)
    return adv, fm


class AlignedNSFDataset(Dataset):
    """5h veriyi sikistirilmis int16/float16 olarak RAM'de tutar; (real, vtl, motor30, f0_4ch) dondurur."""
    def __init__(self, npz_files, seg_frames=128):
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
            f4 = extract_f0_voicing_energy(r_f32, n_frames).astype(np.float16)  # (f0_hz, log_f0, voicing, log_rms)

            self.items.append((r16, v16, m16, f4, os.path.basename(fp)))
            if idx % 10 == 0:
                all_m.append(m16.astype(np.float32))
                all_f.append(f4[:, 1:].astype(np.float32))  # (log_f0, voicing, log_rms)

        m_cat = np.concatenate(all_m, axis=0)
        f_cat = np.concatenate(all_f, axis=0)
        c33 = np.concatenate([m_cat, f_cat], axis=1)
        self.c33_mean = c33.mean(axis=0).astype(np.float32)
        self.c33_std = np.maximum(c33.std(axis=0), 1e-4).astype(np.float32)
        print(f"Dataset hazir: {len(self.items)} klip ({time.time() - t0:.1f} sn, F0/Voicing/Enerji cikarildi).", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        r16, v16, m16, f4, _ = self.items[idx]
        n_frames = len(m16)
        start = random.randint(0, n_frames - self.seg_frames)
        s0 = start * HOP_LENGTH
        s1 = s0 + self.seg_samples

        real = torch.from_numpy(r16[s0:s1].astype(np.float32) / 32768.0)
        vtl = torch.from_numpy(v16[s0:s1].astype(np.float32) / 32768.0)
        m_seg = m16[start:start + self.seg_frames].astype(np.float32)
        f_seg = f4[start:start + self.seg_frames].astype(np.float32)

        f0_hz = torch.from_numpy(f_seg[:, 0:1].T.copy())      # [1, T]
        voicing = torch.from_numpy(f_seg[:, 2:3].T.copy())    # [1, T]
        c33 = np.concatenate([m_seg, f_seg[:, 1:]], axis=1)   # [T, 33]
        c33 = (c33 - self.c33_mean) / self.c33_std
        c33 = torch.from_numpy(c33.T.copy())                  # [33, T]
        return real, vtl, c33, f0_hz, voicing


def download_dataset(repo: str, tag: str, data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if len(existing) >= 50:
        print(f"Yerel veri bulundu: {len(existing)} .npz klip.", flush=True)
        return existing

    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-NSF-HiFiGAN"})
    rel = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    tar_assets = [a for a in rel.get("assets", []) if a["name"].endswith(".tar.gz")]
    print(f"Release {tag}: {len(tar_assets)} parca indiriliyor...", flush=True)
    for a in sorted(tar_assets, key=lambda x: x["name"]):
        dst = os.path.join(data_dir, a["name"])
        if not os.path.isfile(dst):
            print(f"  Indiriliyor: {a['name']} ({a['size'] / 1048576:.1f} MB)", flush=True)
            req_dl = urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-NSF-HiFiGAN"})
            with urllib.request.urlopen(req_dl, timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(data_dir)
    return sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))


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
        f4 = extract_f0_voicing_energy(wav, n_fr)
        voiced = f4[:, 2] > 0.5
        return buzz, int(voiced.sum()), f4[:, 0], voiced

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
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--data-dir", default="work_nsf_data")
    parser.add_argument("--out-dir", default="out_nsf_hifigan")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seg-frames", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-minutes", type=float, default=120.0)
    parser.add_argument("--resume-path", default="")
    parser.add_argument("--save-every", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    print(f"Cihaz: {gpu_name} | AMP: {amp_dtype} | batch={args.batch_size} | seg={args.seg_frames} ({args.seg_frames*HOP_LENGTH/SR:.2f}s)", flush=True)

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    val_file = npz_files[-1]
    train_files = npz_files[:-1]

    ds = AlignedNSFDataset(train_files, seg_frames=args.seg_frames)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=use_cuda,
        persistent_workers=(args.num_workers > 0)
    )

    mel_fn = MelTransform().to(device)
    mr_stft = MultiResSTFTLoss().to(device)
    gen = NSFHiFiGANGenerator(in_ch=N_MELS + 33).to(device)
    gen_ema = copy.deepcopy(gen).eval()
    disc = CombinedDiscriminator().to(device)

    n_params_g = sum(p.numel() for p in gen.parameters()) / 1e6
    n_params_d = sum(p.numel() for p in disc.parameters()) / 1e6
    print(f"NSF-HiFiGAN Generator: {n_params_g:.2f}M param | Discriminator (MPD+MRD): {n_params_d:.2f}M param", flush=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=args.lr * 0.05)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    start_epoch = 0
    if args.resume_path and os.path.isfile(args.resume_path):
        ck = torch.load(args.resume_path, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        gen_ema.load_state_dict(ck.get("gen_ema", ck["gen"]))
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        start_epoch = int(ck.get("epoch", 0))
        print(f"Devam ediliyor: {args.resume_path} (epoch {start_epoch})", flush=True)

    mel_hist, stft_hist, adv_hist = [], [], []
    t_start = time.time()
    completed_epochs = 0

    for ep in range(1, args.epochs + 1):
        gen.train()
        disc.train()
        ep_mel, ep_stft, ep_adv, steps = 0.0, 0.0, 0.0, 0
        use_gan = (ep + start_epoch) > args.warmup_epochs

        for real, vtl, c33, f0_hz, voicing in loader:
            real = real.to(device, non_blocking=True)
            vtl = vtl.to(device, non_blocking=True)
            c33 = c33.to(device, non_blocking=True)
            f0_hz = f0_hz.to(device, non_blocking=True)
            voicing = voicing.to(device, non_blocking=True)

            with torch.no_grad():
                vtl_mel = mel_fn.log_mel(vtl)  # [B, 80, T]
                T_min = min(vtl_mel.shape[-1], c33.shape[-1])
                vtl_mel = vtl_mel[..., :T_min]
                c33 = c33[..., :T_min]
                f0_hz = f0_hz[..., :T_min]
                voicing = voicing[..., :T_min]
                real = real[..., :T_min * HOP_LENGTH]
                cond = torch.cat([vtl_mel, c33], dim=1)

            # 1. Discriminator step
            if use_gan:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    with torch.no_grad():
                        fake_det = gen(cond, f0_hz, voicing)
                    r_outs, _ = disc(real)
                    f_outs, _ = disc(fake_det.detach())
                    loss_d = disc_loss_fn(r_outs, f_outs)
                opt_d.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss_d).backward()
                    scaler.step(opt_d)
                else:
                    loss_d.backward()
                    opt_d.step()

            # 2. Generator step
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                fake = gen(cond, f0_hz, voicing)
                loss_mel = F.l1_loss(mel_fn.log_mel(fake), mel_fn.log_mel(real))
                loss_stft = mr_stft(fake, real)
                loss_g = 45.0 * loss_mel + 10.0 * loss_stft
                if use_gan:
                    _, r_fmaps = disc(real)
                    f_outs, f_fmaps = disc(fake)
                    loss_adv, loss_fm = gen_adv_fm_loss(r_fmaps, f_outs, f_fmaps)
                    loss_g = loss_g + 1.0 * loss_adv + 2.0 * loss_fm
                else:
                    loss_adv = torch.tensor(0.0, device=device)

            opt_g.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss_g).backward()
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
                scaler.step(opt_g)
                scaler.update()
            else:
                loss_g.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
                opt_g.step()
            for p in disc.parameters():
                p.requires_grad_(True)

            update_ema(gen_ema, gen, decay=0.999)

            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            ep_adv += float(loss_adv.item())
            steps += 1

        sched_g.step()
        sched_d.step()
        completed_epochs = ep
        m_avg = ep_mel / max(1, steps)
        s_avg = ep_stft / max(1, steps)
        a_avg = ep_adv / max(1, steps)
        mel_hist.append(m_avg)
        stft_hist.append(s_avg)
        adv_hist.append(a_avg)

        elapsed_min = (time.time() - t_start) / 60.0
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Epoch {start_epoch + ep:3d} | Mel {m_avg:.4f} | STFT {s_avg:.4f} | Adv {a_avg:.3f} | VRAM {vram:.2f} GB | {elapsed_min:.1f} dk", flush=True)

        if ep % args.save_every == 0:
            ck_path = os.path.join(args.out_dir, "nsf_hifigan_ckpt.pt")
            torch.save({
                "gen": gen.state_dict(),
                "gen_ema": gen_ema.state_dict(),
                "disc": disc.state_dict(),
                "c33_mean": ds.c33_mean,
                "c33_std": ds.c33_std,
                "epoch": start_epoch + ep,
            }, ck_path)
            print(f"  [Yedek] Epoch {start_epoch + ep} kaydedildi -> {ck_path}", flush=True)

        if elapsed_min >= args.max_minutes:
            print(f"Zaman tavani ({args.max_minutes} dk) doldu, temiz kapanis.", flush=True)
            break

    # Final validation on unseen clip (using EMA weights!)
    gen_ema.eval()
    d = np.load(val_file)
    v_real = (d["real_int16"].astype(np.float32) / 32768.0) if "real_int16" in d else d["real_wav"].astype(np.float32)
    v_vtl = (d["vtl_int16"].astype(np.float32) / 32768.0) if "vtl_int16" in d else d["vtl_wav"].astype(np.float32)
    v_m = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
    n_fr = min(len(v_m), len(v_real) // HOP_LENGTH, len(v_vtl) // HOP_LENGTH)
    v_real = v_real[:n_fr * HOP_LENGTH]
    v_vtl = v_vtl[:n_fr * HOP_LENGTH]
    v_m = v_m[:n_fr]
    v_f4 = extract_f0_voicing_energy(v_real, n_fr)

    with torch.no_grad():
        t_real = torch.from_numpy(v_real).unsqueeze(0).to(device)
        t_vtl = torch.from_numpy(v_vtl).unsqueeze(0).to(device)
        v_mel = mel_fn.log_mel(t_vtl)[..., :n_fr]
        c33 = (np.concatenate([v_m, v_f4[:, 1:]], axis=1) - ds.c33_mean) / ds.c33_std
        t_c33 = torch.from_numpy(c33.T.copy()).unsqueeze(0).to(device)
        t_f0 = torch.from_numpy(v_f4[:, 0:1].T.copy()).unsqueeze(0).to(device)
        t_uv = torch.from_numpy(v_f4[:, 2:3].T.copy()).unsqueeze(0).to(device)
        t_cond = torch.cat([v_mel, t_c33], dim=1)

        t_out = gen_ema(t_cond, t_f0, t_uv)
        val_vtl_mel = float(F.l1_loss(mel_fn.log_mel(t_vtl), mel_fn.log_mel(t_real)).item())
        val_out_mel = float(F.l1_loss(mel_fn.log_mel(t_out), mel_fn.log_mel(t_real)).item())
        val_vtl_stft = float(mr_stft(t_vtl, t_real).item())
        val_out_stft = float(mr_stft(t_out, t_real).item())
        v_out = t_out.squeeze(0).float().cpu().numpy()

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), v_real)
    write_wav_24k(os.path.join(args.out_dir, "val_vtl_girdi.wav"), v_vtl)
    write_wav_24k(os.path.join(args.out_dir, "val_nsf_cikti.wav"), v_out)

    ckpt_path = os.path.join(args.out_dir, "nsf_hifigan_gen.pt")
    torch.save({
        "gen": gen_ema.state_dict(),
        "c33_mean": ds.c33_mean,
        "c33_std": ds.c33_std,
        "epoch": start_epoch + completed_epochs,
    }, ckpt_path)

    full_ckpt = os.path.join(args.out_dir, "nsf_hifigan_ckpt.pt")
    torch.save({
        "gen": gen.state_dict(),
        "gen_ema": gen_ema.state_dict(),
        "disc": disc.state_dict(),
        "c33_mean": ds.c33_mean,
        "c33_std": ds.c33_std,
        "epoch": start_epoch + completed_epochs,
    }, full_ckpt)

    diag = acoustic_diagnostic(v_real, v_out)

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = list(range(start_epoch + 1, start_epoch + completed_epochs + 1))
    axes[0].plot(xs, mel_hist, label="Train Mel L1", color="#2563eb", lw=2)
    axes[0].axhline(val_out_mel, color="#16a34a", ls="--", label=f"Val Mel ({val_out_mel:.4f})")
    axes[0].set_title("NSF-HiFiGAN Mel L1")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(xs, stft_hist, label="Train MR-STFT", color="#ea580c", lw=2)
    axes[1].axhline(val_out_stft, color="#16a34a", ls="--", label=f"Val MR-STFT ({val_out_stft:.4f})")
    axes[1].set_title("NSF-HiFiGAN MR-STFT")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_nsf_grafik.png"), dpi=180)
    plt.close()

    elapsed_total = round((time.time() - t_start) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")
    summary = {
        "version": "NSF-HiFiGAN v5 (Continuous Harmonic Source + Snake1d + MPD/MRD + EMA)",
        "gpu": gpu_name,
        "peak_vram_gb": peak_vram,
        "generator_params_m": round(n_params_g, 2),
        "epochs_total": start_epoch + completed_epochs,
        "val_clip": os.path.basename(val_file),
        "val_vtl_mel_l1": round(val_vtl_mel, 4),
        "val_nsf_mel_l1": round(val_out_mel, 4),
        "val_vtl_mrstft": round(val_vtl_stft, 4),
        "val_nsf_mrstft": round(val_out_stft, 4),
        "acoustic_diag": diag,
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": elapsed_total,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_nsf_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== NSF-HiFiGAN TAMAMLANDI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
