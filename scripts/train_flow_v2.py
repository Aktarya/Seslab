#!/usr/bin/env python3
"""
Seslab Adim 3 (Flow Matching v2 + BigVGAN v2):
- 16-kanalli Harmonik/Fourier F0 kodlamasi (disaridan tek F0, model icinde 16 yuksek cozunurluklu kanal)
- 33 fiziksel parametre + 16 Harmonik F0 (49 ozellik) -> 12 blogun TAMAMINA kare-bazli AdaLN/FiLM enjeksiyonu
- Delta-Mel zamansal duzgunluk kaybi (kareler arasi mikro-titreme ve kulaklik cizirtisini bastirir)
- Ust frekans (4-12 kHz) bant agirlikli OT-CFM kaybi + Logit-Normal zaman orneklemesi
- 32 adimli Sway Sampling Midpoint ODE + CFG (1.0 / 1.25 / 1.35) kiyaslamasi -> Hazir BigVGAN v2 (24 kHz)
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
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 100
SIGMA_MIN = 1e-4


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


def load_bigvgan_v2(bigvgan_dir: str, device: torch.device):
    sys.path.insert(0, os.path.abspath(bigvgan_dir))
    import bigvgan
    from env import AttrDict
    from meldataset import get_mel_spectrogram
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download("nvidia/bigvgan_v2_24khz_100band_256x", "config.json")
    pt_path = hf_hub_download("nvidia/bigvgan_v2_24khz_100band_256x", "bigvgan_generator.pt")
    with open(cfg_path, "r", encoding="utf-8") as cf:
        h = AttrDict(json.load(cf))
    model = bigvgan.BigVGAN(h, use_cuda_kernel=False)
    sd = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["generator"] if "generator" in sd else sd, strict=False)
    model.remove_weight_norm()
    model = model.eval().to(device)
    return model, h, get_mel_spectrogram


def download_dataset(repo: str, tag: str, data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if len(existing) >= 50:
        return existing
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    rel = json.loads(urllib.request.urlopen(
        urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-FlowV2"}),
        timeout=60,
    ).read().decode())
    for a in sorted([x for x in rel.get("assets", []) if x["name"].endswith(".tar.gz")], key=lambda x: x["name"]):
        dst = os.path.join(data_dir, a["name"])
        if not os.path.isfile(dst):
            with urllib.request.urlopen(
                urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-FlowV2"}), timeout=300
            ) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(data_dir)
    return sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))


# ---- Flow Matching v2: Harmonic F0 + Per-Block 49-ch Physical AdaLN-Zero ConvNeXt ----
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class FlowBlockV2(nn.Module):
    """Frame-level AdaLN-Zero Dilated ConvNeXt block conditioned on BOTH flow time t AND physical params."""
    def __init__(self, dim: int, dilation: int = 1, kernel_size: int = 7, dropout: float = 0.05):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw1 = nn.Linear(dim, dim * 3)
        self.pw2 = nn.Linear(dim * 3, dim)
        self.drop = nn.Dropout(dropout)
        self.ada_lin = nn.Linear(dim, dim * 3)
        nn.init.zeros_(self.ada_lin.weight)
        nn.init.zeros_(self.ada_lin.bias)

    def forward(self, x: torch.Tensor, cond_t: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], cond_t: [B, T, D]
        s, sh, g = self.ada_lin(F.silu(cond_t)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + s) + sh
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return x + g * h


class FlowMelNetV2(nn.Module):
    """
    Flow Matching v2:
    - Expands scalar log_f0 (channel 30 of c33) into 16 harmonic sin/cos channels
    - Projects all 49 physical features (33 params + 16 Harmonic F0) and injects into EVERY block via frame-level AdaLN-Zero
    - 12-layer Multi-Scale Dilated ConvNeXt (dilations 1,2,4,8 x 3 -> ~2.9s receptive field, 100% length-invariant)
    """
    def __init__(self, mel_dim: int = N_MELS, phys_dim: int = 33, n_f0_harm: int = 8, dim: int = 512, n_layers: int = 12):
        super().__init__()
        self.mel_dim = mel_dim
        self.phys_dim = phys_dim
        self.n_f0_harm = n_f0_harm
        total_phys = phys_dim + 2 * n_f0_harm  # 33 + 16 = 49
        self.register_buffer("f0_freqs", torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=torch.float32).view(1, n_f0_harm, 1))

        self.time_emb = SinusoidalTimeEmb(dim)
        self.phys_proj = nn.Sequential(
            nn.Conv1d(total_phys, dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(dim, dim, kernel_size=1),
        )
        self.in_conv = nn.Sequential(
            nn.Conv1d(mel_dim + mel_dim + total_phys, dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
        )
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList([
            FlowBlockV2(dim=dim, dilation=dilations[i % len(dilations)], kernel_size=7, dropout=0.05)
            for i in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Linear(dim, dim * 2)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        self.out_proj = nn.Linear(dim, mel_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _expand_phys(self, c33: torch.Tensor, active_mask: torch.Tensor = None) -> torch.Tensor:
        # c33: [B, 33, T]; index 30 is normalized log_f0
        f0_ch = c33[:, 30:31, :].float()
        ang = f0_ch * self.f0_freqs
        f0_harm = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1).to(c33.dtype)  # [B, 16, T]
        phys49 = torch.cat([c33, f0_harm], dim=1)  # [B, 49, T]
        if active_mask is not None:
            phys49 = phys49 * active_mask
        return phys49

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, active_mask: torch.Tensor = None) -> torch.Tensor:
        # x_t: [B, 100, T], t: [B], cond: [B, 133, T] = [vtl_mel(100), c33(33)]
        vtl_mel = cond[:, :self.mel_dim, :]
        c33 = cond[:, self.mel_dim:, :]
        phys49 = self._expand_phys(c33, active_mask=active_mask)
        if active_mask is not None:
            vtl_mel = vtl_mel * active_mask

        t_emb = self.time_emb(t).unsqueeze(1)                      # [B, 1, D]
        phys_emb = self.phys_proj(phys49).transpose(1, 2)          # [B, T, D]
        cond_t = t_emb + phys_emb                                  # [B, T, D]

        h = self.in_conv(torch.cat([x_t, vtl_mel, phys49], dim=1)).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, cond_t)
        s, sh = self.final_ada(F.silu(cond_t)).chunk(2, dim=-1)
        h = self.final_norm(h) * (1.0 + s) + sh
        return self.out_proj(h).transpose(1, 2)


@torch.no_grad()
def sample_ode_midpoint(model: nn.Module, cond: torch.Tensor, steps: int = 32, cfg_scale: float = 1.0, sway_coef: float = -0.5, seed: int = 42) -> torch.Tensor:
    B, _, T = cond.shape
    gen = torch.Generator(device=cond.device)
    gen.manual_seed(seed)
    x = torch.randn((B, N_MELS, T), generator=gen, device=cond.device, dtype=torch.float32)
    zero_cond = torch.zeros_like(cond) if cfg_scale != 1.0 else None
    zero_mask = torch.zeros((B, 1, 1), device=cond.device, dtype=cond.dtype) if cfg_scale != 1.0 else None

    u = torch.linspace(0.0, 1.0, steps + 1, device=cond.device, dtype=torch.float32)
    t_grid = u + sway_coef * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
    t_grid[0] = 0.0
    t_grid[-1] = 1.0

    def vel(x_in, t_val):
        t_b = torch.full((B,), float(t_val), device=cond.device, dtype=torch.float32)
        if cfg_scale == 1.0:
            return model(x_in, t_b, cond).float()
        v_c = model(x_in, t_b, cond).float()
        v_u = model(x_in, t_b, zero_cond, active_mask=zero_mask).float()
        return v_u + cfg_scale * (v_c - v_u)

    for i in range(steps):
        t0 = float(t_grid[i].item())
        t1 = float(t_grid[i + 1].item())
        dt = t1 - t0
        v0 = vel(x, t0)
        x_mid = x + 0.5 * dt * v0
        v_mid = vel(x_mid, t0 + 0.5 * dt)
        x = x + dt * v_mid
    return x


class FlowMelDataset(Dataset):
    def __init__(self, items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=256):
        self.items = items
        self.real_mean = real_mean
        self.real_std = real_std
        self.vtl_mean = vtl_mean
        self.vtl_std = vtl_std
        self.c33_mean = c33_mean
        self.c33_std = c33_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rm, vm, c33 = self.items[idx]
        T = rm.shape[-1]
        if T > self.seg_frames:
            s = random.randint(0, T - self.seg_frames)
            rm = rm[:, s:s + self.seg_frames].astype(np.float32)
            vm = vm[:, s:s + self.seg_frames].astype(np.float32)
            c33 = c33[:, s:s + self.seg_frames].astype(np.float32)
        else:
            pad = self.seg_frames - T
            rm = np.pad(rm.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            vm = np.pad(vm.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            c33 = np.pad(c33.astype(np.float32), ((0, 0), (0, pad)), mode="edge")

        rm_n = (rm - self.real_mean) / self.real_std
        vm_n = (vm - self.vtl_mean) / self.vtl_std
        c33_n = (c33 - self.c33_mean) / self.c33_std
        cond = np.concatenate([vm_n, c33_n], axis=0)
        return torch.from_numpy(rm_n.copy()), torch.from_numpy(cond.copy())


def full_acoustic_report(w_real: np.ndarray, w_gen: np.ndarray):
    L = min(len(w_real), len(w_gen))
    w_real, w_gen = w_real[:L], w_gen[:L]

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

    frames_r = np.lib.stride_tricks.sliding_window_view(w_real, N_FFT)[::HOP_LENGTH]
    frames_g = np.lib.stride_tricks.sliding_window_view(w_gen, N_FFT)[::HOP_LENGTH]
    sil_r = float(20.0 * np.log10(np.percentile(np.sqrt(np.mean(frames_r ** 2, axis=-1)), 10) + 1e-8))
    sil_g = float(20.0 * np.log10(np.percentile(np.sqrt(np.mean(frames_g ** 2, axis=-1)), 10) + 1e-8))

    return {
        "real_buzz_93_db": round(br, 2),
        "gen_buzz_93_db": round(bg, 2),
        "real_voiced": vr,
        "gen_voiced": vg,
        "f0_corr": round(f0_corr, 3),
        "f0_med_err_hz": round(f0_err, 2),
        "rms_real": round(float(np.sqrt(np.mean(w_real ** 2))), 4),
        "rms_gen": round(float(np.sqrt(np.mean(w_gen ** 2))), 4),
        "silence_p10_real_db": round(sil_r, 2),
        "silence_p10_gen_db": round(sil_g, 2),
        "band_diffs_db": bands,
        "clip_samples": int(np.sum(np.abs(w_gen) > 0.985)),
    }


def mr_stft_loss(pred: torch.Tensor, target: torch.Tensor) -> float:
    configs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
    total = 0.0
    p, t = pred.float(), target.float()
    for n_fft, hop, win_len in configs:
        w = torch.hann_window(win_len, device=p.device)
        sp = torch.stft(p, n_fft, hop, win_len, window=w, center=True, return_complex=True)
        st = torch.stft(t, n_fft, hop, win_len, window=w, center=True, return_complex=True)
        mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
        mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)
        sc = torch.norm(mt - mp, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-6)
        lm = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
        total += float((sc.mean() + lm).item())
    return total / len(configs)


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
    parser.add_argument("--bigvgan-dir", default="BigVGAN")
    parser.add_argument("--data-dir", default="work_flow_v2_data")
    parser.add_argument("--out-dir", default="out_flow_v2")
    parser.add_argument("--resume-url", default="")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--sway-coef", type=float, default=-0.5)
    parser.add_argument("--max-minutes", type=float, default=68.0)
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
    print(f"Seslab Flow Matching v2 (Harmonic F0 + Per-Block 49ch + Delta-Mel) | GPU: {gpu_name} | target={args.epochs}", flush=True)

    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    t_prep = time.time()

    all_items = []
    val_item = None
    val_real_wav = None
    val_file = [p for p in npz_files if "1064" in os.path.basename(p)]
    val_file = val_file[0] if val_file else npz_files[-1]

    sum_rm, sum_rm2, sum_vm, sum_vm2, sum_c, sum_c2, total_fr = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for idx, fp in enumerate(npz_files):
            d = np.load(fp)
            r16 = d["real_int16"].astype(np.int16)
            v16 = d["vtl_int16"].astype(np.int16)
            m16 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)

            r_f32 = r16.astype(np.float32) / 32768.0
            v_f32 = v16.astype(np.float32) / 32768.0
            rm_t = get_mel_spec(torch.from_numpy(r_f32).unsqueeze(0), h_bv).squeeze(0).numpy()
            vm_t = get_mel_spec(torch.from_numpy(v_f32).unsqueeze(0), h_bv).squeeze(0).numpy()
            n_fr = min(len(m16), rm_t.shape[-1], vm_t.shape[-1])
            if fp != val_file and n_fr < 64:
                continue

            rm_t = rm_t[:, :n_fr].astype(np.float32)
            vm_t = vm_t[:, :n_fr].astype(np.float32)
            f5 = extract_f0_voicing_energy(r_f32[:n_fr * HOP_LENGTH], n_fr)
            c33 = np.concatenate([m16[:n_fr], f5[:, 1:4]], axis=1).T.astype(np.float32)

            entry = (rm_t.astype(np.float16), vm_t.astype(np.float16), c33.astype(np.float16))
            if fp == val_file:
                val_item = entry
                val_real_wav = r_f32[:n_fr * HOP_LENGTH]
            else:
                all_items.append(entry)
                sum_rm = sum_rm + rm_t.sum(axis=1, keepdims=True)
                sum_rm2 = sum_rm2 + (rm_t ** 2).sum(axis=1, keepdims=True)
                sum_vm = sum_vm + vm_t.sum(axis=1, keepdims=True)
                sum_vm2 = sum_vm2 + (vm_t ** 2).sum(axis=1, keepdims=True)
                sum_c = sum_c + c33.sum(axis=1, keepdims=True)
                sum_c2 = sum_c2 + (c33 ** 2).sum(axis=1, keepdims=True)
                total_fr += n_fr

    bigvgan_model = bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    real_mean = (sum_rm / total_fr).astype(np.float32)
    real_std = np.maximum(np.sqrt(np.maximum(sum_rm2 / total_fr - real_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    vtl_mean = (sum_vm / total_fr).astype(np.float32)
    vtl_std = np.maximum(np.sqrt(np.maximum(sum_vm2 / total_fr - vtl_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    c33_mean = (sum_c / total_fr).astype(np.float32)
    c33_std = np.maximum(np.sqrt(np.maximum(sum_c2 / total_fr - c33_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    print(f"On-hazirlik: {len(all_items)} klip, {total_fr} kare ({time.time() - t_prep:.1f} sn)", flush=True)

    v_rm = val_item[0].astype(np.float32)
    v_vm = val_item[1].astype(np.float32)
    v_c33 = val_item[2].astype(np.float32)
    val_vtl_mel_l1 = float(F.l1_loss(torch.from_numpy(v_vm), torch.from_numpy(v_rm)).item())

    ds = FlowMelDataset(all_items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    net_raw = FlowMelNetV2(mel_dim=N_MELS, phys_dim=33, n_f0_harm=8, dim=512, n_layers=12).to(device)
    net_ema = FlowMelNetV2(mel_dim=N_MELS, phys_dim=33, n_f0_harm=8, dim=512, n_layers=12).to(device).eval()
    net_ema.load_state_dict(net_raw.state_dict())

    start_ep = 0
    if args.resume_url:
        try:
            res_path = os.path.join(args.data_dir, "resume_flow_v2_gen.pt")
            with urllib.request.urlopen(urllib.request.Request(args.resume_url, headers={"User-Agent": "Seslab-FlowV2"}), timeout=180) as r, open(res_path, "wb") as f:
                shutil.copyfileobj(r, f)
            ck = torch.load(res_path, map_location=device, weights_only=False)
            net_raw.load_state_dict(ck["model"])
            net_ema.load_state_dict(ck["model"])
            start_ep = int(ck.get("epochs_completed", 0))
            real_mean, real_std = ck["real_mean"].astype(np.float32), ck["real_std"].astype(np.float32)
            vtl_mean, vtl_std = ck["vtl_mean"].astype(np.float32), ck["vtl_std"].astype(np.float32)
            c33_mean, c33_std = ck["c33_mean"].astype(np.float32), ck["c33_std"].astype(np.float32)
            ds.real_mean, ds.real_std = real_mean, real_std
            ds.vtl_mean, ds.vtl_std = vtl_mean, vtl_std
            ds.c33_mean, ds.c33_std = c33_mean, c33_std
            print(f"v2 devam yuklendi! Baslangic epoch={start_ep} -> {args.epochs}", flush=True)
        except Exception as e:
            print(f"v2 devam bulunamadi ({e}), sifirdan baslaniyor.", flush=True)

    val_cond_np = np.concatenate([(v_vm - vtl_mean) / vtl_std, (v_c33 - c33_mean) / c33_std], axis=0)
    t_val_cond = torch.from_numpy(val_cond_np).unsqueeze(0).to(device)
    t_val_real_mel = torch.from_numpy(v_rm).unsqueeze(0).to(device)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)

    # Upper-band emphasis weights (1.0 for bins 0..49 -> ramps smoothly to 1.45 at bin 99)
    bw = np.ones(N_MELS, dtype=np.float32)
    bw[50:] = np.linspace(1.0, 1.45, N_MELS - 50, dtype=np.float32)
    band_w = torch.from_numpy(bw).view(1, N_MELS, 1).to(device)

    n_params = sum(p.numel() for p in net_raw.parameters()) / 1e6
    print(f"FlowMelNetV2: {n_params:.2f}M param | start_ep={start_ep} | target={args.epochs}", flush=True)

    # Smooth LR across total target epochs (warm restart on resume)
    cur_lr = args.lr if start_ep == 0 else args.lr * max(0.25, 0.5 * (1.0 + math.cos(math.pi * start_ep / max(1, args.epochs))))
    opt = torch.optim.AdamW(net_raw.parameters(), lr=cur_lr, betas=(0.9, 0.99), weight_decay=1e-4)
    rem_epochs = max(1, args.epochs - start_ep)
    warmup_ep = 25 if start_ep == 0 else 15

    def lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(max(1, warmup_ep))
        prog = float(ep_idx - warmup_ep) / float(max(1, rem_epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))
    net = nn.DataParallel(net_raw) if n_gpus >= 2 else net_raw

    train_hist = []
    val_epochs, val_mel_hist = [], []
    t_train = time.time()
    completed_ep = start_ep

    for ep in range(start_ep + 1, args.epochs + 1):
        net.train()
        ep_loss, steps = 0.0, 0
        for x1, cond in loader:
            x1 = x1.to(device)
            cond = cond.to(device)
            B = x1.shape[0]

            active_mask = (torch.rand(B, 1, 1, device=device) >= args.p_uncond).to(cond.dtype) if args.p_uncond > 0.0 else None
            t = torch.sigmoid(torch.randn(B, device=device) * 0.8)
            t_view = t.view(B, 1, 1)
            x0 = torch.randn_like(x1)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_view) * x0 + t_view * x1
            u_t = x1 - (1.0 - SIGMA_MIN) * x0

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                v_pred = net(x_t, t, cond, active_mask)
                diff = v_pred - u_t
                loss_vel = (band_w * diff.pow(2)).mean() + 0.25 * (band_w * diff.abs()).mean()
                # Delta-Mel temporal smoothness loss (kills frame-to-frame Mel jitter/grit)
                dv_pred = v_pred[..., 1:] - v_pred[..., :-1]
                du_t = u_t[..., 1:] - u_t[..., :-1]
                loss_delta = 0.35 * F.l1_loss(dv_pred, du_t)
                loss = loss_vel + loss_delta

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf tespit edildi! Epoch {ep}, step {steps}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                opt.step()

            update_ema(net_ema, net_raw, decay=0.999)
            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        completed_ep = ep
        train_hist.append(ep_loss / max(1, steps))

        if ep == start_ep + 1 or ep % 100 == 0 or ep == args.epochs:
            net_ema.eval()
            mel_norm_pred = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=1.25, sway_coef=args.sway_coef, seed=42)
            mel_pred = mel_norm_pred * t_real_std + t_real_mean
            val_mel = float(F.l1_loss(mel_pred, t_val_real_mel).item())
            val_epochs.append(ep)
            val_mel_hist.append(val_mel)
            el_m = (time.time() - t_train) / 60.0
            vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Epoch {ep:4d}/{args.epochs} | Loss {train_hist[-1]:.4f} | ValMel100 {val_mel:.4f} | VRAM {vram:.2f} GB | {el_m:.1f} dk", flush=True)

        if (time.time() - t0_all) / 60.0 >= args.max_minutes:
            print(f"Zaman tavani ({args.max_minutes} dk) doldu, temiz kapanis.", flush=True)
            break

    # Final validation across CFG = 1.0, 1.25, 1.35
    net_ema.eval()
    bigvgan_model = bigvgan_model.to(device).eval()

    best_cfg, best_mel_l1, best_mel_pred = 1.25, 999.0, None
    cfg_results = {}
    for cfg in [1.0, 1.25, 1.35]:
        mn = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=cfg, sway_coef=args.sway_coef, seed=42)
        mp = mn * t_real_std + t_real_mean
        ml1 = float(F.l1_loss(mp, t_val_real_mel).item())
        cfg_results[str(cfg)] = round(ml1, 4)
        if ml1 < best_mel_l1:
            best_mel_l1 = ml1
            best_cfg = cfg
            best_mel_pred = mp

    with torch.inference_mode():
        wav_gen = bigvgan_model(best_mel_pred).squeeze().float().cpu().numpy()

    L = min(len(val_real_wav), len(wav_gen))
    val_real_wav, wav_gen = val_real_wav[:L], wav_gen[:L]

    with torch.inference_mode():
        mel_gen_wav = get_mel_spec(torch.from_numpy(wav_gen).unsqueeze(0), h_bv)
        mel_real_wav = get_mel_spec(torch.from_numpy(val_real_wav).unsqueeze(0), h_bv)
        Tm = min(mel_gen_wav.shape[-1], mel_real_wav.shape[-1])
        post_voc_mel_l1 = float(F.l1_loss(mel_gen_wav[..., :Tm], mel_real_wav[..., :Tm]).item())
        val_mrstft = mr_stft_loss(
            torch.from_numpy(wav_gen).unsqueeze(0).to(device),
            torch.from_numpy(val_real_wav).unsqueeze(0).to(device),
        )

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), val_real_wav)
    write_wav_24k(os.path.join(args.out_dir, "val_flow_v2_bigvgan.wav"), wav_gen)

    ckpt_path = os.path.join(args.out_dir, "flow_v2_gen.pt")
    torch.save({
        "model": net_ema.state_dict(),
        "real_mean": real_mean,
        "real_std": real_std,
        "vtl_mean": vtl_mean,
        "vtl_std": vtl_std,
        "c33_mean": c33_mean,
        "c33_std": c33_std,
        "epochs_completed": completed_ep,
        "best_cfg": best_cfg,
        "ode_steps": args.ode_steps,
    }, ckpt_path)

    diag = full_acoustic_report(val_real_wav, wav_gen)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(range(start_ep + 1, start_ep + 1 + len(train_hist)), train_hist, color="#2563eb", lw=1.8, label="Train v2 Loss (Vel + Delta)")
    axes[0].set_title("Flow Matching v2 Egitim Kaybi")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_epochs, val_mel_hist, marker="o", color="#16a34a", lw=2, label=f"Val Mel100 (son: {best_mel_l1:.4f})")
    axes[1].axhline(0.5309, color="#f59e0b", ls="--", label="Flow v1 3000ep (0.5309)")
    axes[1].set_title("Gormedigi Klipte Mel L1 (v2 vs v1)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_flow_v2_grafik.png"), dpi=180)
    plt.close()

    elapsed_total = round((time.time() - t0_all) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")

    summary = {
        "version": "Flow Matching v2 (Harmonik F0 + 12-Blok 49ch + Delta-Mel) + BigVGAN v2",
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": peak_vram,
        "params_m": round(n_params, 2),
        "epochs_completed": completed_ep,
        "val_clip": os.path.basename(val_file),
        "val_vtl_mel_l1": round(val_vtl_mel_l1, 4),
        "val_flow_mel_l1": round(best_mel_l1, 4),
        "val_post_bigvgan_mel_l1": round(post_voc_mel_l1, 4),
        "val_mrstft": round(val_mrstft, 4),
        "best_cfg": best_cfg,
        "cfg_mel_l1": cfg_results,
        "diag": diag,
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": elapsed_total,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_flow_v2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    prog = {
        "epochs_total": completed_ep,
        "target_epochs": args.epochs,
        "val_flow_mel_l1": round(best_mel_l1, 4),
        "val_post_bigvgan_mel_l1": round(post_voc_mel_l1, 4),
        "val_mrstft": round(val_mrstft, 4),
        "f0_med_err_hz": diag["f0_med_err_hz"],
        "f0_corr": diag["f0_corr"],
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "flow_v2_progress.json"), "w", encoding="utf-8") as f:
        json.dump(prog, f, ensure_ascii=False, indent=2)
    print("DONE FLOW V2:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
