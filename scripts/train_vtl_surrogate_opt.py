#!/usr/bin/env python3
"""
Seslab Adim 2b: Turevlenebilir VTL Taklitcisi (Surrogate, Geometric Glottis) + Motor30 Gradyan Optimizasyonu
- 5 saatlik (dataset-5h) (motor30 -> VTL Mel100) ciftleriyle antalia_opt.speaker VTL 2.4.2 ikizini egitir.
- Gorulmemis clip_c4_1064.npz uzerinde 5-li kontrollu kiyaslama (ablation) yapar ve TAMAMINI gercek VTL 2.4.2 ile sentezler:
    A  : Ham TensorTract2 motor30 -> Gercek VTL
    B  : Sadece matematiksel F0 + Voicing Kapisi -> Gercek VTL
    C1 : Sadece Duz Gradyan Optimizasyonu (F0+Voicing OLMADAN) -> Gercek VTL
    C2 : Duz Gradyan Optimizasyonu + Ardindan F0 + Voicing Kapisi -> Gercek VTL
    C3 : F0 + Voicing Kapisi ile baslayip ustune Gradyan Optimizasyonu -> Gercek VTL
"""

import argparse
import copy
import datetime
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import wave

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import (
    SR,
    HOP_LENGTH,
    N_MELS,
    download_dataset,
    write_wav_24k,
    mr_stft_loss,
)

VTL_HEADER = (
    "# Motor series generated for VocalTractLab\n"
    "# Glottis + Vocal tract control parameters\n"
    "# Step size: 110 samples (~2.5 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis params\n"
    "# Line 2: 19 tract params\n"
    "#\n"
)


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 3)
        self.pw2 = nn.Linear(dim * 3, dim)
        self.gamma = nn.Parameter(torch.ones(dim) * 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        h = (h * self.gamma).transpose(1, 2)
        return x + h


class VTLSurrogateNet(nn.Module):
    """Differentiable VTL 2.4.2 (antalia_opt.speaker, Geometric glottis) forward model: motor30 -> Mel100."""

    def __init__(self, in_dim: int = 30, out_dim: int = 100, dim: int = 384, n_layers: int = 8):
        super().__init__()
        # Input: motor30 + velocity (dm/dt) + acceleration (d2m/dt2) = 90ch (computed differentiably!)
        self.in_proj = nn.Conv1d(in_dim * 3, dim, 5, padding=2)
        dilations = [1, 2, 4, 8, 1, 2, 4, 8][:n_layers]
        self.blocks = nn.ModuleList([ConvNeXtBlock1D(dim, kernel_size=7, dilation=d) for d in dilations])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, out_dim)

    def forward(self, m_norm: torch.Tensor) -> torch.Tensor:
        # m_norm: [B, 30, T]
        dm = F.pad(m_norm[..., 1:] - m_norm[..., :-1], (1, 0), mode="replicate")
        d2m = F.pad(dm[..., 1:] - dm[..., :-1], (1, 0), mode="replicate")
        x = torch.cat([m_norm, dm, d2m], dim=1)
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h.transpose(1, 2))
        return self.out_proj(h).transpose(1, 2)


class SurrogateDataset(Dataset):
    def __init__(self, items, m_mean, m_std, mel_mean, mel_std, seg_frames=128):
        self.items = items  # list of (motor30_f16 [30, T], vtl_mel_f16 [100, T])
        self.m_mean = m_mean
        self.m_std = m_std
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        m, vm = self.items[idx % len(self.items)]
        T = m.shape[1]
        if T <= self.seg_frames:
            pad = self.seg_frames - T
            m_s = np.pad(m.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            vm_s = np.pad(vm.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
        else:
            st = random.randint(0, T - self.seg_frames)
            m_s = m[:, st:st + self.seg_frames].astype(np.float32)
            vm_s = vm[:, st:st + self.seg_frames].astype(np.float32)
        m_n = (m_s - self.m_mean) / self.m_std
        vm_n = (vm_s - self.mel_mean) / self.mel_std
        return torch.from_numpy(m_n), torch.from_numpy(vm_n)


def compute_mel100(wav_f32: np.ndarray, mel_basis: np.ndarray) -> np.ndarray:
    S = np.abs(librosa.stft(wav_f32, n_fft=1024, hop_length=HOP_LENGTH, win_length=1024, center=True))
    M = np.matmul(mel_basis, S)
    return np.log(np.clip(M, 1e-5, None)).astype(np.float32)


def load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_w = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_w == 44100:
        arr = resample_poly(arr, 80, 147).astype(np.float32)
    elif sr_w == 48000:
        arr = resample_poly(arr, 1, 2).astype(np.float32)
    return arr


def synth_vtl_geometric(motor30_T30: np.ndarray, dur_sec: float, sr_vtl: float, t_lo, t_hi, g_lo, g_hi, work_dir: str, tag: str) -> np.ndarray:
    """motor30 [T, 30] (0..18 tract, 19..29 geometric glottis) -> 2.5 ms CubicSpline upsample -> Gercek VTL 2.4.2."""
    n_in = len(motor30_T30)
    n_vtl = max(10, int(round(dur_sec * sr_vtl)))
    x_old = np.linspace(0.0, 1.0, n_in)
    x_new = np.linspace(0.0, 1.0, n_vtl)

    t_mat = np.zeros((n_vtl, 19), dtype=np.float32)
    for i in range(19):
        cs = CubicSpline(x_old, motor30_T30[:, i].astype(np.float64), bc_type="clamped")
        t_mat[:, i] = np.clip(cs(x_new), t_lo[i], t_hi[i]).astype(np.float32)

    g_mat = np.zeros((n_vtl, 11), dtype=np.float32)
    for j in range(11):
        cs = CubicSpline(x_old, motor30_T30[:, 19 + j].astype(np.float64), bc_type="clamped")
        g_mat[:, j] = np.clip(cs(x_new), g_lo[j], g_hi[j]).astype(np.float32)

    mot_path = os.path.abspath(os.path.join(work_dir, f"motor_{tag}.txt"))
    wav_raw = os.path.abspath(os.path.join(work_dir, f"vtl_{tag}.wav"))
    with open(mot_path, "w", encoding="utf-8") as mf:
        mf.write(VTL_HEADER)
        mf.write("Geometric glottis\n")
        mf.write(f"{n_vtl}\n")
        for i in range(n_vtl):
            mf.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
            mf.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

    cmd = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(mot_path)}, {json.dumps(wav_raw)})"
    subprocess.run([sys.executable, "-c", cmd], check=True, timeout=120)
    w = load_wav_24k(wav_raw)
    w = w / (np.max(np.abs(w)) + 1e-6) * 0.95
    return w


def apply_f0_voicing_gate(motor30_T30: np.ndarray, real_wav: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """
    Matematiksel F0 + Voicing Kapisi (Geometric glottis):
    - Sesli karelerde gercek pYIN F0 egrisini motor30[:, 19] (F0) kanalina yazar.
    - Gercekte sessiz olan karelerde titreşim genligi (RA=ch25) ve akciger basincini (PR=ch20)
      yumusak 20ms gecisle azaltarak arka plan viziltisini keser.
    """
    m = motor30_T30.copy().astype(np.float32)
    T = len(m)
    f0_r, voiced_r, vprob_r = librosa.pyin(real_wav, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    k = min(T, len(f0_r))
    f0_r = f0_r[:k]
    voiced_r = voiced_r[:k]
    vprob_r = np.nan_to_num(vprob_r[:k], nan=0.0).astype(np.float32)

    # 1) Temiz F0 enjeksiyonu (sesli karelerde; sessizlerde en yakin sesli degerle yumusak kopru)
    valid = voiced_r & np.isfinite(f0_r)
    if valid.sum() > 5:
        idx = np.arange(k)
        f0_interp = np.interp(idx, idx[valid], f0_r[valid]).astype(np.float32)
        m[:k, 19] = np.clip(f0_interp, g_lo[0], g_hi[0])

    # 2) Yumusak Voicing Kapisi (~30 ms smoothing)
    gate = uniform_filter1d(vprob_r, size=3)
    gate = np.clip((gate - 0.15) / 0.55, 0.0, 1.0).astype(np.float32)

    # Kisa RMS kontrolu: tamamen sessiz duraklamalarda basinci sifirla, surtunmeli unsuzlere nefes birak
    rms_fr = librosa.feature.rms(y=real_wav, frame_length=1024, hop_length=HOP_LENGTH)[0][:k]
    active_speech = np.clip((rms_fr - 0.006) / 0.015, 0.0, 1.0).astype(np.float32)

    # ch 25 = RA (relative_amplitude), ch 20 = PR (lung_pressure), ch 21/22 = XB/XT
    m[:k, 25] = np.clip(m[:k, 25] * gate, g_lo[6], g_hi[6])
    # Sessiz ama konusma aktifse (s, sh, f) surtunme icin bir miktar basinc kalsin, tam duraklamada sifirlansin
    pr_scale = np.maximum(gate, active_speech * 0.45)
    m[:k, 20] = np.clip(m[:k, 20] * pr_scale, g_lo[1], g_hi[1])
    # Sessiz unsuzlerde ses tellerini hafifce arala (titresmesin, hava gecsin)
    unvoiced_speech = (1.0 - gate) * active_speech
    m[:k, 21] = np.clip(m[:k, 21] + unvoiced_speech * 0.08, g_lo[2], g_hi[2])
    m[:k, 22] = np.clip(m[:k, 22] + unvoiced_speech * 0.08, g_lo[3], g_hi[3])
    return m


def evaluate_wav(real_wav: np.ndarray, gen_wav: np.ndarray, mel_basis: np.ndarray) -> dict:
    L = min(len(real_wav), len(gen_wav))
    r, g = real_wav[:L], gen_wav[:L]
    mr = compute_mel100(r, mel_basis)
    mg = compute_mel100(g, mel_basis)
    tm = min(mr.shape[1], mg.shape[1])
    mel_l1 = float(np.mean(np.abs(mg[:, :tm] - mr[:, :tm])))
    stft_l = float(mr_stft_loss(torch.from_numpy(g).unsqueeze(0), torch.from_numpy(r).unsqueeze(0)))

    f_r, v_r, _ = librosa.pyin(r, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    f_g, v_g, _ = librosa.pyin(g, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    mm = min(len(f_r), len(f_g))
    f_r, v_r, f_g, v_g = f_r[:mm], v_r[:mm], f_g[:mm], v_g[:mm]
    both = v_r & v_g & np.isfinite(f_r) & np.isfinite(f_g)
    f0_corr = float(np.corrcoef(f_r[both], f_g[both])[0, 1]) if both.sum() > 5 else 0.0
    f0_err = float(np.median(np.abs(f_r[both] - f_g[both]))) if both.sum() > 5 else 999.0

    sr_mag = np.abs(librosa.stft(r, n_fft=1024, hop_length=HOP_LENGTH)) + 1e-7
    sg_mag = np.abs(librosa.stft(g, n_fft=1024, hop_length=HOP_LENGTH)) + 1e-7
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    bands = {}
    for lbl, lo, hi in [("0-1k", 0, 1000), ("1-4k", 1000, 4000), ("4-8k", 4000, 8000), ("8-12k", 8000, 12000)]:
        mask = (freqs >= lo) & (freqs < hi)
        bands[lbl] = round(float(20.0 * np.log10(sg_mag[mask].mean()) - 20.0 * np.log10(sr_mag[mask].mean())), 2)

    return {
        "mel100_l1": round(mel_l1, 4),
        "mrstft": round(stft_l, 4),
        "f0_corr": round(f0_corr, 3),
        "f0_med_err_hz": round(f0_err, 2),
        "real_voiced": int(v_r.sum()),
        "gen_voiced": int(v_g.sum()),
        "band_diffs_db": bands,
    }


def optimize_motor30(
    surrogate: nn.Module,
    m_init_30T: np.ndarray,
    target_real_mel_100T: np.ndarray,
    m_mean, m_std, mel_mean, mel_std,
    lo_30, hi_30,
    device,
    steps: int = 500,
    lr: float = 0.03,
    lock_f0_ra: bool = False,
):
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)      # [1, 30, 1]
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)        # [1, 30, 1]
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)  # [1, 100, 1]
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)    # [1, 100, 1]
    t_lo = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    t_init_phys = torch.from_numpy(m_init_30T).unsqueeze(0).to(device)  # [1, 30, T]
    t_init_norm = (t_init_phys - t_m_mean) / t_m_std
    t_target_mel = torch.from_numpy(target_real_mel_100T).unsqueeze(0).to(device)  # [1, 100, T]

    m_param = t_init_norm.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([m_param], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    hist = []
    for st in range(1, steps + 1):
        pred_mel_norm = surrogate(m_param)
        pred_mel = pred_mel_norm * t_mel_std + t_mel_mean

        loss_mel = F.l1_loss(pred_mel, t_target_mel)
        d_pred = pred_mel[..., 1:] - pred_mel[..., :-1]
        d_tgt = t_target_mel[..., 1:] - t_target_mel[..., :-1]
        loss_dmel = 0.30 * F.l1_loss(d_pred, d_tgt)

        # Fiziksel hiz ve ivme yumusaklik cezasi + nazik baslangic capasi
        vel = m_param[..., 1:] - m_param[..., :-1]
        acc = vel[..., 1:] - vel[..., :-1]
        loss_vel = 0.08 * vel.pow(2).mean()
        loss_acc = 0.15 * acc.pow(2).mean()
        loss_anchor = 0.03 * (m_param - t_init_norm).pow(2).mean()

        loss = loss_mel + loss_dmel + loss_vel + loss_acc + loss_anchor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([m_param], 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            m_phys = torch.clamp(m_param * t_m_std + t_m_mean, t_lo, t_hi)
            if lock_f0_ra:
                # F0 (19) ve RA (25) temiz baslangic degerlerinde korunsun
                m_phys[:, 19, :] = t_init_phys[:, 19, :]
                m_phys[:, 25, :] = t_init_phys[:, 25, :]
            m_param.copy_((m_phys - t_m_mean) / t_m_std)

        if st == 1 or st % 100 == 0 or st == steps:
            hist.append((st, float(loss_mel.item())))

    with torch.no_grad():
        m_final_phys = torch.clamp(m_param * t_m_std + t_m_mean, t_lo, t_hi).squeeze(0).cpu().numpy()  # [30, T]
    return m_final_phys.T, hist  # [T, 30]


@torch.no_grad()
def update_ema(ema_m, m, decay=0.995):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("REPO", "Aktarya/Seslab"))
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="Seslab/results/antalia_opt.speaker")
    parser.add_argument("--data-dir", default="work_surr_data")
    parser.add_argument("--out-dir", default="out_surr")
    parser.add_argument("--epochs", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seg-frames", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--opt-steps", type=int, default=500)
    parser.add_argument("--max-minutes", type=float, default=35.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if use_cuda else "CPU"
    t0_all = time.time()
    print(f"Seslab VTL Surrogate (Geometric Glottis) + Motor30 Opt | GPU: {gpu_name}", flush=True)

    # 1) Pro speaker aktif et & fiziksel [min, max] sinirlarini oku
    import vocaltractlab_cython as vtl
    opt_spk = os.path.abspath(args.speaker)
    shutil.copyfile(opt_spk, vtl.DEFAULT_SPEAKER_PATH)
    sr_vtl = float(vtl.get_constants()["sr_internal"])
    t_info = vtl.get_param_info("tract")
    g_info = vtl.get_param_info("glottis")
    t_lo = np.array([float(p["min"]) for p in t_info], dtype=np.float32)
    t_hi = np.array([float(p["max"]) for p in t_info], dtype=np.float32)
    g_lo = np.array([float(p["min"]) for p in g_info], dtype=np.float32)
    g_hi = np.array([float(p["max"]) for p in g_info], dtype=np.float32)
    lo_30 = np.concatenate([t_lo, g_lo])
    hi_30 = np.concatenate([t_hi, g_hi])

    # 2) 5 saatlik veriyi indir ve (motor30, vtl_mel100) ciftlerini hazirla
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

    val_file = [p for p in npz_files if "1064" in os.path.basename(p)]
    val_file = val_file[0] if val_file else npz_files[-1]

    train_items = []
    val_real_wav = None
    val_vtl_wav = None
    val_motor30 = None
    val_real_mel = None
    val_vtl_mel = None

    sum_m, sum_m2, sum_vm, sum_vm2, tot_fr = 0.0, 0.0, 0.0, 0.0, 0
    for fp in npz_files:
        d = np.load(fp)
        r_f32 = d["real_int16"].astype(np.float32) / 32768.0
        v_f32 = d["vtl_int16"].astype(np.float32) / 32768.0
        m30 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)  # [T, 30]
        vm = compute_mel100(v_f32, mel_basis)
        n_fr = min(len(m30), vm.shape[1])
        if fp != val_file and n_fr < 48:
            continue
        m_30T = m30[:n_fr].T.astype(np.float32)  # [30, T]
        vm = vm[:, :n_fr]

        if fp == val_file:
            val_real_wav = r_f32[:n_fr * HOP_LENGTH]
            val_vtl_wav = v_f32[:n_fr * HOP_LENGTH]
            val_motor30 = m30[:n_fr]
            val_vtl_mel = vm
            val_real_mel = compute_mel100(val_real_wav, mel_basis)[:, :n_fr]
        else:
            train_items.append((m_30T.astype(np.float16), vm.astype(np.float16)))
            sum_m = sum_m + m_30T.sum(axis=1, keepdims=True)
            sum_m2 = sum_m2 + (m_30T ** 2).sum(axis=1, keepdims=True)
            sum_vm = sum_vm + vm.sum(axis=1, keepdims=True)
            sum_vm2 = sum_vm2 + (vm ** 2).sum(axis=1, keepdims=True)
            tot_fr += n_fr

    m_mean = (sum_m / tot_fr).astype(np.float32)
    m_std = np.maximum(np.sqrt(np.maximum(sum_m2 / tot_fr - m_mean ** 2, 1e-6)), 1e-3).astype(np.float32)
    mel_mean = (sum_vm / tot_fr).astype(np.float32)
    mel_std = np.maximum(np.sqrt(np.maximum(sum_vm2 / tot_fr - mel_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    print(f"Veri hazir: {len(train_items)} klip, {tot_fr} kare ({(time.time() - t0_all):.1f} sn)", flush=True)

    # 3) Turevlenebilir VTL Taklitcisi (VTLSurrogateNet) Egitimi
    ds = SurrogateDataset(train_items, m_mean, m_std, mel_mean, mel_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    net_raw = VTLSurrogateNet(in_dim=30, out_dim=N_MELS, dim=384, n_layers=8).to(device)
    net_ema = copy.deepcopy(net_raw).eval()
    net = nn.DataParallel(net_raw) if n_gpus >= 2 else net_raw
    n_params = sum(p.numel() for p in net_raw.parameters()) / 1e6
    print(f"VTLSurrogateNet: {n_params:.2f}M param | epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    t_val_m = torch.from_numpy((val_motor30.T - m_mean) / m_std).unsqueeze(0).to(device)
    t_val_vm = torch.from_numpy(val_vtl_mel).unsqueeze(0).to(device)
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)

    surr_val_ep, surr_val_l1 = [], []
    best_surr_l1 = 999.0
    best_surr_state = None
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        ep_l = 0.0
        n_b = 0
        for mb, vmb in loader:
            mb = mb.to(device)
            vmb = vmb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                pred = net(mb)
                loss_l1 = F.l1_loss(pred, vmb)
                loss_dt = 0.35 * F.l1_loss(pred[..., 1:] - pred[..., :-1], vmb[..., 1:] - vmb[..., :-1])
                loss = loss_l1 + loss_dt
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            update_ema(net_ema, net_raw, decay=0.995)
            ep_l += float(loss_l1.item())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            net_ema.eval()
            with torch.inference_mode():
                vp = net_ema(t_val_m) * t_mel_std + t_mel_mean
                vl1 = float(F.l1_loss(vp, t_val_vm).item())
            surr_val_ep.append(ep)
            surr_val_l1.append(vl1)
            if vl1 < best_surr_l1:
                best_surr_l1 = vl1
                best_surr_state = {k: v.detach().cpu() for k, v in net_ema.state_dict().items()}
            print(f"Surrogate Ep {ep:3d}/{args.epochs} | TrNormL1 {ep_l/max(1,n_b):.4f} | Val VTL-Mel L1 {vl1:.4f} | {(time.time()-t_tr)/60.0:.1f} dk", flush=True)

        if (time.time() - t0_all) / 60.0 >= args.max_minutes:
            print("Zaman tavani doldu, optimizasyona geciliyor.", flush=True)
            break

    net_ema.load_state_dict({k: v.to(device) for k, v in best_surr_state.items()})
    net_ema.eval()
    print(f"En iyi VTL Surrogate Val Mel L1 (gercek VTL'ye yakinlik): {best_surr_l1:.4f}", flush=True)

    # Surrogate agirliklarini kaydet
    torch.save({
        "model": best_surr_state,
        "m_mean": m_mean, "m_std": m_std,
        "mel_mean": mel_mean, "mel_std": mel_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_vtl_mel_l1": round(best_surr_l1, 4),
    }, os.path.join(args.out_dir, "vtl_surrogate_gen.pt"))

    # 4) 5-li Kontrollu Deney (Ablation) + Gercek VTL 2.4.2 Sentezi!
    dur_s = len(val_real_wav) / float(SR)
    work_vtl = os.path.join(args.data_dir, "vtl_ablation")
    os.makedirs(work_vtl, exist_ok=True)

    m_A_raw = val_motor30.copy()
    m_B_f0gate = apply_f0_voicing_gate(m_A_raw, val_real_wav, g_lo, g_hi)

    t_opt0 = time.time()
    m_C1_optonly, hist_c1 = optimize_motor30(
        net_ema, m_A_raw.T, val_real_mel,
        m_mean, m_std, mel_mean, mel_std, lo_30, hi_30,
        device, steps=args.opt_steps, lr=0.03, lock_f0_ra=False,
    )
    m_C2_opt_then_f0gate = apply_f0_voicing_gate(m_C1_optonly, val_real_wav, g_lo, g_hi)
    m_C3_f0gate_then_opt, hist_c3 = optimize_motor30(
        net_ema, m_B_f0gate.T, val_real_mel,
        m_mean, m_std, mel_mean, mel_std, lo_30, hi_30,
        device, steps=args.opt_steps, lr=0.03, lock_f0_ra=True,
    )
    print(f"Optimizasyon tamamlandi ({time.time() - t_opt0:.1f} sn): C1 surr {hist_c1[0][1]:.3f}->{hist_c1[-1][1]:.3f} | C3 surr {hist_c3[0][1]:.3f}->{hist_c3[-1][1]:.3f}", flush=True)

    variants = [
        ("A_raw", m_A_raw),
        ("B_f0gate", m_B_f0gate),
        ("C1_optonly", m_C1_optonly),
        ("C2_opt_then_f0gate", m_C2_opt_then_f0gate),
        ("C3_f0gate_then_opt", m_C3_f0gate_then_opt),
    ]

    write_wav_24k(os.path.join(args.out_dir, "vtl_orijinal.wav"), val_real_wav)
    results = {}
    for key, m_arr in variants:
        w = synth_vtl_geometric(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        rep = evaluate_wav(val_real_wav, w, mel_basis)
        results[key] = rep
        print(f"  [{key:18s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Voiced={rep['gen_voiced']}/{rep['real_voiced']}", flush=True)

    # 5) Grafik: Sol = Surrogate dogruluk egrisi | Sag = 5 senaryonun Gercek VTL Mel100 & MR-STFT kiyaslamasi
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(surr_val_ep, surr_val_l1, marker="o", color="#2563eb", lw=2, label=f"En iyi: {best_surr_l1:.4f}")
    axes[0].set_title("Turevlenebilir VTL Ikizi Hatasi (Gercek VTL'ye Yakinlik)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mel100 L1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    names = ["A: Ham", "B: F0+Gate", "C1: Duz Opt", "C2: Opt+Gate", "C3: Gate+Opt"]
    mel_vals = [results[k]["mel100_l1"] for k, _ in variants]
    stft_vals = [results[k]["mrstft"] for k, _ in variants]
    x = np.arange(len(names))
    w_bar = 0.36
    axes[1].bar(x - w_bar / 2, mel_vals, width=w_bar, color="#2563eb", label="Mel100 L1 (dusuk iyi)")
    axes[1].bar(x + w_bar / 2, stft_vals, width=w_bar, color="#16a34a", label="MR-STFT (dusuk iyi)")
    for i, (mv, sv) in enumerate(zip(mel_vals, stft_vals)):
        axes[1].text(i - w_bar / 2, mv + 0.03, f"{mv:.2f}", ha="center", fontsize=8)
        axes[1].text(i + w_bar / 2, sv + 0.03, f"{sv:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15)
    axes[1].set_title("Gercek VTL 2.4.2 Ciktilarinin Aslina Yakinligi")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "vtl_surrogate_opt_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "VTL Surrogate (Geometric Glottis) + 5-Way Motor30 Opt",
        "gpu": gpu_name,
        "surrogate_params_m": round(n_params, 2),
        "best_surrogate_vtl_mel_l1": round(best_surr_l1, 4),
        "val_clip": os.path.basename(val_file),
        "ablation_real_vtl": results,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "vtl_surrogate_opt_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
