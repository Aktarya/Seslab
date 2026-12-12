#!/usr/bin/env python3
"""
Seslab Adim 2d: Hizli Teshis + Guvenli Bolge (Trust-Region) + DAgger Vekil VTL v2 Egitimi
Tek bir Colab L4 kosusunda:
  Faz 1 (Eski Vekil ile Teshis & Guvenli Bolge):
    E1_only_clean_f0        : Optimizasyon YOK, sadece puruzsuz temiz F0 -> Gercek VTL
    E2_oldsurr_trustregion  : Eski Vekil + 6 ikincil glottis SERBEST + Guvenli Bolge (|dm|<=0.8 std, sigma=1.0)
  Faz 2 (DAgger — 12 CPU cekirdeginde gercek VTL 2.4.2 ile genisletilmis fizik verisi uretimi):
    - Gercek F0 enjeksiyonlu + fiziksel perturbasyonlu + eski vekilin OOD yollarindan 120 gercek VTL ornegi
  Faz 3 (Vekil VTL v2 Warm-Start Egitimi):
    - 5 saatlik veri + DAgger ornekleriyle vtl_surrogate_v2_dagger.pt egitimi
  Faz 4 (Yeni DAgger Vekil v2 ile Final Test):
    E3_dagger_trustregion   : Yeni DAgger Vekil v2 + Guvenli Bolge (|dm|<=0.8 std, sigma=1.0)
    E4_dagger_medium_smooth : Yeni DAgger Vekil v2 + Orta Bolge (|dm|<=1.4 std, sigma=1.2)
"""

import argparse
import copy
import datetime
import json
import math
import multiprocessing as mp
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
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, HOP_LENGTH, N_MELS, download_dataset, write_wav_24k
from train_vtl_surrogate_opt import (
    VTL_HEADER,
    VTLSurrogateNet,
    compute_mel100,
    load_wav_24k,
    evaluate_wav,
    update_ema,
)
from test_vtl_opt_smooth import (
    make_gaussian_kernel,
    apply_lowpass_1d,
    param_jitter_score,
)


def rms_limit_normalize(w: np.ndarray, target_rms: float = 0.095) -> np.ndarray:
    """Tek bir pik yuzunden tum klibin -10 dB cokmesini onleyen RMS + yumusak tanh limiter."""
    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-8)
    g = target_rms / rms
    w_s = w * g
    # 0.85 ustunu yumusakca sinirla
    return (0.95 * np.tanh(w_s / 0.95)).astype(np.float32)


def synth_vtl_geometric_rms(motor30_T30, dur_sec, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_dir, tag, normalize_rms=True):
    """Gercek VTL 2.4.2 sentezi (2.5 ms CubicSpline) + istege bagli RMS normalizasyonu."""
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
    if normalize_rms:
        w = rms_limit_normalize(w)
    else:
        w = w / (np.max(np.abs(w)) + 1e-6) * 0.95
    return w


def inject_smooth_clean_f0(motor30_T30: np.ndarray, real_wav: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """
    pYIN capaklarini ve ani oktav sicramalarini temizleyen puruzsuz F0 enjeksiyonu:
    - Medyan filtre (5 kare ~ 53 ms) tek karelik oktav hatalarini siler.
    - Gaussian yumusatma (sigma=2.0 ~ 21 ms) 8-25 Hz F0 titremesini engeller.
    """
    m = motor30_T30.copy().astype(np.float32)
    T = len(m)
    f0_r, voiced_r, _ = librosa.pyin(real_wav, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    k = min(T, len(f0_r))
    f0_r, voiced_r = f0_r[:k], voiced_r[:k]
    valid = voiced_r & np.isfinite(f0_r)
    if valid.sum() > 5:
        idx = np.arange(k)
        f0_interp = np.interp(idx, idx[valid], f0_r[valid]).astype(np.float32)
        f0_med = median_filter(f0_interp, size=5)
        f0_sm = gaussian_filter1d(f0_med, sigma=2.0)
        m[:k, 19] = np.clip(f0_sm, g_lo[0], g_hi[0])
    return m


def optimize_trust_region(
    surrogate,
    m_init_30T: np.ndarray,
    target_real_mel_100T: np.ndarray,
    m_mean, m_std, mel_mean, mel_std,
    lo_30, hi_30,
    device,
    steps: int = 250,
    lr: float = 0.025,
    lowpass_sigma: float = 1.0,
    max_delta_std: float = 0.8,
    anchor_w: float = 0.20,
    vel_w: float = 0.15,
    acc_w: float = 0.30,
    lock_channels=(19,),
):
    """
    Guvenli Bolge (Trust-Region) + Hafif Alcak Geciren Filtre Optimizasyonu:
    - 6 ikincil glottis kanali SERBEST (sadece F0 kilitli).
    - Her kanal en fazla +/- max_delta_std kadar kayabilir (dilin damaga yapismasini engeller).
    """
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)
    t_lo = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    t_init_phys = torch.from_numpy(m_init_30T).unsqueeze(0).to(device)
    t_init_norm = (t_init_phys - t_m_mean) / t_m_std
    t_target_mel = torch.from_numpy(target_real_mel_100T).unsqueeze(0).to(device)

    ker = make_gaussian_kernel(lowpass_sigma, device) if lowpass_sigma > 0 else None
    mask = torch.ones((1, 30, 1), dtype=torch.float32, device=device)
    for ch in lock_channels:
        mask[:, ch, :] = 0.0

    delta = torch.zeros_like(t_init_norm, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(1, steps + 1):
        d_raw = apply_lowpass_1d(delta, ker) if ker is not None else delta
        # Yumusak guvenli bolge siniri: tanh ile [-max_delta_std, +max_delta_std]
        d_eff = max_delta_std * torch.tanh(d_raw / max_delta_std) * mask
        m_phys = torch.clamp((t_init_norm + d_eff) * t_m_std + t_m_mean, t_lo, t_hi)
        m_norm = (m_phys - t_m_mean) / t_m_std

        pred_mel = surrogate(m_norm) * t_mel_std + t_mel_mean
        loss_mel = F.l1_loss(pred_mel, t_target_mel)
        loss_dmel = 0.30 * F.l1_loss(pred_mel[..., 1:] - pred_mel[..., :-1], t_target_mel[..., 1:] - t_target_mel[..., :-1])

        vel = m_norm[..., 1:] - m_norm[..., :-1]
        acc = vel[..., 1:] - vel[..., :-1]
        loss = loss_mel + loss_dmel + vel_w * vel.pow(2).mean() + acc_w * acc.pow(2).mean() + anchor_w * d_eff.pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        d_raw = apply_lowpass_1d(delta, ker) if ker is not None else delta
        d_eff = max_delta_std * torch.tanh(d_raw / max_delta_std) * mask
        m_final_phys = torch.clamp((t_init_norm + d_eff) * t_m_std + t_m_mean, t_lo, t_hi).squeeze(0).cpu().numpy()
    return m_final_phys.T  # [T, 30]


def envelope_warble_metrics(w: np.ndarray) -> dict:
    hop = SR // 200
    n_f = len(w) // hop
    env = np.sqrt(np.mean(w[:n_f * hop].reshape(n_f, hop) ** 2, axis=1) + 1e-10)
    env_n = (env - env.mean()) / (env.std() + 1e-8)
    freqs = np.fft.rfftfreq(len(env_n), d=1.0 / 200.0)
    mag = np.abs(np.fft.rfft(env_n)) ** 2
    tot = mag[1:].sum() + 1e-10
    warble = float(mag[(freqs >= 8) & (freqs < 25)].sum() / tot * 100.0)
    jumps = int(np.sum(np.abs(np.diff(env)) > 3.0 * np.std(np.diff(env))))
    seg45 = w[int(4.0 * SR):int(5.2 * SR)]
    pk45 = float(np.max(np.abs(seg45))) if len(seg45) > 0 else 0.0
    return {"warble_8_25hz_pct": round(warble, 1), "sudden_jumps": jumps, "peak_4_5s": round(pk45, 3)}


# ---- Paralel Gercek VTL 2.4.2 DAgger Veri Ureticisi ----
_W_CFG = {}

def _init_dagger_worker(speaker_path, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_dir):
    import vocaltractlab_cython as vtl
    shutil.copyfile(speaker_path, vtl.DEFAULT_SPEAKER_PATH)
    _W_CFG["sr_vtl"] = sr_vtl
    _W_CFG["t_lo"] = t_lo
    _W_CFG["t_hi"] = t_hi
    _W_CFG["g_lo"] = g_lo
    _W_CFG["g_hi"] = g_hi
    _W_CFG["work_dir"] = work_dir
    _W_CFG["mel_basis"] = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

def _dagger_worker_task(args_tuple):
    idx, m_T30 = args_tuple
    try:
        dur_s = len(m_T30) * HOP_LENGTH / float(SR)
        w = synth_vtl_geometric_rms(
            m_T30, dur_s, _W_CFG["sr_vtl"],
            _W_CFG["t_lo"], _W_CFG["t_hi"], _W_CFG["g_lo"], _W_CFG["g_hi"],
            _W_CFG["work_dir"], f"dag_{idx}", normalize_rms=False,
        )
        # Temizlik
        for ext in (f"motor_dag_{idx}.txt", f"vtl_dag_{idx}.wav"):
            p = os.path.join(_W_CFG["work_dir"], ext)
            if os.path.exists(p):
                os.remove(p)
        vm = compute_mel100(w, _W_CFG["mel_basis"])
        n_fr = min(len(m_T30), vm.shape[1])
        return (m_T30[:n_fr].T.astype(np.float16), vm[:, :n_fr].astype(np.float16))
    except Exception:
        return None


class MixedSurrogateDataset(Dataset):
    def __init__(self, base_items, dagger_items, m_mean, m_std, mel_mean, mel_std, seg_frames=128):
        self.base_items = base_items
        self.dagger_items = dagger_items
        self.m_mean = m_mean
        self.m_std = m_std
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.seg_frames = seg_frames
        # Her epoch'ta %75 mevcut 5h veri, %25 yeni DAgger gercek VTL verisi (yuksek agirlik!)
        self.n_base = len(base_items) * 3
        self.n_dag = max(len(dagger_items) * 6, 400) if dagger_items else 0

    def __len__(self):
        return self.n_base + self.n_dag

    def __getitem__(self, idx):
        if idx < self.n_base:
            m, vm = self.base_items[idx % len(self.base_items)]
        else:
            m, vm = self.dagger_items[(idx - self.n_base) % len(self.dagger_items)]
        T = m.shape[1]
        if T <= self.seg_frames:
            pad = self.seg_frames - T
            m_s = np.pad(m.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            vm_s = np.pad(vm.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
        else:
            st = random.randint(0, T - self.seg_frames)
            m_s = m[:, st:st + self.seg_frames].astype(np.float32)
            vm_s = vm[:, st:st + self.seg_frames].astype(np.float32)
        return torch.from_numpy((m_s - self.m_mean) / self.m_std), torch.from_numpy((vm_s - self.mel_mean) / self.mel_std)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="/content/Seslab/results/antalia_opt.speaker")
    parser.add_argument("--old-ckpt", default="/content/vtl_surrogate_gen.pt")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_dagger")
    parser.add_argument("--n-dagger", type=int, default=120)
    parser.add_argument("--retrain-epochs", type=int, default=220)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0_all = time.time()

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

    # Eski vekil modeli yukle
    old_ckpt = torch.load(args.old_ckpt, map_location=device, weights_only=False)
    m_mean, m_std = old_ckpt["m_mean"], old_ckpt["m_std"]
    mel_mean, mel_std = old_ckpt["mel_mean"], old_ckpt["mel_std"]

    net_old = VTLSurrogateNet(in_dim=30, out_dim=N_MELS, dim=384, n_layers=8).to(device)
    net_old.load_state_dict(old_ckpt["model"])
    net_old.eval()

    # 5 saatlik veriyi yukle
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
    val_file = [p for p in npz_files if "1064" in os.path.basename(p)][0]

    base_items = []
    raw_train_clips = []
    val_real_wav = val_motor30 = val_real_mel = val_vtl_mel = None

    for fp in npz_files:
        d = np.load(fp)
        r_f32 = d["real_int16"].astype(np.float32) / 32768.0
        v_f32 = d["vtl_int16"].astype(np.float32) / 32768.0
        m30 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
        vm = compute_mel100(v_f32, mel_basis)
        n_fr = min(len(m30), vm.shape[1])
        if fp != val_file and n_fr < 48:
            continue
        if fp == val_file:
            val_real_wav = r_f32[:n_fr * HOP_LENGTH]
            val_motor30 = m30[:n_fr]
            val_vtl_mel = vm[:, :n_fr]
            val_real_mel = compute_mel100(val_real_wav, mel_basis)[:, :n_fr]
        else:
            base_items.append((m30[:n_fr].T.astype(np.float16), vm[:, :n_fr].astype(np.float16)))
            if n_fr >= 320:
                raw_train_clips.append((m30[:n_fr], r_f32[:n_fr * HOP_LENGTH]))

    dur_s = len(val_real_wav) / float(SR)
    print(f"5h veri hazir: {len(base_items)} klip ({time.time()-t0_all:.1f} sn)", flush=True)

    # ===== FAZ 1: ESKI VEKIL ILE HIZLI TESHIS & GUVENLI BOLGE =====
    work_vtl = os.path.join(args.data_dir, "vtl_eval")
    os.makedirs(work_vtl, exist_ok=True)

    m_f0_sm = inject_smooth_clean_f0(val_motor30, val_real_wav, g_lo, g_hi)
    m_E1 = m_f0_sm.copy()
    m_E2 = optimize_trust_region(
        net_old, m_f0_sm.T, val_real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=250, lr=0.025, lowpass_sigma=1.0, max_delta_std=0.8, anchor_w=0.20, vel_w=0.15, acc_w=0.30,
        lock_channels=(19,),
    )

    # ===== FAZ 2: DAGGER GERCEK VTL 2.4.2 GENISLETILMIS FIZIK VERISI =====
    t_dag = time.time()
    random.seed(42)
    np.random.seed(42)
    chosen = random.sample(raw_train_clips, min(args.n_dagger, len(raw_train_clips)))
    dag_tasks = []
    seg_len = 280  # ~3.0 saniyelik parcalar

    for idx, (m_full, r_full) in enumerate(chosen):
        st = random.randint(0, max(0, len(m_full) - seg_len))
        m_seg = m_full[st:st + seg_len].copy()
        r_seg = r_full[st * HOP_LENGTH:(st + seg_len) * HOP_LENGTH]
        mode = idx % 3
        if mode == 0:
            # Tip 1: Gercek temiz F0 + hafif yumusak perturbasyon
            m_p = inject_smooth_clean_f0(m_seg, r_seg, g_lo, g_hi)
            noise = gaussian_filter1d(np.random.randn(*m_p.shape).astype(np.float32), sigma=3.0, axis=0)
            noise[:, 19] = 0.0  # F0 gercek kalsin
            m_p = np.clip(m_p + noise * (m_std.reshape(1, 30) * 0.55), lo_30, hi_30)
        elif mode == 1:
            # Tip 2: Genis fiziksel perturbasyon (daralma/OOD bolgeleri gercek VTL ile gormek icin)
            noise = gaussian_filter1d(np.random.randn(*m_seg.shape).astype(np.float32), sigma=2.0, axis=0)
            m_p = np.clip(m_seg + noise * (m_std.reshape(1, 30) * 0.95), lo_30, hi_30)
        else:
            # Tip 3: Klasik DAgger — eski vekil modelin urettigi optimize yollarin gercek VTL cevabi!
            m_f0_s = inject_smooth_clean_f0(m_seg, r_seg, g_lo, g_hi)
            rmel_s = compute_mel100(r_seg, mel_basis)[:, :len(m_seg)]
            m_p = optimize_trust_region(
                net_old, m_f0_s.T, rmel_s, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
                steps=80, lr=0.03, lowpass_sigma=1.0, max_delta_std=1.2, anchor_w=0.08, lock_channels=(19,),
            )
        dag_tasks.append((idx, m_p.astype(np.float32)))

    dag_work = os.path.join(args.data_dir, "vtl_dagger_tmp")
    os.makedirs(dag_work, exist_ok=True)
    n_workers = min(10, os.cpu_count() or 4)
    print(f"DAgger: {len(dag_tasks)} gercek VTL 2.4.2 klibi {n_workers} cekirdekte sentezleniyor...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_dagger_worker,
        initargs=(opt_spk, sr_vtl, t_lo, t_hi, g_lo, g_hi, dag_work),
    ) as pool:
        dag_out = pool.map(_dagger_worker_task, dag_tasks)
    dagger_items = [x for x in dag_out if x is not None]
    print(f"DAgger tamamlandi: {len(dagger_items)}/{len(dag_tasks)} klip ({time.time()-t_dag:.1f} sn)", flush=True)

    # ===== FAZ 3: VEKIL VTL v2 (DAGGER) WARM-START EGITIMI =====
    t_tr = time.time()
    ds = MixedSurrogateDataset(base_items, dagger_items, m_mean, m_std, mel_mean, mel_std, seg_frames=128)
    loader = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)

    net_v2 = VTLSurrogateNet(in_dim=30, out_dim=N_MELS, dim=384, n_layers=8).to(device)
    net_v2.load_state_dict(old_ckpt["model"])
    net_v2_ema = copy.deepcopy(net_v2).eval()

    opt = torch.optim.AdamW(net_v2.parameters(), lr=2.5e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.retrain_epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    t_val_m = torch.from_numpy((val_motor30.T - m_mean) / m_std).unsqueeze(0).to(device)
    t_val_vm = torch.from_numpy(val_vtl_mel).unsqueeze(0).to(device)
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)

    best_l1 = 999.0
    best_state = None
    for ep in range(1, args.retrain_epochs + 1):
        net_v2.train()
        ep_l, n_b = 0.0, 0
        for mb, vmb in loader:
            mb, vmb = mb.to(device), vmb.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                pred = net_v2(mb)
                loss = F.l1_loss(pred, vmb) + 0.35 * F.l1_loss(pred[..., 1:] - pred[..., :-1], vmb[..., 1:] - vmb[..., :-1])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net_v2.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            update_ema(net_v2_ema, net_v2, decay=0.995)
            ep_l += float(loss.item())
            n_b += 1
        sched.step()
        if ep == 1 or ep % 25 == 0 or ep == args.retrain_epochs:
            net_v2_ema.eval()
            with torch.inference_mode():
                vp = net_v2_ema(t_val_m) * t_mel_std + t_mel_mean
                vl1 = float(F.l1_loss(vp, t_val_vm).item())
            if vl1 < best_l1:
                best_l1 = vl1
                best_state = {k: v.detach().cpu() for k, v in net_v2_ema.state_dict().items()}
            print(f"DAgger Vekil Ep {ep:3d}/{args.retrain_epochs} | TrLoss {ep_l/max(1,n_b):.4f} | Val VTL-Mel L1 {vl1:.4f} | {(time.time()-t_tr)/60.0:.1f} dk", flush=True)

    net_v2_ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net_v2_ema.eval()

    torch.save({
        "model": best_state,
        "m_mean": m_mean, "m_std": m_std,
        "mel_mean": mel_mean, "mel_std": mel_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_vtl_mel_l1": round(best_l1, 4),
        "n_dagger_clips": len(dagger_items),
    }, os.path.join(args.out_dir, "vtl_surrogate_v2_dagger.pt"))

    # ===== FAZ 4: YENI DAGGER VEKIL v2 ILE OPTIMIZASYON & GERCEK VTL SENTEZI =====
    m_E3 = optimize_trust_region(
        net_v2_ema, m_f0_sm.T, val_real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=250, lr=0.025, lowpass_sigma=1.0, max_delta_std=0.8, anchor_w=0.20, vel_w=0.15, acc_w=0.30,
        lock_channels=(19,),
    )
    m_E4 = optimize_trust_region(
        net_v2_ema, m_f0_sm.T, val_real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=350, lr=0.025, lowpass_sigma=1.2, max_delta_std=1.4, anchor_w=0.08, vel_w=0.15, acc_w=0.30,
        lock_channels=(19,),
    )

    variants = [
        ("E1_only_clean_f0", m_E1),
        ("E2_oldsurr_trustregion", m_E2),
        ("E3_dagger_trustregion", m_E3),
        ("E4_dagger_medium_smooth", m_E4),
    ]

    results = {}
    for key, m_arr in variants:
        w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        rep = evaluate_wav(val_real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        rep.update(envelope_warble_metrics(w))
        results[key] = rep
        print(
            f"  [{key:24s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Warble8-25={rep['warble_8_25hz_pct']}% | "
            f"Jumps={rep['sudden_jumps']} | Jitter={rep['param_jitter']}",
            flush=True,
        )

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = ["E1: Sadece F0", "E2: Eski+Guvenli", "E3: DAgger+Guvenli", "E4: DAgger+Orta"]
    mel_v = [results[k]["mel100_l1"] for k, _ in variants]
    stft_v = [results[k]["mrstft"] for k, _ in variants]
    warb_v = [results[k]["warble_8_25hz_pct"] for k, _ in variants]
    jit_v = [results[k]["param_jitter"] for k, _ in variants]

    x = np.arange(len(names))
    w_b = 0.35
    axes[0].bar(x - w_b / 2, mel_v, width=w_b, color="#2563eb", label="Mel100 L1")
    axes[0].bar(x + w_b / 2, stft_v, width=w_b, color="#16a34a", label="MR-STFT")
    axes[0].axhline(1.5117, color="#2563eb", ls="--", alpha=0.5, label="A_raw Mel (1.51)")
    axes[0].axhline(1.1444, color="#dc2626", ls=":", alpha=0.6, label="D1 Mel (1.14)")
    for i, (mv, sv) in enumerate(zip(mel_v, stft_v)):
        axes[0].text(i - w_b / 2, mv + 0.03, f"{mv:.2f}", ha="center", fontsize=8)
        axes[0].text(i + w_b / 2, sv + 0.03, f"{sv:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12)
    axes[0].set_title("Gercek VTL 2.4.2 Spektral Hata (Dusuk Iyi)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w_b / 2, warb_v, width=w_b, color="#ea580c", label="Baloncuk/Titreme 8-25Hz (%)")
    axes[1].axhline(13.4, color="#dc2626", ls=":", alpha=0.7, label="D1 Titreme (13.4%)")
    axes[1].axhline(9.4, color="#16a34a", ls="--", alpha=0.7, label="Orijinal Insan (9.4%)")
    for i, wv in enumerate(warb_v):
        axes[1].text(i - w_b / 2, wv + 0.3, f"{wv:.1f}%", ha="center", fontsize=8)
    ax2 = axes[1].twinx()
    ax2.plot(x, jit_v, color="#7c3aed", marker="o", lw=2, label="Param Jitter")
    ax2.set_ylabel("Param Jitter", color="#7c3aed")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12)
    axes[1].set_ylabel("8-25 Hz Titreme Orani (%)", color="#ea580c")
    axes[1].set_title("Baloncuk/Titreme ve Parametre Yumusakligi")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "vtl_dagger_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Step 2d: Trust-Region + DAgger VTL Surrogate v2",
        "dagger_clips_generated": len(dagger_items),
        "best_dagger_val_vtl_mel_l1": round(best_l1, 4),
        "results": results,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "vtl_dagger_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
