#!/usr/bin/env python3
"""
Seslab Adim 2e: Turkce TensorTract v1 (Sinirsel Ters Esleyici: Gercek Mel + Temiz F0 + RMS -> motor30)
Dondurulmus DAgger Vekil VTL v2 (vtl_surrogate_v2_dagger.pt) uzerinden 5 saatlik (antalia) konusmacisi icin
uc-uca (end-to-end) egitilir:
  - fmax=260 Hz ile oktav ziplamasi (4.6-4.9 sn tizlenmesi) sifirlanir.
  - Sessiz karelerde (RMS < 0.010) akciger basincini (PR) sifira cekerek kelimeler arasi gercek sessizlik saglar.
  - Tek bir ag 601 klipte genelleme yaptigi + cikista hafif Gaussian yumusatma oldugu icin baloncuklanma uretmez.
  - Gorulmemis clip_c4_1064.npz uzerinde gercek VTL 2.4.2 ile T1, T2, T3 sentezlenip olculur.
"""

import argparse
import copy
import datetime
import faulthandler
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import stft as scipy_stft
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, HOP_LENGTH, N_MELS, download_dataset, write_wav_24k, mr_stft_loss
from train_vtl_surrogate_opt import (
    ConvNeXtBlock1D,
    VTLSurrogateNet,
    compute_mel100,
    evaluate_wav,
    update_ema,
)
from test_vtl_opt_smooth import (
    make_gaussian_kernel,
    apply_lowpass_1d,
    param_jitter_score,
)
from train_vtl_surrogate_dagger import (
    synth_vtl_geometric_rms,
    envelope_warble_metrics,
)


def extract_clean_prosody(wav_f32: np.ndarray, n_fr: int, fmin: float = 60.0, fmax: float = 260.0):
    """
    C++ pyworld (DIO+StoneMask) veya yedek hizli librosa.yin ile 100x hizli,
    oktav hatasiz (fmax=260 Hz) temiz F0, voicing ve RMS cikarir.
    """
    rms_r = librosa.feature.rms(y=wav_f32, frame_length=1024, hop_length=HOP_LENGTH)[0]

    def fit_len(arr, fill=0.0):
        arr = np.asarray(arr, dtype=np.float32)
        if len(arr) >= n_fr:
            return arr[:n_fr]
        return np.pad(arr, (0, n_fr - len(arr)), mode="edge") if len(arr) > 0 else np.full(n_fr, fill, dtype=np.float32)

    rms_r = fit_len(rms_r, 0.0)
    rms_smooth = uniform_filter1d(rms_r, size=5).astype(np.float32)

    try:
        import pyworld as pw
        x64 = wav_f32.astype(np.float64)
        fp_ms = (HOP_LENGTH / float(SR)) * 1000.0
        _f0, t_ax = pw.dio(x64, SR, f0_floor=fmin, f0_ceil=fmax, frame_period=fp_ms)
        f0_raw = pw.stonemask(x64, _f0, t_ax, SR)
        f0_r = fit_len(f0_raw, 0.0)
        voiced_r = (f0_r >= fmin) & (f0_r <= fmax) & (rms_smooth >= 0.008)
        vprob_r = uniform_filter1d(voiced_r.astype(np.float32), size=3)
    except Exception:
        f0_raw = librosa.yin(wav_f32, fmin=fmin, fmax=fmax, sr=SR, frame_length=1024, hop_length=HOP_LENGTH)
        f0_r = fit_len(f0_raw, 0.0)
        voiced_r = np.isfinite(f0_r) & (f0_r >= fmin + 2.0) & (f0_r <= fmax - 2.0) & (rms_smooth >= 0.012)
        vprob_r = uniform_filter1d(voiced_r.astype(np.float32), size=3)

    valid = voiced_r & np.isfinite(f0_r) & (f0_r >= fmin) & (f0_r <= fmax)
    if valid.sum() > 5:
        idx = np.arange(n_fr)
        f0_interp = np.interp(idx, idx[valid], f0_r[valid]).astype(np.float32)
        f0_med = median_filter(f0_interp, size=5)
        f0_clean = gaussian_filter1d(f0_med, sigma=2.2).astype(np.float32)
    else:
        f0_clean = np.full(n_fr, 125.0, dtype=np.float32)

    return f0_clean, vprob_r.astype(np.float32), rms_smooth


def _prep_worker(fp):
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
    d = np.load(fp)
    r_f32 = d["real_int16"].astype(np.float32) / 32768.0
    m30 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
    rmel = compute_mel100(r_f32, mel_basis)
    n_fr = min(len(m30), rmel.shape[1])
    if n_fr < 48:
        return None
    f0_c, vprob_c, rms_c = extract_clean_prosody(r_f32[:n_fr * HOP_LENGTH], n_fr, fmin=60.0, fmax=260.0)
    return (
        os.path.basename(fp),
        rmel[:, :n_fr].astype(np.float16),
        m30[:n_fr].T.astype(np.float16),
        f0_c.astype(np.float16),
        vprob_c.astype(np.float16),
        rms_c.astype(np.float16),
    )


class TurkishTensorTractNet(nn.Module):
    """Gerçek Mel100 + Temiz F0 + vprob + LogRMS (103 kanal) -> Pürüzsüz motor30 (30 kanal)."""

    def __init__(self, in_dim: int = 103, out_dim: int = 30, dim: int = 384, n_layers: int = 8, smooth_sigma: float = 1.2):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, dim, 5, padding=2)
        dilations = [1, 2, 4, 8, 1, 2, 4, 8][:n_layers]
        self.blocks = nn.ModuleList([ConvNeXtBlock1D(dim, kernel_size=7, dilation=d) for d in dilations])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, out_dim)
        self.smooth_sigma = smooth_sigma
        self.register_buffer("lp_ker", make_gaussian_kernel(smooth_sigma, torch.device("cpu")))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, 103, T] -> returns motor30_norm [B, 30, T]
        h = self.in_proj(feat)
        for blk in self.blocks:
            h = blk(h)
        out = self.out_proj(self.out_norm(h.transpose(1, 2))).transpose(1, 2)
        if self.smooth_sigma > 0:
            out = apply_lowpass_1d(out, self.lp_ker)
        return out


class InverseMapperDataset(Dataset):
    def __init__(self, items, mel_mean, mel_std, m_mean, m_std, seg_frames=128):
        self.items = items
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.m_mean = m_mean
        self.m_std = m_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        _, rmel, m30, f0, vprob, rms = self.items[idx % len(self.items)]
        T = rmel.shape[1]
        if T <= self.seg_frames:
            pad = self.seg_frames - T
            rmel_s = np.pad(rmel.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            m30_s = np.pad(m30.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            f0_s = np.pad(f0.astype(np.float32), (0, pad), mode="edge")
            vp_s = np.pad(vprob.astype(np.float32), (0, pad), mode="edge")
            rms_s = np.pad(rms.astype(np.float32), (0, pad), mode="edge")
        else:
            st = random.randint(0, T - self.seg_frames)
            rmel_s = rmel[:, st:st + self.seg_frames].astype(np.float32)
            m30_s = m30[:, st:st + self.seg_frames].astype(np.float32)
            f0_s = f0[st:st + self.seg_frames].astype(np.float32)
            vp_s = vprob[st:st + self.seg_frames].astype(np.float32)
            rms_s = rms[st:st + self.seg_frames].astype(np.float32)

        rmel_n = (rmel_s - self.mel_mean) / self.mel_std
        f0_n = ((f0_s - 130.0) / 50.0)[None, :]
        vp_n = vp_s[None, :]
        lrms_n = ((np.log(rms_s + 1e-4) + 4.5) / 2.0)[None, :]
        feat = np.concatenate([rmel_n, f0_n, vp_n, lrms_n], axis=0).astype(np.float32)
        m30_n = ((m30_s - self.m_mean) / self.m_std).astype(np.float32)

        return (
            torch.from_numpy(feat),
            torch.from_numpy(rmel_s),
            torch.from_numpy(m30_n),
            torch.from_numpy(f0_s),
            torch.from_numpy(vp_s),
            torch.from_numpy(rms_s),
        )


def silence_contrast_db(real_wav: np.ndarray, gen_wav: np.ndarray) -> dict:
    def frame_rms(x, win=1024, hop=256):
        n = (len(x) - win) // hop + 1
        idx = np.arange(win)[None, :] + np.arange(n)[:, None] * hop
        return np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    r_o = frame_rms(real_wav)
    r_g = frame_rms(gen_wav)
    L = min(len(r_o), len(r_g))
    r_o, r_g = r_o[:L], r_g[:L]
    sil = r_o < 0.012
    sp = r_o >= 0.030
    s_db = float(20.0 * np.log10(np.mean(r_g[sil]) + 1e-7))
    sp_db = float(20.0 * np.log10(np.mean(r_g[sp]) + 1e-7))
    return {"silence_db": round(s_db, 1), "speech_db": round(sp_db, 1), "contrast_db": round(sp_db - s_db, 1)}


def evaluate_wav_safe(real_wav: np.ndarray, gen_wav: np.ndarray, mel_basis: np.ndarray) -> dict:
    """Numba/librosa.pyin kullanmadan (Python 3.13 segfaultsuz) pyworld F0 + Mel100 + MR-STFT olcer."""
    import pyworld as pw
    L = min(len(real_wav), len(gen_wav))
    r, g = real_wav[:L].astype(np.float32), gen_wav[:L].astype(np.float32)
    mr = compute_mel100(r, mel_basis)
    mg = compute_mel100(g, mel_basis)
    tm = min(mr.shape[1], mg.shape[1])
    mel_l1 = float(np.mean(np.abs(mg[:, :tm] - mr[:, :tm])))
    stft_l = float(mr_stft_loss(torch.from_numpy(g).unsqueeze(0), torch.from_numpy(r).unsqueeze(0)))

    fp_ms = (HOP_LENGTH / float(SR)) * 1000.0
    r64, g64 = r.astype(np.float64), g.astype(np.float64)
    _fr, tr = pw.dio(r64, SR, f0_floor=60.0, f0_ceil=260.0, frame_period=fp_ms)
    f_r = pw.stonemask(r64, _fr, tr, SR)
    _fg, tg = pw.dio(g64, SR, f0_floor=60.0, f0_ceil=260.0, frame_period=fp_ms)
    f_g = pw.stonemask(g64, _fg, tg, SR)

    mm = min(len(f_r), len(f_g))
    f_r, f_g = f_r[:mm], f_g[:mm]
    v_r = (f_r >= 60.0) & (f_r <= 260.0)
    v_g = (f_g >= 60.0) & (f_g <= 260.0)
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


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="/content/Seslab/results/antalia_opt.speaker")
    parser.add_argument("--surr-ckpt", default="/content/vtl_surrogate_v2_dagger.pt")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_inv")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    if args.eval_only:
        import vocaltractlab_cython as vtl
        shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
        ev = np.load(os.path.join(args.out_dir, "eval_inputs.npz"))
        val_real_wav = ev["val_real_wav"]
        m_T1, m_T2, m_T3 = ev["m_T1"], ev["m_T2"], ev["m_T3"]
        t_lo, t_hi, g_lo, g_hi = ev["t_lo"], ev["t_hi"], ev["g_lo"], ev["g_hi"]
        m_std = ev["m_std"]
        sr_vtl = float(ev["sr_vtl"][0])
        dur_s = float(ev["dur_s"][0])
        val_hist_ep = ev["val_hist_ep"].tolist()
        val_hist_mel = ev["val_hist_mel"].tolist()
        best_val_mel = float(ev["best_val_mel"][0])
        n_params = float(ev["n_params"][0])
        inf_ms = float(ev["inf_ms"][0])
        elapsed_tr_min = float(ev["elapsed_tr_min"][0])
        t0_ev = time.time()
        work_vtl = os.path.join(args.data_dir, "vtl_inv_eval")
        os.makedirs(work_vtl, exist_ok=True)
        mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
        variants = [
            ("T1_tr_tensortract", m_T1),
            ("T2_tr_tensortract_f0lock", m_T2),
            ("T3_raw_plus_f0_260", m_T3),
        ]
        results = {}
        for key, m_arr in variants:
            w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
            write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
            rep = evaluate_wav_safe(val_real_wav, w, mel_basis)
            rep["param_jitter"] = param_jitter_score(m_arr, m_std)
            rep.update(envelope_warble_metrics(w))
            rep.update(silence_contrast_db(val_real_wav, w))
            results[key] = rep
            print(
                f"  [{key:24s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
                f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Kontrast={rep['contrast_db']} dB | "
                f"Warble={rep['warble_8_25hz_pct']}% | Jitter={rep['param_jitter']}",
                flush=True,
            )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].plot(val_hist_ep, val_hist_mel, marker="o", color="#2563eb", lw=2, label=f"En iyi: {best_val_mel:.4f}")
        axes[0].set_title("Turkce TensorTract v1 Egitim Egrisi (Vekil VTL Mel L1)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Mel100 L1")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        names = ["A: Ham TT2", "E4: Adam Opt", "T3: TT2+F0(260)", "T1: TR-TT v1", "T2: TR-TT+F0"]
        mel_v = [1.5117, 1.0168, results["T3_raw_plus_f0_260"]["mel100_l1"], results["T1_tr_tensortract"]["mel100_l1"], results["T2_tr_tensortract_f0lock"]["mel100_l1"]]
        stft_v = [2.6699, 1.9978, results["T3_raw_plus_f0_260"]["mrstft"], results["T1_tr_tensortract"]["mrstft"], results["T2_tr_tensortract_f0lock"]["mrstft"]]
        x = np.arange(len(names))
        w_b = 0.36
        axes[1].bar(x - w_b / 2, mel_v, width=w_b, color="#2563eb", label="Mel100 L1")
        axes[1].bar(x + w_b / 2, stft_v, width=w_b, color="#16a34a", label="MR-STFT")
        for i, (mv, sv) in enumerate(zip(mel_v, stft_v)):
            axes[1].text(i - w_b / 2, mv + 0.03, f"{mv:.2f}", ha="center", fontsize=8)
            axes[1].text(i + w_b / 2, sv + 0.03, f"{sv:.2f}", ha="center", fontsize=8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(names, rotation=15)
        axes[1].set_title("Gercek VTL 2.4.2 Final Kiyaslama (Dusuk Iyi)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "turkish_tensortract_v1_grafik.png"), dpi=140)
        plt.close(fig)
        summary = {
            "version": "Step 2e: Turkish TensorTract v1 (End-to-End Neural Inverse Mapper)",
            "params_m": round(n_params, 2),
            "inference_ms_14s_clip": inf_ms,
            "best_val_surr_mel_l1": round(best_val_mel, 4),
            "results": results,
            "elapsed_min": round(elapsed_tr_min + (time.time() - t0_ev) / 60.0, 2),
            "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
        }
        with open(os.path.join(args.out_dir, "turkish_tensortract_v1_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("\n=== OZET ===", flush=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0_all = time.time()

    import vocaltractlab_cython as vtl
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    sr_vtl = float(vtl.get_constants()["sr_internal"])
    t_info = vtl.get_param_info("tract")
    g_info = vtl.get_param_info("glottis")
    t_lo = np.array([float(p["min"]) for p in t_info], dtype=np.float32)
    t_hi = np.array([float(p["max"]) for p in t_info], dtype=np.float32)
    g_lo = np.array([float(p["min"]) for p in g_info], dtype=np.float32)
    g_hi = np.array([float(p["max"]) for p in g_info], dtype=np.float32)
    lo_30 = np.concatenate([t_lo, g_lo])
    hi_30 = np.concatenate([t_hi, g_hi])

    # Dondurulmus DAgger Vekil VTL v2'yi yukle
    s_ckpt = torch.load(args.surr_ckpt, map_location=device, weights_only=False)
    m_mean, m_std = s_ckpt["m_mean"], s_ckpt["m_std"]
    mel_mean, mel_std = s_ckpt["mel_mean"], s_ckpt["mel_std"]

    surrogate = VTLSurrogateNet(in_dim=30, out_dim=N_MELS, dim=384, n_layers=8).to(device)
    surrogate.load_state_dict(s_ckpt["model"])
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    # 5 saatlik veriyi indir ve paralel olarak temiz F0 (fmax=260) + Mel + RMS hazirla
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    n_workers = min(10, os.cpu_count() or 4)
    print(f"601 klip icin temiz F0 (fmax=260 Hz) + Mel + RMS {n_workers} cekirdekte hazirlaniyor...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        prepped = [x for x in pool.map(_prep_worker, npz_files) if x is not None]

    val_item = [x for x in prepped if "1064" in x[0]][0]
    train_items = [x for x in prepped if x[0] != val_item[0]]
    print(f"Veri hazir: {len(train_items)} egitim klibi + {val_item[0]} ({time.time()-t0_all:.1f} sn)", flush=True)

    # Validation gercek wav ve ham motor30'u oku
    val_fp = [p for p in npz_files if "1064" in os.path.basename(p)][0]
    vd = np.load(val_fp)
    val_real_wav_full = vd["real_int16"].astype(np.float32) / 32768.0
    val_raw_m30 = (vd["motor30_f16"] if "motor30_f16" in vd else vd["motor30"]).astype(np.float32)
    _, val_rmel, _, val_f0, val_vp, val_rms = val_item
    n_fr_v = val_rmel.shape[1]
    val_real_wav = val_real_wav_full[:n_fr_v * HOP_LENGTH]
    val_raw_m30 = val_raw_m30[:n_fr_v]
    dur_s = len(val_real_wav) / float(SR)

    # Validation girdi tensoru
    v_rmel_f32 = val_rmel.astype(np.float32)
    v_f0_f32 = val_f0.astype(np.float32)
    v_vp_f32 = val_vp.astype(np.float32)
    v_rms_f32 = val_rms.astype(np.float32)
    v_feat_np = np.concatenate([
        (v_rmel_f32 - mel_mean) / mel_std,
        ((v_f0_f32 - 130.0) / 50.0)[None, :],
        v_vp_f32[None, :],
        ((np.log(v_rms_f32 + 1e-4) + 4.5) / 2.0)[None, :],
    ], axis=0).astype(np.float32)
    t_val_feat = torch.from_numpy(v_feat_np).unsqueeze(0).to(device)
    t_val_rmel = torch.from_numpy(v_rmel_f32).unsqueeze(0).to(device)

    # Tensor sabitleri
    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    # Model & Egitim
    ds = InverseMapperDataset(train_items, mel_mean, mel_std, m_mean, m_std, seg_frames=128)
    loader = DataLoader(ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0)

    inv_net = TurkishTensorTractNet(in_dim=103, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).to(device)
    inv_ema = copy.deepcopy(inv_net).eval()
    n_params = sum(p.numel() for p in inv_net.parameters()) / 1e6
    print(f"TurkishTensorTractNet: {n_params:.2f}M param | epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(inv_net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # Anchor mask: F0 (19) ve PR (20) serbestce gercek sese uysun, diger 28 kanal nazikce TT2'ye capalansin
    anc_mask = torch.ones((1, 30, 1), dtype=torch.float32, device=device)
    anc_mask[:, 19, :] = 0.0
    anc_mask[:, 20, :] = 0.25

    val_hist_ep, val_hist_mel = [], []
    best_val_mel = 999.0
    best_state = None
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        inv_net.train()
        ep_mel = 0.0
        n_b = 0
        for feat, rmel_tgt, tt2_n, f0_tgt, vp_tgt, rms_tgt in loader:
            feat = feat.to(device)
            rmel_tgt = rmel_tgt.to(device)
            tt2_n = tt2_n.to(device)
            f0_tgt = f0_tgt.to(device)      # [B, T]
            vp_tgt = vp_tgt.to(device)      # [B, T]
            rms_tgt = rms_tgt.to(device)    # [B, T]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                m_norm_raw = inv_net(feat)
                m_phys = torch.clamp(m_norm_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                m_norm = (m_phys - t_m_mean) / t_m_std

                pred_mel = surrogate(m_norm) * t_mel_std + t_mel_mean

                # 1) Konusma agirlikli fiziksel Mel + zamansal turev kaybi
                speech_w = torch.where(rms_tgt >= 0.012, 1.0, 0.25).unsqueeze(1)  # [B, 1, T]
                loss_mel = (torch.abs(pred_mel - rmel_tgt) * speech_w).mean()
                loss_dmel = 0.35 * F.l1_loss(pred_mel[..., 1:] - pred_mel[..., :-1], rmel_tgt[..., 1:] - rmel_tgt[..., :-1])

                # 2) Temiz F0 kaybi (sesli karelerde gercek 60-260 Hz F0'a birebir baglan)
                f0_pred = m_phys[:, 19, :]
                v_mask = (vp_tgt > 0.35).float()
                loss_f0 = 2.0 * (torch.abs(f0_pred - f0_tgt) / 50.0 * v_mask).sum() / (v_mask.sum() + 1e-4)

                # 3) Gercek sessizlik kapisi kaybi: kelimeler arasinda (RMS < 0.010) akciger basincini (PR=ch20) 0'a indir!
                sil_mask = torch.clamp((0.011 - rms_tgt) / 0.006, 0.0, 1.0)
                pr_pred = m_phys[:, 20, :]
                pr_scale = float(g_hi[1] - g_lo[1]) + 1e-4
                loss_sil = 1.5 * ((pr_pred - float(g_lo[1])) / pr_scale * sil_mask).pow(2).mean()

                # 4) Fiziksel yumusaklik + TT2 manifold capasi (sifir baloncuk, sifir OOD patlama)
                vel = m_norm[..., 1:] - m_norm[..., :-1]
                acc = vel[..., 1:] - vel[..., :-1]
                loss_smooth = 0.15 * vel.pow(2).mean() + 0.35 * acc.pow(2).mean()
                loss_anc = 0.12 * ((m_norm - tt2_n).pow(2) * anc_mask).mean()

                loss = loss_mel + loss_dmel + loss_f0 + loss_sil + loss_smooth + loss_anc

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(inv_net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            update_ema(inv_ema, inv_net, decay=0.995)
            ep_mel += float(loss_mel.item())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            inv_ema.eval()
            with torch.inference_mode():
                vm_n = inv_ema(t_val_feat)
                vm_p = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                vm_n2 = (vm_p - t_m_mean) / t_m_std
                vp_mel = surrogate(vm_n2) * t_mel_std + t_mel_mean
                v_l1 = float(F.l1_loss(vp_mel, t_val_rmel).item())
            val_hist_ep.append(ep)
            val_hist_mel.append(v_l1)
            if v_l1 < best_val_mel:
                best_val_mel = v_l1
                best_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
            print(f"InvMapper Ep {ep:3d}/{args.epochs} | TrMel {ep_mel/max(1,n_b):.4f} | Val SurrMel L1 {v_l1:.4f} | {(time.time()-t_tr)/60.0:.1f} dk", flush=True)

    inv_ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    inv_ema.eval()

    torch.save({
        "model": best_state,
        "m_mean": m_mean, "m_std": m_std,
        "mel_mean": mel_mean, "mel_std": mel_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_surr_mel_l1": round(best_val_mel, 4),
    }, os.path.join(args.out_dir, "turkish_tensortract_v1.pt"))

    # Gercek VTL 2.4.2 degerlendirmesi (T1, T2, T3)
    t_inf0 = time.time()
    with torch.inference_mode():
        vm_n = inv_ema(t_val_feat)
        m_T1 = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30).squeeze(0).cpu().numpy().T  # [T, 30]
    inf_ms = round((time.time() - t_inf0) * 1000.0, 1)
    print(f"Turkce TensorTract v1 tek klip cikis suresi: {inf_ms} ms!", flush=True)

    m_T2 = m_T1.copy()
    m_T2[:, 19] = np.clip(v_f0_f32, g_lo[0], g_hi[0])

    m_T3 = val_raw_m30.copy()
    m_T3[:, 19] = np.clip(v_f0_f32, g_lo[0], g_hi[0])

    np.savez_compressed(
        os.path.join(args.out_dir, "eval_inputs.npz"),
        val_real_wav=val_real_wav,
        m_T1=m_T1, m_T2=m_T2, m_T3=m_T3,
        t_lo=t_lo, t_hi=t_hi, g_lo=g_lo, g_hi=g_hi,
        m_std=m_std, sr_vtl=np.array([sr_vtl], dtype=np.float32),
        dur_s=np.array([dur_s], dtype=np.float32),
        val_hist_ep=np.array(val_hist_ep, dtype=np.int32),
        val_hist_mel=np.array(val_hist_mel, dtype=np.float32),
        best_val_mel=np.array([best_val_mel], dtype=np.float32),
        n_params=np.array([n_params], dtype=np.float32),
        inf_ms=np.array([inf_ms], dtype=np.float32),
        elapsed_tr_min=np.array([(time.time() - t0_all) / 60.0], dtype=np.float32),
    )
    if args.train_only:
        print("TRAIN_ONLY tamamlandi, temiz surecte degerlendirmeye geciliyor.", flush=True)
        return

    work_vtl = os.path.join(args.data_dir, "vtl_inv_eval")
    os.makedirs(work_vtl, exist_ok=True)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

    variants = [
        ("T1_tr_tensortract", m_T1),
        ("T2_tr_tensortract_f0lock", m_T2),
        ("T3_raw_plus_f0_260", m_T3),
    ]

    results = {}
    for key, m_arr in variants:
        w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        rep = evaluate_wav_safe(val_real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        rep.update(envelope_warble_metrics(w))
        rep.update(silence_contrast_db(val_real_wav, w))
        results[key] = rep
        print(
            f"  [{key:24s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Kontrast={rep['contrast_db']} dB | "
            f"Warble={rep['warble_8_25hz_pct']}% | Jitter={rep['param_jitter']}",
            flush=True,
        )

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(val_hist_ep, val_hist_mel, marker="o", color="#2563eb", lw=2, label=f"En iyi: {best_val_mel:.4f}")
    axes[0].set_title("Turkce TensorTract v1 Egitim Egrisi (Vekil VTL Mel L1)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mel100 L1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    names = ["A: Ham TT2", "E4: Adam Opt", "T3: TT2+F0(260)", "T1: TR-TT v1", "T2: TR-TT+F0"]
    mel_v = [1.5117, 1.0168, results["T3_raw_plus_f0_260"]["mel100_l1"], results["T1_tr_tensortract"]["mel100_l1"], results["T2_tr_tensortract_f0lock"]["mel100_l1"]]
    stft_v = [2.6699, 1.9978, results["T3_raw_plus_f0_260"]["mrstft"], results["T1_tr_tensortract"]["mrstft"], results["T2_tr_tensortract_f0lock"]["mrstft"]]
    x = np.arange(len(names))
    w_b = 0.36
    axes[1].bar(x - w_b / 2, mel_v, width=w_b, color="#2563eb", label="Mel100 L1")
    axes[1].bar(x + w_b / 2, stft_v, width=w_b, color="#16a34a", label="MR-STFT")
    for i, (mv, sv) in enumerate(zip(mel_v, stft_v)):
        axes[1].text(i - w_b / 2, mv + 0.03, f"{mv:.2f}", ha="center", fontsize=8)
        axes[1].text(i + w_b / 2, sv + 0.03, f"{sv:.2f}", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=15)
    axes[1].set_title("Gercek VTL 2.4.2 Final Kiyaslama (Dusuk Iyi)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "turkish_tensortract_v1_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Step 2e: Turkish TensorTract v1 (End-to-End Neural Inverse Mapper)",
        "params_m": round(n_params, 2),
        "inference_ms_14s_clip": inf_ms,
        "best_val_surr_mel_l1": round(best_val_mel, 4),
        "results": results,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "turkish_tensortract_v1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
