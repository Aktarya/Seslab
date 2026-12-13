#!/usr/bin/env python3
"""
Seslab Ucretsiz CPU Testi: T1 Vizildama & T3 Genizsilik Capraz Teshisi (H1, H2, H3)
- 0.00 Colab kredisi: Drive'daki hazir eval_inputs.npz uzerinden GitHub Actions CPU'da gercek VTL 2.4.2 calistirir.
"""

import argparse
import datetime
import faulthandler
import json
import os
import shutil
import sys
import time

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, HOP_LENGTH, N_MELS, write_wav_24k
from test_vtl_opt_smooth import param_jitter_score
from train_vtl_surrogate_dagger import synth_vtl_geometric_rms, envelope_warble_metrics
from train_turkish_tensortract_v1 import (
    extract_clean_prosody,
    silence_contrast_db,
    evaluate_wav_safe,
)


def apply_clean_silence_unvoiced_gate(m30: np.ndarray, vprob: np.ndarray, rms: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """
    Gercek sese dayali yumusak sessizlik & otumsuz unsuz kapisi:
      - Tam duraklamada (rms < 0.015): akciger basincini (PR=ch20) yumusakca 0'a indirir.
      - Otumsuz unsuzlerde (s, sh, f, t, k, p; aktif konusma ama vprob dusuk):
        hava akisini korur ama ses tellerini (XB=ch21, XT=ch22) hafifce aralayip vizildamayi keser.
    """
    m = m30.copy().astype(np.float32)
    T = min(len(m), len(vprob), len(rms))
    vp = uniform_filter1d(vprob[:T].astype(np.float32), size=3)
    rm = uniform_filter1d(rms[:T].astype(np.float32), size=5)

    # 1) Aktif konusma maskesi: 0 (tam sessizlik) -> 1 (aktif konusma)
    active = np.clip((rm - 0.008) / 0.012, 0.0, 1.0)
    # 2) Sesli maskesi: 0 (otumsuz) -> 1 (sesli)
    voiced = np.clip((vp - 0.15) / 0.45, 0.0, 1.0)
    # 3) Otumsuz aktif konusma (s, sh, f, t, k, p)
    unvoiced_speech = active * (1.0 - voiced)
    # 4) Tam sessizlik / duraklama
    silence = 1.0 - active

    # PR (ch 20 = lung_pressure): sessizlikte 0'a, otumsuz unsuzde %75'e cek
    pr_mult = voiced * active + unvoiced_speech * 0.75
    m[:T, 20] = np.clip(m[:T, 20] * pr_mult, g_lo[1], g_hi[1])

    # XB (ch 21) ve XT (ch 22): otumsuz unsuz ve sessizlikte ses tellerini hafifce arala (titresim dursun)
    open_add = unvoiced_speech * 0.08 + silence * 0.05
    m[:T, 21] = np.clip(m[:T, 21] + open_add, g_lo[2], g_hi[2])
    m[:T, 22] = np.clip(m[:T, 22] + open_add, g_lo[3], g_hi[3])
    return m


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-npz", required=True)
    parser.add_argument("--speaker", default="results/antalia_opt.speaker")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    work_vtl = os.path.join(args.out_dir, "_vtl_tmp")
    os.makedirs(work_vtl, exist_ok=True)

    import vocaltractlab_cython as vtl
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    g_info = vtl.get_param_info("glottis")
    g_names = [p["name"] for p in g_info]

    ev = np.load(args.eval_npz)
    val_real_wav = ev["val_real_wav"].astype(np.float32)
    m_T1 = ev["m_T1"].astype(np.float32)
    m_T3 = ev["m_T3"].astype(np.float32)
    t_lo, t_hi, g_lo, g_hi = ev["t_lo"], ev["t_hi"], ev["g_lo"], ev["g_hi"]
    m_std = ev["m_std"]
    sr_vtl = float(ev["sr_vtl"][0])
    dur_s = float(ev["dur_s"][0])

    # T1 vs T3 girtlak farki teshisi
    glottis_diff = {}
    print("=== T1 vs T3 GIRTLAK PARAMETRE FARKI ===", flush=True)
    for j, name in enumerate(g_names):
        ch = 19 + j
        d_mean = float(np.mean(m_T1[:, ch] - m_T3[:, ch]))
        d_std = float(np.std(m_T1[:, ch] - m_T3[:, ch]))
        t1_m, t3_m = float(np.mean(m_T1[:, ch])), float(np.mean(m_T3[:, ch]))
        glottis_diff[name] = {
            "t1_mean": round(t1_m, 4),
            "t3_mean": round(t3_m, 4),
            "diff_mean": round(d_mean, 4),
            "diff_std": round(d_std, 4),
        }
        print(f"  ch{ch:2d} ({name:22s}): T1={t1_m:8.4f} | T3={t3_m:8.4f} | fark={d_mean:+8.4f} (std={d_std:.4f})", flush=True)

    # Gercek sesten temiz voicing & RMS
    _, vprob, rms = extract_clean_prosody(val_real_wav, len(m_T1), fmin=60.0, fmax=260.0)

    # H1: T1 ses yolu (0..18) + T3 dogal girtlagi (19..29)
    m_H1 = m_T1.copy()
    m_H1[:, 19:] = m_T3[:, 19:]

    # H2: H1 + temiz sessizlik ve otumsuz unsuz kapisi
    m_H2 = apply_clean_silence_unvoiced_gate(m_H1, vprob, rms, g_lo, g_hi)

    # H3: T1 ses yolu + %50 yumusatilmis girtlak + temiz kapi
    m_H3 = m_T1.copy()
    m_H3[:, 19] = m_T3[:, 19]
    m_H3[:, 20:] = 0.5 * m_T1[:, 20:] + 0.5 * m_T3[:, 20:]
    m_H3 = apply_clean_silence_unvoiced_gate(m_H3, vprob, rms, g_lo, g_hi)

    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
    variants = [
        ("H1_T1tract_T3glottis", m_H1),
        ("H2_H1_clean_gate", m_H2),
        ("H3_T1_blend50_gate", m_H3),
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
            f"  [{key:22s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Voiced={rep['gen_voiced']}/{rep['real_voiced']} | "
            f"Kontrast={rep['contrast_db']} dB | Warble={rep['warble_8_25hz_pct']}% | Jitter={rep['param_jitter']}",
            flush=True,
        )

    summary = {
        "version": "Step 2e-diag: Free CPU Glottis Ablation (H1-H3)",
        "glottis_diff_T1_vs_T3": glottis_diff,
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "glottis_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
