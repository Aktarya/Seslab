#!/usr/bin/env python3
"""
Seslab Adim 2f (Secenek B): Dogrudan Whisper-Mel80 Vekil VTL + Whisper Anlasilirlik (CER) Kayipli TurkishTensorTractNet v2
- Faz 1: 601 klip (100 fps, 16 kHz) uzerinde dogrudan motor30 -> Whisper-Mel80 Vekil VTL (vtl_surrogate_whisper80.pt)
- Faz 2: Dondurulmus Whisper-Mel80 Vekil VTL + Dondurulmus openai/whisper-small Encoder (katman 4, 8, 12)
         anlasilirlik kaybi + anti-vizilti girtlak capasi ile TurkishTensorTractNet v2 egitimi
- Faz 3 (--eval-only): Gercek VTL 2.4.2 ile W1 & W2 sentezi + openai/whisper-medium ile
         mevcut TUM sesler (Orijinal, A_raw, E4, T1, T3, H1-H3, W1, W2) icin Turkce CER & WER tablosu!
"""

import argparse
import copy
import datetime
import faulthandler
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import time
import wave

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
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
    ConvNeXtBlock1D,
    VTLSurrogateNet,
    load_wav_24k,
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
from train_turkish_tensortract_v1 import (
    TurkishTensorTractNet,
    silence_contrast_db,
    evaluate_wav_safe,
)

SR_W = 16000
HOP_W = 160      # 100 fps (10 ms)
NFFT_W = 400
NMELS_W = 80


def compute_whisper_log_mel(wav_16k: np.ndarray, mel_filters_80x201: np.ndarray) -> np.ndarray:
    """OpenAI Whisper log_mel_spectrogram ile bit-birebir uyumlu, keyfi uzunluklu [80, T] Mel80."""
    stft = librosa.stft(wav_16k.astype(np.float32), n_fft=NFFT_W, hop_length=HOP_W, win_length=NFFT_W, window="hann", center=True)
    magnitudes = np.abs(stft[:, :-1]) ** 2
    mel_spec = np.matmul(mel_filters_80x201, magnitudes)
    log_spec = np.log10(np.clip(mel_spec, 1e-10, None))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)


def extract_clean_prosody_16k(wav_16k: np.ndarray, n_fr: int, fmin: float = 60.0, fmax: float = 260.0):
    """16 kHz / 100 fps (10 ms) ekseninde C++ pyworld ile oktav-hatasiz temiz F0, voicing ve RMS."""
    import pyworld as pw

    def fit_len(arr, fill=0.0):
        arr = np.asarray(arr, dtype=np.float32)
        if len(arr) >= n_fr:
            return arr[:n_fr]
        return np.pad(arr, (0, n_fr - len(arr)), mode="edge") if len(arr) > 0 else np.full(n_fr, fill, dtype=np.float32)

    rms_r = librosa.feature.rms(y=wav_16k, frame_length=NFFT_W, hop_length=HOP_W)[0]
    rms_r = fit_len(rms_r, 0.0)
    rms_smooth = uniform_filter1d(rms_r, size=5).astype(np.float32)

    x64 = wav_16k.astype(np.float64)
    _f0, t_ax = pw.dio(x64, SR_W, f0_floor=fmin, f0_ceil=fmax, frame_period=10.0)
    f0_raw = pw.stonemask(x64, _f0, t_ax, SR_W)
    f0_r = fit_len(f0_raw, 0.0)
    voiced_r = (f0_r >= fmin) & (f0_r <= fmax) & (rms_smooth >= 0.008)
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


_W_MEL_FILTERS = None


def _init_prep_worker(mel_filters):
    global _W_MEL_FILTERS
    _W_MEL_FILTERS = mel_filters


def _prep_worker_100fps(fp):
    d = np.load(fp)
    r24 = d["real_int16"].astype(np.float32) / 32768.0
    v24 = d["vtl_int16"].astype(np.float32) / 32768.0
    m30 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)  # [T_m, 30]

    r16 = resample_poly(r24, 2, 3).astype(np.float32)
    v16 = resample_poly(v24, 2, 3).astype(np.float32)
    L16 = min(len(r16), len(v16))
    r16, v16 = r16[:L16], v16[:L16]

    rmel_w = compute_whisper_log_mel(r16, _W_MEL_FILTERS)  # [80, T_w]
    vmel_w = compute_whisper_log_mel(v16, _W_MEL_FILTERS)  # [80, T_w]
    n_fr = min(rmel_w.shape[1], vmel_w.shape[1])
    if n_fr < 64 or len(m30) < 32:
        return None
    rmel_w = rmel_w[:, :n_fr]
    vmel_w = vmel_w[:, :n_fr]

    # motor30'u 93.75 fps'ten tam 100 fps'e dogrusal yeniden ornekle
    x_old = np.linspace(0.0, 1.0, len(m30))
    x_new = np.linspace(0.0, 1.0, n_fr)
    m30_100 = np.empty((30, n_fr), dtype=np.float32)
    for c in range(30):
        m30_100[c] = np.interp(x_new, x_old, m30[:, c])

    f0_c, vprob_c, rms_c = extract_clean_prosody_16k(r16[:n_fr * HOP_W], n_fr, fmin=60.0, fmax=260.0)
    return (
        os.path.basename(fp),
        rmel_w.astype(np.float16),
        vmel_w.astype(np.float16),
        m30_100.astype(np.float16),
        f0_c.astype(np.float16),
        vprob_c.astype(np.float16),
        rms_c.astype(np.float16),
    )


class WhisperSurrogateDataset(Dataset):
    def __init__(self, items, m_mean, m_std, seg_frames=160):
        self.items = items
        self.m_mean = m_mean
        self.m_std = m_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        _, _, vmel, m30, _, _, _ = self.items[idx % len(self.items)]
        T = vmel.shape[1]
        if T <= self.seg_frames:
            pad = self.seg_frames - T
            vm_s = np.pad(vmel.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            m_s = np.pad(m30.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
        else:
            st = random.randint(0, T - self.seg_frames)
            vm_s = vmel[:, st:st + self.seg_frames].astype(np.float32)
            m_s = m30[:, st:st + self.seg_frames].astype(np.float32)
        m_n = ((m_s - self.m_mean) / self.m_std).astype(np.float32)
        return torch.from_numpy(m_n), torch.from_numpy(vm_s)


class WhisperInverseDataset(Dataset):
    def __init__(self, items, m_mean, m_std, seg_frames=160):
        self.items = items
        self.m_mean = m_mean
        self.m_std = m_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 2

    def __getitem__(self, idx):
        _, rmel, _, m30, f0, vprob, rms = self.items[idx % len(self.items)]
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

        f0_n = ((f0_s - 130.0) / 50.0)[None, :]
        vp_n = vp_s[None, :]
        lrms_n = ((np.log(rms_s + 1e-4) + 4.5) / 2.0)[None, :]
        feat = np.concatenate([rmel_s, f0_n, vp_n, lrms_n], axis=0).astype(np.float32)
        m30_n = ((m30_s - self.m_mean) / self.m_std).astype(np.float32)

        return (
            torch.from_numpy(feat),
            torch.from_numpy(rmel_s),
            torch.from_numpy(m30_n),
            torch.from_numpy(f0_s),
            torch.from_numpy(vp_s),
            torch.from_numpy(rms_s),
        )


def whisper_encoder_features(enc, mel_80_T: torch.Tensor, tap_layers=(3, 7, 11)):
    """
    Dondurulmus WhisperEncoder'i 3000 karelik padding olmadan dogrudan T karede calistirir
    (T=256 -> conv2 sonrasi L=128 token, 10x hizli ve tam turevlenebilir!).
    """
    h = F.gelu(enc.conv1(mel_80_T))
    h = F.gelu(enc.conv2(h))
    h = h.permute(0, 2, 1)  # [B, L, D]
    L = h.shape[1]
    h = h + enc.embed_positions.weight[:L].unsqueeze(0)
    feats = []
    for idx, layer in enumerate(enc.layers):
        out = layer(h, attention_mask=None, layer_head_mask=None)
        h = out[0] if isinstance(out, tuple) else out
        if idx in tap_layers:
            feats.append(enc.layer_norm(h) if idx == len(enc.layers) - 1 else h)
    return feats


def normalize_tr_text(s: str) -> str:
    """Turkce harfleri (c, g, i, o, s, u + noktalilari) koruyarak CER/WER normalizasyonu."""
    tr_map = str.maketrans({"İ": "i", "I": "ı", "Ç": "ç", "Ğ": "ğ", "Ö": "ö", "Ş": "ş", "Ü": "ü"})
    s = s.translate(tr_map).lower()
    s = re.sub(r"[^a-zçğıöşü0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def edit_distance(seq1, seq2) -> int:
    m, n = len(seq1), len(seq2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        a = seq1[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a == seq2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_cer_wer(ref_text: str, hyp_text: str):
    r = normalize_tr_text(ref_text)
    h = normalize_tr_text(hyp_text)
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    rw, hw = r.split(), h.split()
    cer = (edit_distance(rc, hc) / max(1, len(rc))) * 100.0
    wer = (edit_distance(rw, hw) / max(1, len(rw))) * 100.0
    return round(cer, 1), round(wer, 1)


def run_eval_only(args):
    import vocaltractlab_cython as vtl
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    t0_ev = time.time()
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    ev = np.load(os.path.join(args.out_dir, "eval_inputs_v2.npz"))
    val_real_wav = ev["val_real_wav"].astype(np.float32)
    m_W1 = ev["m_W1"].astype(np.float32)
    m_W2 = ev["m_W2"].astype(np.float32)
    t_lo, t_hi, g_lo, g_hi = ev["t_lo"], ev["t_hi"], ev["g_lo"], ev["g_hi"]
    m_std = ev["m_std"]
    sr_vtl = float(ev["sr_vtl"][0])
    dur_s = float(ev["dur_s"][0])
    val_hist_ep = ev["val_hist_ep"].tolist()
    val_hist_wh = ev["val_hist_wh"].tolist()
    best_val_surr = float(ev["best_val_surr"][0])
    best_val_wh = float(ev["best_val_wh"][0])
    n_params = float(ev["n_params"][0])
    inf_ms = float(ev["inf_ms"][0])
    elapsed_tr_min = float(ev["elapsed_tr_min"][0])

    work_vtl = os.path.join(args.data_dir, "vtl_inv_eval_v2")
    os.makedirs(work_vtl, exist_ok=True)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

    # 1) Gercek VTL 2.4.2 ile W1 ve W2 sentezi
    w_map = {"Orijinal": val_real_wav}
    new_variants = [
        ("W1_whisper_trtt_v2", m_W1),
        ("W2_whisper_trtt_v2_f0lock", m_W2),
    ]
    results = {}
    for key, m_arr in new_variants:
        w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        w_map[key] = w
        rep = evaluate_wav_safe(val_real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        rep.update(envelope_warble_metrics(w))
        rep.update(silence_contrast_db(val_real_wav, w))
        results[key] = rep
        print(
            f"  [{key:26s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Kontrast={rep['contrast_db']} dB | "
            f"Warble={rep['warble_8_25hz_pct']}% | Jitter={rep['param_jitter']}",
            flush=True,
        )

    # 2) Mevcut tum Drive taban seslerini yukle (varsa)
    baseline_specs = [
        ("A_raw", "vtl_A_raw.wav"),
        ("E4_dagger_opt", "vtl_E4_dagger_medium_smooth.wav"),
        ("T3_raw_f0_260", "vtl_T3_raw_plus_f0_260.wav"),
        ("T1_trtt_v1", "vtl_T1_tr_tensortract.wav"),
        ("H1_T1tr_T3gl", "vtl_H1_T1tract_T3glottis.wav"),
        ("H2_H1_gate", "vtl_H2_H1_clean_gate.wav"),
        ("H3_blend_gate", "vtl_H3_T1_blend50_gate.wav"),
    ]
    if args.baseline_dir and os.path.isdir(args.baseline_dir):
        for lbl, fn in baseline_specs:
            p = os.path.join(args.baseline_dir, fn)
            if os.path.isfile(p):
                bw = load_wav_24k(p)
                w_map[lbl] = bw
                rep = evaluate_wav_safe(val_real_wav, bw, mel_basis)
                rep.update(envelope_warble_metrics(bw))
                rep.update(silence_contrast_db(val_real_wav, bw))
                results[lbl] = rep

    # 3) Bagimsiz guclu hakem: openai/whisper-medium ile TUM seslerde Turkce CER & WER olcumu!
    print("\n=== OPENAI/WHISPER-MEDIUM TURKCE CER & WER DEGERLENDIRMESI ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium", torch_dtype=dtype).to(device).eval()

    def transcribe_tr(wav_24k: np.ndarray) -> str:
        w16 = resample_poly(wav_24k.astype(np.float32), 2, 3).astype(np.float32)
        inp = proc(w16, sampling_rate=SR_W, return_tensors="pt").input_features.to(device=device, dtype=dtype)
        with torch.inference_mode():
            ids = w_model.generate(inp, language="tr", task="transcribe", num_beams=5, max_new_tokens=220)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ref_text = transcribe_tr(w_map["Orijinal"])
    print(f"  [REFERANS (Orijinal)]: {ref_text}", flush=True)

    cer_table = {}
    ordered_keys = ["A_raw", "E4_dagger_opt", "T3_raw_f0_260", "T1_trtt_v1", "H1_T1tr_T3gl", "H2_H1_gate", "H3_blend_gate", "W1_whisper_trtt_v2", "W2_whisper_trtt_v2_f0lock"]
    for k in ordered_keys:
        if k not in w_map:
            continue
        hyp = transcribe_tr(w_map[k])
        cer, wer = compute_cer_wer(ref_text, hyp)
        cer_table[k] = {"cer_pct": cer, "wer_pct": wer, "transcript": hyp}
        if k in results:
            results[k]["cer_pct"] = cer
            results[k]["wer_pct"] = wer
            results[k]["transcript"] = hyp
        print(f"  [{k:26s}] CER={cer:5.1f}% | WER={wer:5.1f}% | Metin: {hyp}", flush=True)

    # 4) Karsilastirma Grafigi
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(val_hist_ep, val_hist_wh, marker="o", color="#2563eb", lw=2, label=f"En iyi Whisper Kaybi: {best_val_wh:.4f}")
    axes[0].set_title("Turkce TensorTract v2 (Whisper Anlasilirlik Egitimi)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Whisper + Mel Kaybi")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    plot_keys = [k for k in ["A_raw", "E4_dagger_opt", "T3_raw_f0_260", "T1_trtt_v1", "W1_whisper_trtt_v2", "W2_whisper_trtt_v2_f0lock"] if k in cer_table]
    short_lbl = {
        "A_raw": "A: Ham TT2",
        "E4_dagger_opt": "E4: Adam",
        "T3_raw_f0_260": "T3: TT2+F0",
        "T1_trtt_v1": "T1: v1(Mel)",
        "W1_whisper_trtt_v2": "W1: v2(Wh)",
        "W2_whisper_trtt_v2_f0lock": "W2: v2+F0",
    }
    x = np.arange(len(plot_keys))
    cers = [cer_table[k]["cer_pct"] for k in plot_keys]
    wers = [cer_table[k]["wer_pct"] for k in plot_keys]
    wb = 0.36
    axes[1].bar(x - wb / 2, cers, width=wb, color="#2563eb", label="Turkce CER (%)")
    axes[1].bar(x + wb / 2, wers, width=wb, color="#f97316", label="Turkce WER (%)")
    for i, (cv, wv) in enumerate(zip(cers, wers)):
        axes[1].text(i - wb / 2, cv + 1.2, f"{cv:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + wb / 2, wv + 1.2, f"{wv:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_lbl[k] for k in plot_keys], rotation=15)
    axes[1].set_title("Gercek VTL 2.4.2 Turkce Anlasilirlik (Dusuk Iyi)")
    axes[1].set_ylabel("Hata Orani (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "turkish_tensortract_v2_whisper_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Step 2f (Option B): Direct Whisper-Mel80 Surrogate + Whisper-Guided TurkishTensorTractNet v2",
        "params_m": round(n_params, 2),
        "inference_ms_14s_clip": inf_ms,
        "best_val_surr_wmel_l1": round(best_val_surr, 4),
        "best_val_whisper_loss": round(best_val_wh, 4),
        "reference_transcript_tr": ref_text,
        "cer_wer_table": cer_table,
        "results": results,
        "elapsed_min": round(elapsed_tr_min + (time.time() - t0_ev) / 60.0, 2),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "turkish_tensortract_v2_whisper_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="/content/Seslab/results/antalia_opt.speaker")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_v2")
    parser.add_argument("--baseline-dir", default="/content/baseline_wavs")
    parser.add_argument("--surr-epochs", type=int, default=140)
    parser.add_argument("--inv-epochs", type=int, default=140)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    if args.eval_only:
        run_eval_only(args)
        return

    from transformers import WhisperFeatureExtractor, WhisperModel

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

    # Whisper-small filterbank (bit-exact [80, 201])
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    if mel_filters.shape[0] != NMELS_W:
        mel_filters = mel_filters.T.copy()
    assert mel_filters.shape == (NMELS_W, NFFT_W // 2 + 1), f"Beklenmeyen mel_filters: {mel_filters.shape}"

    # 1) 601 klibi 100 fps (16 kHz) Whisper-Mel80 + pyworld F0/RMS olarak hazirla
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    n_workers = min(10, os.cpu_count() or 4)
    print(f"601 klip 100fps Whisper-Mel80 + temiz F0 (60-260 Hz) olarak {n_workers} cekirdekte hazirlaniyor...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_prep_worker, initargs=(mel_filters,)) as pool:
        prepped = [x for x in pool.map(_prep_worker_100fps, npz_files) if x is not None]

    val_item = [x for x in prepped if "1064" in x[0]][0]
    train_items = [x for x in prepped if x[0] != val_item[0]]
    print(f"Veri hazir: {len(train_items)} egitim klibi + {val_item[0]} ({time.time()-t0_all:.1f} sn)", flush=True)

    # motor30 istatistikleri
    all_m = np.concatenate([x[3].astype(np.float32) for x in train_items], axis=1)
    m_mean = all_m.mean(axis=1, keepdims=True).astype(np.float32)
    m_std = np.maximum(all_m.std(axis=1, keepdims=True), 1e-4).astype(np.float32)

    val_fp = [p for p in npz_files if "1064" in os.path.basename(p)][0]
    vd = np.load(val_fp)
    val_real_wav = vd["real_int16"].astype(np.float32) / 32768.0
    dur_s = len(val_real_wav) / float(SR)

    _, val_rmel, val_vmel, val_m30_100, val_f0, val_vp, val_rms = val_item
    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    # ---- FAZ 1: Dogrudan Whisper-Mel80 Vekil VTL Egitimi ----
    print(f"\n=== FAZ 1: DOGRUDAN WHISPER-MEL80 VEKIL VTL ({args.surr_epochs} ep) ===", flush=True)
    ds_s = WhisperSurrogateDataset(train_items, m_mean, m_std, seg_frames=160)
    dl_s = DataLoader(ds_s, batch_size=64, shuffle=True, drop_last=True, num_workers=0)

    surr = VTLSurrogateNet(in_dim=30, out_dim=NMELS_W, dim=384, n_layers=8).to(device)
    surr_ema = copy.deepcopy(surr).eval()
    opt_s = torch.optim.AdamW(surr.parameters(), lr=6e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=args.surr_epochs, eta_min=3e-5)
    scaler_s = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    t_val_m_n = torch.from_numpy(((val_m30_100.astype(np.float32) - m_mean) / m_std)).unsqueeze(0).to(device)
    t_val_vmel = torch.from_numpy(val_vmel.astype(np.float32)).unsqueeze(0).to(device)

    best_surr_l1 = 999.0
    best_surr_state = None
    t_s0 = time.time()
    for ep in range(1, args.surr_epochs + 1):
        surr.train()
        ep_l = 0.0
        nb = 0
        for m_n, vm_t in dl_s:
            m_n, vm_t = m_n.to(device), vm_t.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                pred = surr(m_n)
                loss = F.l1_loss(pred, vm_t) + 0.30 * F.l1_loss(pred[..., 1:] - pred[..., :-1], vm_t[..., 1:] - vm_t[..., :-1])
            opt_s.zero_grad(set_to_none=True)
            scaler_s.scale(loss).backward()
            scaler_s.unscale_(opt_s)
            torch.nn.utils.clip_grad_norm_(surr.parameters(), 1.0)
            scaler_s.step(opt_s)
            scaler_s.update()
            update_ema(surr_ema, surr, decay=0.995)
            ep_l += float(loss.item())
            nb += 1
        sched_s.step()
        if ep == 1 or ep % 40 == 0 or ep == args.surr_epochs:
            surr_ema.eval()
            with torch.inference_mode():
                vl = float(F.l1_loss(surr_ema(t_val_m_n), t_val_vmel).item())
            if vl < best_surr_l1:
                best_surr_l1 = vl
                best_surr_state = {k: v.detach().cpu() for k, v in surr_ema.state_dict().items()}
            print(f"SurrW80 Ep {ep:3d}/{args.surr_epochs} | Tr {ep_l/max(1,nb):.4f} | Val WMel80 L1 {vl:.4f} | {(time.time()-t_s0)/60.0:.1f} dk", flush=True)

    surr_ema.load_state_dict({k: v.to(device) for k, v in best_surr_state.items()})
    surr_ema.eval()
    for p in surr_ema.parameters():
        p.requires_grad_(False)

    torch.save({
        "model": best_surr_state,
        "m_mean": m_mean, "m_std": m_std,
        "best_val_wmel_l1": round(best_surr_l1, 4),
    }, os.path.join(args.out_dir, "vtl_surrogate_whisper80.pt"))

    # ---- FAZ 2: Dondurulmus Whisper-small Encoder ile TurkishTensorTractNet v2 ----
    print(f"\n=== FAZ 2: WHISPER-SMALL ANLASILIRLIK KAYIPLI TURKISH TENSORTRACT v2 ({args.inv_epochs} ep) ===", flush=True)
    w_enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(device).eval()
    for p in w_enc.parameters():
        p.requires_grad_(False)

    ds_i = WhisperInverseDataset(train_items, m_mean, m_std, seg_frames=160)
    dl_i = DataLoader(ds_i, batch_size=48, shuffle=True, drop_last=True, num_workers=0)

    inv_net = TurkishTensorTractNet(in_dim=83, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).to(device)
    inv_ema = copy.deepcopy(inv_net).eval()
    n_params = sum(p.numel() for p in inv_net.parameters()) / 1e6
    print(f"TurkishTensorTractNet v2: {n_params:.2f}M param | seg=160 (1.60s) | Whisper-small encoder donduruldu", flush=True)

    opt_i = torch.optim.AdamW(inv_net.parameters(), lr=4e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=args.inv_epochs, eta_min=2e-5)
    scaler_i = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # Asimetrik anti-vizilti capasi: ses yolu serbest (0.08), F0 serbest (0.0), PR esnek (0.20), ikincil girtlak dogal capali (0.45)
    anc_w = torch.full((1, 30, 1), 0.08, dtype=torch.float32, device=device)
    anc_w[:, 19, :] = 0.0
    anc_w[:, 20, :] = 0.20
    anc_w[:, 21:, :] = 0.45

    v_rmel_f32 = val_rmel.astype(np.float32)
    v_f0_f32 = val_f0.astype(np.float32)
    v_vp_f32 = val_vp.astype(np.float32)
    v_rms_f32 = val_rms.astype(np.float32)
    v_feat_np = np.concatenate([
        v_rmel_f32,
        ((v_f0_f32 - 130.0) / 50.0)[None, :],
        v_vp_f32[None, :],
        ((np.log(v_rms_f32 + 1e-4) + 4.5) / 2.0)[None, :],
    ], axis=0).astype(np.float32)
    t_val_feat = torch.from_numpy(v_feat_np).unsqueeze(0).to(device)
    t_val_rmel = torch.from_numpy(v_rmel_f32).unsqueeze(0).to(device)
    # Validation Whisper hedef temsilleri (cift uzunluk)
    Tv_even = (t_val_rmel.shape[-1] // 2) * 2
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        val_real_wfeats = whisper_encoder_features(w_enc, t_val_rmel[..., :Tv_even])

    val_hist_ep, val_hist_wh = [], []
    best_val_wh = 999.0
    best_inv_state = None
    t_i0 = time.time()

    for ep in range(1, args.inv_epochs + 1):
        inv_net.train()
        ep_wh, ep_mel = 0.0, 0.0
        nb = 0
        for feat, rmel_tgt, tt2_n, f0_tgt, vp_tgt, rms_tgt in dl_i:
            feat = feat.to(device)
            rmel_tgt = rmel_tgt.to(device)
            tt2_n = tt2_n.to(device)
            f0_tgt = f0_tgt.to(device)
            vp_tgt = vp_tgt.to(device)
            rms_tgt = rms_tgt.to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                m_norm_raw = inv_net(feat)
                m_phys = torch.clamp(m_norm_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                m_norm = (m_phys - t_m_mean) / t_m_std

                pred_wmel = surr_ema(m_norm)

                # 1) Whisper-small Encoder Turkce Fonem/Anlasilirlik Kaybi (katman 4, 8, 12)
                with torch.no_grad():
                    real_wfeats = whisper_encoder_features(w_enc, rmel_tgt)
                pred_wfeats = whisper_encoder_features(w_enc, pred_wmel)
                loss_wh = 0.0
                for pf, rf in zip(pred_wfeats, real_wfeats):
                    l1_f = F.l1_loss(pf, rf)
                    cos_f = 1.0 - F.cosine_similarity(pf, rf, dim=-1).mean()
                    loss_wh = loss_wh + 0.5 * l1_f + 1.2 * cos_f
                loss_wh = loss_wh / len(pred_wfeats)

                # 2) Konusma agirlikli Whisper-Mel80 + zamansal turev
                speech_w = torch.where(rms_tgt >= 0.012, 1.0, 0.25).unsqueeze(1)
                loss_mel = (torch.abs(pred_wmel - rmel_tgt) * speech_w).mean()
                loss_dmel = 0.30 * F.l1_loss(pred_wmel[..., 1:] - pred_wmel[..., :-1], rmel_tgt[..., 1:] - rmel_tgt[..., :-1])

                # 3) Temiz F0 (60-260 Hz) ve nazik sessizlik PR kapisi
                f0_pred = m_phys[:, 19, :]
                v_mask = (vp_tgt > 0.35).float()
                loss_f0 = 2.0 * (torch.abs(f0_pred - f0_tgt) / 50.0 * v_mask).sum() / (v_mask.sum() + 1e-4)

                sil_mask = torch.clamp((0.012 - rms_tgt) / 0.006, 0.0, 1.0)
                pr_pred = m_phys[:, 20, :]
                pr_scale = float(g_hi[1] - g_lo[1]) + 1e-4
                loss_sil = 1.2 * ((pr_pred - float(g_lo[1])) / pr_scale * sil_mask).pow(2).mean()

                # 4) Fiziksel yumusaklik + anti-vizilti asimetrik girtlak capasi
                vel = m_norm[..., 1:] - m_norm[..., :-1]
                acc = vel[..., 1:] - vel[..., :-1]
                loss_smooth = 0.15 * vel.pow(2).mean() + 0.35 * acc.pow(2).mean()
                loss_anc = ((m_norm - tt2_n).pow(2) * anc_w).mean()

                loss = 1.5 * loss_wh + loss_mel + loss_dmel + loss_f0 + loss_sil + loss_smooth + loss_anc

            opt_i.zero_grad(set_to_none=True)
            scaler_i.scale(loss).backward()
            scaler_i.unscale_(opt_i)
            torch.nn.utils.clip_grad_norm_(inv_net.parameters(), 1.0)
            scaler_i.step(opt_i)
            scaler_i.update()
            update_ema(inv_ema, inv_net, decay=0.995)
            ep_wh += float(loss_wh.item())
            ep_mel += float(loss_mel.item())
            nb += 1
        sched_i.step()

        if ep == 1 or ep % 25 == 0 or ep == args.inv_epochs:
            inv_ema.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                vm_n = inv_ema(t_val_feat)
                vm_p = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                vm_n2 = (vm_p - t_m_mean) / t_m_std
                vp_wmel = surr_ema(vm_n2)
                vp_wfeats = whisper_encoder_features(w_enc, vp_wmel[..., :Tv_even])
                v_wh = sum(0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean()) for pf, rf in zip(vp_wfeats, val_real_wfeats)) / len(vp_wfeats)
                v_ml = float(F.l1_loss(vp_wmel, t_val_rmel).item())
                v_tot = float(v_wh.item()) + v_ml
            val_hist_ep.append(ep)
            val_hist_wh.append(v_tot)
            if v_tot < best_val_wh:
                best_val_wh = v_tot
                best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
            print(f"TR-TT v2 Ep {ep:3d}/{args.inv_epochs} | TrWh {ep_wh/max(1,nb):.4f} | TrMel {ep_mel/max(1,nb):.4f} | Val(Wh+Mel) {v_tot:.4f} | {(time.time()-t_i0)/60.0:.1f} dk", flush=True)

    inv_ema.load_state_dict({k: v.to(device) for k, v in best_inv_state.items()})
    inv_ema.eval()

    torch.save({
        "model": best_inv_state,
        "m_mean": m_mean, "m_std": m_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_whisper_loss": round(best_val_wh, 4),
    }, os.path.join(args.out_dir, "turkish_tensortract_v2_whisper.pt"))

    t_inf0 = time.time()
    with torch.inference_mode():
        vm_n = inv_ema(t_val_feat)
        m_W1 = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30).squeeze(0).cpu().numpy().T  # [T_w, 30]
    inf_ms = round((time.time() - t_inf0) * 1000.0, 1)
    print(f"Turkce TensorTract v2 (Whisper) tek klip cikis suresi: {inf_ms} ms!", flush=True)

    m_W2 = m_W1.copy()
    m_W2[:, 19] = np.clip(v_f0_f32, g_lo[0], g_hi[0])

    np.savez_compressed(
        os.path.join(args.out_dir, "eval_inputs_v2.npz"),
        val_real_wav=val_real_wav,
        m_W1=m_W1, m_W2=m_W2,
        t_lo=t_lo, t_hi=t_hi, g_lo=g_lo, g_hi=g_hi,
        m_std=m_std, sr_vtl=np.array([sr_vtl], dtype=np.float32),
        dur_s=np.array([dur_s], dtype=np.float32),
        val_hist_ep=np.array(val_hist_ep, dtype=np.int32),
        val_hist_wh=np.array(val_hist_wh, dtype=np.float32),
        best_val_surr=np.array([best_surr_l1], dtype=np.float32),
        best_val_wh=np.array([best_val_wh], dtype=np.float32),
        n_params=np.array([n_params], dtype=np.float32),
        inf_ms=np.array([inf_ms], dtype=np.float32),
        elapsed_tr_min=np.array([(time.time() - t0_all) / 60.0], dtype=np.float32),
    )

    if args.train_only:
        print("TRAIN_ONLY (v2 Whisper) tamamlandi, temiz surecte degerlendirme + CER/WER tablosuna geciliyor.", flush=True)
        return

    run_eval_only(args)


if __name__ == "__main__":
    main()
