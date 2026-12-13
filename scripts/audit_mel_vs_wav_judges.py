#!/usr/bin/env python3
"""
Seslab 5 Saatlik Veri (602 Klip) Hakem Dogruluk Denetimi: WAV vs Mel
1) Sesli Kare (VUV):
   - WAV Referans: pyworld (dio + stonemask, 16 kHz, 10 ms)
   - Mel80 Hakem:  Mel80ToVUVNet(Whisper-Mel80)
   - Mel100 Hakem: Mel80ToVUVNet(Turevlenebilir BigVGAN-Mel100 -> Whisper-Mel80)
   (Hem gercek stüdyo WAV hem VTL v2.1 WAV icin tum 602 klipte)
2) CER / WER (openai/whisper-medium, Turkce):
   - Referans:     WAV -> HuggingFace WhisperProcessor -> Whisper-medium
   - Test 1:       Bizim Whisper-Mel80 -> Whisper-medium
   - Test 2:       BigVGAN-Mel100 -> Turevlenebilir Mel100->Mel80 -> Whisper-medium
   + Whisper Encoder gizli katman kosinus benzerligi.
"""

import os
import re
import sys
import glob
import time
import json
import math
import shutil
import tarfile
import argparse
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from scipy.optimize import nnls

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR_BV = 24000
HOP_BV = 256
N_FFT_BV = 1024
N_MELS_BV = 100

SR_W = 16000
HOP_W = 160
N_FFT_W = 400
N_MELS_W = 80


def normalize_tr(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\sçğıöşü]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def edit_distance(seq1, seq2) -> int:
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_cer_wer(ref: str, hyp: str):
    r_n = normalize_tr(ref)
    h_n = normalize_tr(hyp)
    rc, hc = list(r_n), list(h_n)
    rw, hw = r_n.split(), h_n.split()
    cd = edit_distance(rc, hc)
    wd = edit_distance(rw, hw)
    cer = cd / max(1, len(rc))
    wer = wd / max(1, len(rw))
    return cer, wer, cd, len(rc), wd, len(rw)


def download_dataset(repo: str, tag: str, data_dir: str):
    os.makedirs(data_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))
    if len(existing) >= 50:
        return existing
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    rel = json.loads(urllib.request.urlopen(
        urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-Audit"}),
        timeout=60,
    ).read().decode())
    for a in sorted([x for x in rel.get("assets", []) if x["name"].endswith(".tar.gz")], key=lambda x: x["name"]):
        dst = os.path.join(data_dir, a["name"])
        if not os.path.isfile(dst):
            with urllib.request.urlopen(
                urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-Audit"}), timeout=300
            ) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(data_dir)
    return sorted(glob.glob(os.path.join(data_dir, "**", "*.npz"), recursive=True))


class Mel80ToVUVNet(nn.Module):
    """Adim 2'de egitilen birebir Whisper-Mel80 -> VUV Hakemi."""
    def __init__(self, in_dim: int = 80, dim: int = 128):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, dim, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=5, padding=2 * d, dilation=d),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv1d(dim, dim, kernel_size=1),
            )
            for d in (1, 2, 4)
        ])
        self.head = nn.Conv1d(dim, 1, kernel_size=1)

    def forward(self, mel80: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(mel80))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(1)


def build_mel100_to_mel80_matrix() -> np.ndarray:
    """
    BigVGAN 100-band (24 kHz, n_fft=1024, 0-12 kHz, Slaney) ->
    Whisper 80-band (16 kHz, 0-8 kHz, Slaney) arasinda
    sifirdan buyuk-esit (NNLS) analitik gecis matrisi [80, 100].
    """
    import librosa
    fb_bv = librosa.filters.mel(sr=SR_BV, n_fft=N_FFT_BV, n_mels=N_MELS_BV, fmin=0.0, fmax=12000.0)  # [100, 513]
    fb_w_on_24k = librosa.filters.mel(sr=SR_BV, n_fft=N_FFT_BV, n_mels=N_MELS_W, fmin=0.0, fmax=8000.0)  # [80, 513]
    M = np.zeros((N_MELS_W, N_MELS_BV), dtype=np.float32)
    A = fb_bv.T  # [513, 100]
    for i in range(N_MELS_W):
        w, _ = nnls(A, fb_w_on_24k[i])
        M[i] = w.astype(np.float32)
    return M


def compute_bigvgan_mel100_torch(wav_24k: torch.Tensor, mel_basis_bv: torch.Tensor, hann_bv: torch.Tensor) -> torch.Tensor:
    """BigVGAN v2 ile birebir ayni 100-band log-magnitude mel [1, 100, T_bv]."""
    pad = (N_FFT_BV - HOP_BV) // 2
    y = F.pad(wav_24k.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    spec = torch.stft(y, N_FFT_BV, hop_length=HOP_BV, win_length=N_FFT_BV, window=hann_bv,
                      center=False, pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
    mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    mel = torch.matmul(mel_basis_bv, mag)
    return torch.log(torch.clamp(mel, min=1e-5))


def compute_whisper_mel80_torch(wav_16k: torch.Tensor, mel_basis_w: torch.Tensor, hann_w: torch.Tensor) -> torch.Tensor:
    """Whisper ile birebir ayni 80-band log10-normalize mel [1, 80, T_w]."""
    stft = torch.stft(wav_16k, N_FFT_W, hop_length=HOP_W, window=hann_w, return_complex=True)
    magnitudes = stft[..., :-1].abs().pow(2)
    mel_spec = torch.matmul(mel_basis_w, magnitudes)
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
    return (log_spec + 4.0) / 4.0


def mel100_to_whisper_mel80_torch(mel100: torch.Tensor, M_100_80: torch.Tensor, target_T_w: int) -> torch.Tensor:
    """
    Tam turevlenebilir BigVGAN Mel100 (ln-mag, 93.75 fps) -> Whisper Mel80 (log10-norm, 100 fps).
    mel100: [B, 100, T_bv] -> [B, 80, target_T_w]
    """
    pow100 = torch.exp(2.0 * mel100)  # magnitude -> power
    pow80 = torch.matmul(M_100_80.unsqueeze(0), pow100)  # [B, 80, T_bv]
    if pow80.shape[-1] != target_T_w:
        pow80 = F.interpolate(pow80, size=target_T_w, mode="linear", align_corners=False)
    log_spec = torch.clamp(pow80, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
    return (log_spec + 4.0) / 4.0


def _pyworld_vuv_worker(fp: str):
    import pyworld as pw
    d = np.load(fp)
    r24 = d["real_int16"].astype(np.float32) / 32768.0
    v24 = d["vtl_int16"].astype(np.float32) / 32768.0
    r16 = resample_poly(r24, 2, 3).astype(np.float32)
    v16 = resample_poly(v24, 2, 3).astype(np.float32)
    L16 = min(len(r16), len(v16))
    r16, v16 = r16[:L16], v16[:L16]
    n_fr = L16 // HOP_W

    def get_vuv(w16, n_len, apply_rms_gate: bool):
        x64 = w16[:n_len * HOP_W].astype(np.float64)
        _f0, t_ax = pw.dio(x64, SR_W, f0_floor=60.0, f0_ceil=260.0, frame_period=10.0)
        f0 = pw.stonemask(x64, _f0, t_ax, SR_W)
        if len(f0) >= n_len:
            f0 = f0[:n_len]
        else:
            f0 = np.pad(f0, (0, n_len - len(f0)), mode="edge")
        mask = ((f0 >= 60.0) & (f0 <= 260.0)).astype(np.float32)
        if apply_rms_gate:
            pad = HOP_W
            xp = np.pad(w16[:n_len * HOP_W], (pad, pad + 320), mode="reflect")
            idx = np.arange(n_len)[:, None] * HOP_W + np.arange(320)[None, :]
            rms = np.sqrt(np.mean(xp[idx] ** 2, axis=1) + 1e-10)
            mask = mask * (rms >= 0.008).astype(np.float32)
        return mask

    r_vuv = get_vuv(r16, n_fr, apply_rms_gate=True)
    v_vuv = get_vuv(v16, n_fr, apply_rms_gate=False)
    return os.path.basename(fp), r_vuv.astype(np.uint8), v_vuv.astype(np.uint8), n_fr


def vuv_stats_dict(tp, fp, tn, fn, clip_count_diffs):
    total = tp + fp + tn + fn
    acc = 100.0 * (tp + tn) / max(1, total)
    prec = 100.0 * tp / max(1, tp + fp)
    rec = 100.0 * tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
    fvr = 100.0 * fp / max(1, fp + tn)
    fnr = 100.0 * fn / max(1, fn + tp)
    gt_v = tp + fn
    pr_v = tp + fp
    ratio_pct = 100.0 * pr_v / max(1, gt_v)
    return {
        "frame_acc_pct": round(acc, 2),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "f1_pct": round(f1, 2),
        "false_voiced_rate_pct": round(fvr, 2),
        "false_unvoiced_rate_pct": round(fnr, 2),
        "wav_voiced_frames": int(gt_v),
        "mel_voiced_frames": int(pr_v),
        "voiced_ratio_pct": round(ratio_pct, 2),
        "per_clip_voiced_mae_pct": round(float(np.mean(clip_count_diffs)), 2),
        "per_clip_voiced_median_err_pct": round(float(np.median(clip_count_diffs)), 2),
    }


def pad_or_trim_whisper_mel(mel80: torch.Tensor, target_len: int = 3000) -> torch.Tensor:
    # mel80: [80, T] -> [80, 3000]
    T = mel80.shape[-1]
    if T >= target_len:
        return mel80[:, :target_len]
    return F.pad(mel80, (0, target_len - T), mode="constant", value=0.0)


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--data-dir", default="/tmp/audit_data")
    parser.add_argument("--vuv-ckpt", required=True)
    parser.add_argument("--out-dir", default="/tmp/audit_out")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-clips", type=int, default=0, help="0 = tum 602 klip")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    # 1. Veri setini indir
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    if args.max_clips > 0:
        npz_files = npz_files[:args.max_clips]
    print(f"Toplam klip sayisi: {len(npz_files)}", flush=True)

    # 2. Tum klipler icin pyworld WAV VUV referansini paralel cikar
    t_pw = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    pw_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for name, rv, vv, n_fr in ex.map(_pyworld_vuv_worker, npz_files):
            pw_map[name] = (rv, vv, n_fr)
    print(f"pyworld WAV VUV cikarimi bitti: {len(pw_map)} klip ({time.time() - t_pw:.1f} sn)", flush=True)

    # 3. Mel filtre bankalari + Mel80ToVUVNet yukle
    import librosa
    fb_bv = torch.from_numpy(librosa.filters.mel(sr=SR_BV, n_fft=N_FFT_BV, n_mels=N_MELS_BV, fmin=0.0, fmax=12000.0)).float().to(device)
    hann_bv = torch.hann_window(N_FFT_BV, device=device)
    fb_w = torch.from_numpy(librosa.filters.mel(sr=SR_W, n_fft=N_FFT_W, n_mels=N_MELS_W, fmin=0.0, fmax=8000.0)).float().to(device)
    hann_w = torch.hann_window(N_FFT_W, device=device)
    M_100_80 = torch.from_numpy(build_mel100_to_mel80_matrix()).float().to(device)

    vuv_model = Mel80ToVUVNet().to(device)
    ckpt = torch.load(args.vuv_ckpt, map_location=device, weights_only=False)
    vuv_model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    vuv_model.eval()
    print(f"Mel80ToVUVNet yuklendi (egitim val_acc={ckpt.get('val_acc_pct', '?')}%)", flush=True)

    # 4. VUV denetimi + Whisper icin 3 mel setini hazirla
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    model_id = "openai/whisper-medium"
    processor = WhisperProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    whisper = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
    whisper.eval()
    forced_ids = processor.get_decoder_prompt_ids(language="turkish", task="transcribe")
    print(f"Whisper-medium yuklendi ({dtype})", flush=True)

    # VUV sayaclari
    acc_keys = ["real_mel80", "vtl_mel80", "real_mel100_to_80", "vtl_mel100_to_80"]
    vuv_cnt = {k: [0, 0, 0, 0, []] for k in acc_keys}  # tp, fp, tn, fn, clip_diffs

    # Whisper batch tamponlari
    clip_names = []
    batch_wav_feats = []
    batch_mel80_feats = []
    batch_mel100_feats = []
    batch_n_frames = []

    txt_wav_all, txt_mel80_all, txt_mel100_all = [], [], []
    cos_m80_all, cos_m100_all = [], []
    mel80_l1_diffs, mel100_to_80_l1_diffs = [], []

    def run_whisper_batch():
        if not batch_wav_feats:
            return
        x_wav = torch.stack(batch_wav_feats, dim=0).to(device=device, dtype=dtype)
        x_m80 = torch.stack(batch_mel80_feats, dim=0).to(device=device, dtype=dtype)
        x_m100 = torch.stack(batch_mel100_feats, dim=0).to(device=device, dtype=dtype)
        with torch.no_grad():
            # Encoder cosine similarity (sadece aktif ses kareleri uzerinde)
            h_wav = whisper.model.encoder(x_wav).last_hidden_state.float()   # [B, 1500, D]
            h_m80 = whisper.model.encoder(x_m80).last_hidden_state.float()
            h_m100 = whisper.model.encoder(x_m100).last_hidden_state.float()
            for bi, nf in enumerate(batch_n_frames):
                t_enc = max(1, min(1500, nf // 2))
                c80 = F.cosine_similarity(h_wav[bi, :t_enc], h_m80[bi, :t_enc], dim=-1).mean().item()
                c100 = F.cosine_similarity(h_wav[bi, :t_enc], h_m100[bi, :t_enc], dim=-1).mean().item()
                cos_m80_all.append(c80)
                cos_m100_all.append(c100)

            gen_kw = dict(forced_decoder_ids=forced_ids, max_new_tokens=220, do_sample=False, num_beams=1)
            ids_wav = whisper.generate(input_features=x_wav, **gen_kw)
            ids_m80 = whisper.generate(input_features=x_m80, **gen_kw)
            ids_m100 = whisper.generate(input_features=x_m100, **gen_kw)

        txt_wav_all.extend(processor.batch_decode(ids_wav, skip_special_tokens=True))
        txt_mel80_all.extend(processor.batch_decode(ids_m80, skip_special_tokens=True))
        txt_mel100_all.extend(processor.batch_decode(ids_m100, skip_special_tokens=True))

        batch_wav_feats.clear()
        batch_mel80_feats.clear()
        batch_mel100_feats.clear()
        batch_n_frames.clear()

    t_loop = time.time()
    for idx, fp in enumerate(npz_files):
        name = os.path.basename(fp)
        rv_gt, vv_gt, n_fr = pw_map[name]
        d = np.load(fp)
        r24 = d["real_int16"].astype(np.float32) / 32768.0
        v24 = d["vtl_int16"].astype(np.float32) / 32768.0
        r16 = resample_poly(r24, 2, 3).astype(np.float32)
        v16 = resample_poly(v24, 2, 3).astype(np.float32)

        with torch.no_grad():
            r24_t = torch.from_numpy(r24).unsqueeze(0).to(device)
            v24_t = torch.from_numpy(v24).unsqueeze(0).to(device)
            r16_t = torch.from_numpy(r16).unsqueeze(0).to(device)
            v16_t = torch.from_numpy(v16).unsqueeze(0).to(device)

            r_m80 = compute_whisper_mel80_torch(r16_t, fb_w, hann_w)   # [1, 80, T_w]
            v_m80 = compute_whisper_mel80_torch(v16_t, fb_w, hann_w)
            r_m100 = compute_bigvgan_mel100_torch(r24_t, fb_bv, hann_bv)  # [1, 100, T_bv]
            v_m100 = compute_bigvgan_mel100_torch(v24_t, fb_bv, hann_bv)

            T_r = min(r_m80.shape[-1], len(rv_gt))
            T_v = min(v_m80.shape[-1], len(vv_gt))

            r_m100_80 = mel100_to_whisper_mel80_torch(r_m100, M_100_80, T_r)
            v_m100_80 = mel100_to_whisper_mel80_torch(v_m100, M_100_80, T_v)

            # VUV tahminleri
            def upd(key, mel_in, gt_arr, T_len):
                logits = vuv_model(mel_in[:, :, :T_len])
                pred = (torch.sigmoid(logits)[0].cpu().numpy() >= 0.5).astype(np.uint8)
                gt = gt_arr[:T_len]
                tp = int(np.sum((pred == 1) & (gt == 1)))
                fp = int(np.sum((pred == 1) & (gt == 0)))
                tn = int(np.sum((pred == 0) & (gt == 0)))
                fn = int(np.sum((pred == 0) & (gt == 1)))
                vuv_cnt[key][0] += tp
                vuv_cnt[key][1] += fp
                vuv_cnt[key][2] += tn
                vuv_cnt[key][3] += fn
                gt_c = max(1, int(gt.sum()))
                pr_c = int(pred.sum())
                vuv_cnt[key][4].append(100.0 * abs(pr_c - gt_c) / gt_c)

            upd("real_mel80", r_m80, rv_gt, T_r)
            upd("vtl_mel80", v_m80, vv_gt, T_v)
            upd("real_mel100_to_80", r_m100_80, rv_gt, T_r)
            upd("vtl_mel100_to_80", v_m100_80, vv_gt, T_v)

            # HF WhisperProcessor WAV feature (referans)
            hf_feat = processor.feature_extractor(r16, sampling_rate=SR_W, return_tensors="pt").input_features[0]  # [80, 3000]
            our_m80_pad = pad_or_trim_whisper_mel(r_m80[0, :, :T_r].cpu(), 3000)
            m100_80_pad = pad_or_trim_whisper_mel(r_m100_80[0, :, :T_r].cpu(), 3000)

            T_cmp = min(T_r, 3000)
            mel80_l1_diffs.append(float(torch.mean(torch.abs(hf_feat[:, :T_cmp] - our_m80_pad[:, :T_cmp])).item()))
            mel100_to_80_l1_diffs.append(float(torch.mean(torch.abs(hf_feat[:, :T_cmp] - m100_80_pad[:, :T_cmp])).item()))

            clip_names.append(name)
            batch_wav_feats.append(hf_feat)
            batch_mel80_feats.append(our_m80_pad)
            batch_mel100_feats.append(m100_80_pad)
            batch_n_frames.append(T_cmp)

        if len(batch_wav_feats) >= args.batch_size:
            run_whisper_batch()
        if (idx + 1) % 100 == 0 or (idx + 1) == len(npz_files):
            print(f"Ilerleme: {idx + 1}/{len(npz_files)} klip ({time.time() - t_loop:.1f} sn)", flush=True)

    run_whisper_batch()

    # 5. CER / WER istatistikleri (WAV -> Whisper referansina karsi)
    def agg_asr(refs, hyps):
        tot_cd, tot_cl, tot_wd, tot_wl = 0, 0, 0, 0
        clip_cers, exact_matches, under_2pct = [], 0, 0
        worst = []
        for nm, r, h in zip(clip_names, refs, hyps):
            cer, wer, cd, cl, wd, wl = compute_cer_wer(r, h)
            tot_cd += cd
            tot_cl += cl
            tot_wd += wd
            tot_wl += wl
            clip_cers.append(100.0 * cer)
            if normalize_tr(r) == normalize_tr(h):
                exact_matches += 1
            if cer <= 0.02:
                under_2pct += 1
            worst.append((round(100.0 * cer, 2), nm, r, h))
        worst.sort(key=lambda x: -x[0])
        return {
            "corpus_cer_pct": round(100.0 * tot_cd / max(1, tot_cl), 3),
            "corpus_wer_pct": round(100.0 * tot_wd / max(1, tot_wl), 3),
            "mean_clip_cer_pct": round(float(np.mean(clip_cers)), 3),
            "median_clip_cer_pct": round(float(np.median(clip_cers)), 3),
            "p95_clip_cer_pct": round(float(np.percentile(clip_cers, 95)), 3),
            "exact_match_clips_pct": round(100.0 * exact_matches / max(1, len(refs)), 2),
            "clips_cer_le_2pct": round(100.0 * under_2pct / max(1, len(refs)), 2),
            "total_chars": int(tot_cl),
            "total_words": int(tot_wl),
            "worst_5": [{"cer_pct": x[0], "clip": x[1], "wav_txt": x[2], "mel_txt": x[3]} for x in worst[:5]],
        }, clip_cers

    asr_m80, cers_m80 = agg_asr(txt_wav_all, txt_mel80_all)
    asr_m100, cers_m100 = agg_asr(txt_wav_all, txt_mel100_all)

    summary = {
        "n_clips": len(npz_files),
        "elapsed_sec": round(time.time() - t0, 1),
        "vuv_audit_vs_pyworld_wav": {k: vuv_stats_dict(*vuv_cnt[k]) for k in acc_keys},
        "whisper_audit_vs_wav_transcript": {
            "our_whisper_mel80": {
                **asr_m80,
                "mel_l1_vs_hf_wav_mel": round(float(np.mean(mel80_l1_diffs)), 5),
                "encoder_cosine_sim": round(float(np.mean(cos_m80_all)), 5),
            },
            "bigvgan_mel100_to_mel80": {
                **asr_m100,
                "mel_l1_vs_hf_wav_mel": round(float(np.mean(mel100_to_80_l1_diffs)), 5),
                "encoder_cosine_sim": round(float(np.mean(cos_m100_all)), 5),
            },
        },
    }

    sum_path = os.path.join(args.out_dir, "audit_mel_vs_wav_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 6. Ozet grafik
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle(f"5 Saatlik Veri ({len(npz_files)} Klip) — WAV vs Mel Hakem Dogruluk Denetimi", fontsize=13, fontweight="bold")

    # Sol: VUV Frame Accuracy & F1
    labels_v = ["Real\nMel80", "VTL\nMel80", "Real\nMel100→80", "VTL\nMel100→80"]
    accs = [summary["vuv_audit_vs_pyworld_wav"][k]["frame_acc_pct"] for k in acc_keys]
    f1s = [summary["vuv_audit_vs_pyworld_wav"][k]["f1_pct"] for k in acc_keys]
    x = np.arange(len(labels_v))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, accs, w, label="Frame Acc (%)", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, f1s, w, label="F1 (%)", color="#10b981")
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_v, fontsize=9)
    axes[0].set_title("Sesli Kare (VUV) vs pyworld WAV")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Orta: Whisper CER & WER vs WAV
    labels_w = ["Bizim Mel80\nvs WAV", "BigVGAN Mel100→80\nvs WAV"]
    cers = [asr_m80["corpus_cer_pct"], asr_m100["corpus_cer_pct"]]
    wers = [asr_m80["corpus_wer_pct"], asr_m100["corpus_wer_pct"]]
    x2 = np.arange(2)
    b3 = axes[1].bar(x2 - w / 2, cers, w, label="Korpus CER (%)", color="#f59e0b")
    b4 = axes[1].bar(x2 + w / 2, wers, w, label="Korpus WER (%)", color="#ef4444")
    axes[1].set_ylim(0, max(10.0, max(wers) * 1.25))
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels_w, fontsize=9)
    axes[1].set_title("Whisper-Medium Metin Farki (Dusuk = Iyi)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=8)

    # Sag: Klip bazli Mel100->80 CER dagilimi
    clipped = np.clip(cers_m100, 0, 20)
    axes[2].hist(clipped, bins=20, color="#6366f1", alpha=0.85, edgecolor="white")
    axes[2].set_title("BigVGAN Mel100→80 Klip CER Dagilimi")
    axes[2].set_xlabel("CER vs WAV (%, 20% ustu kirpildi)")
    axes[2].set_ylabel("Klip Sayisi")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "audit_mel_vs_wav_chart.png"), dpi=140)
    plt.close()

    print("=== DENETIM OZETI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
