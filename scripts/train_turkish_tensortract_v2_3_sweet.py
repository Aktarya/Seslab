#!/usr/bin/env python3
"""
Seslab Adim 2f-v2.3: Tatli Nokta (Hafifletilmis Mel80 -> VUV Hakemi + Guclu Whisper/Mel Korumasi)
- Hazir dondurulmus Mel80ToVUVNet hakemini (Drive'dan, %94.8 VTL dogrulugu) yukler.
- v2.1 agirliklarindan (CER %1.1, Mel100 0.888) dusuk lr (1e-4) ile warm-start yapar.
- VUV cezasini ~5x yumusatir (0.22*BCE + 0.35*oran), Whisper (1.8x) + Mel (1.2x) + yumusaklik
  agirliklarini guclendirerek CER ~%1-2 + dusuk sesli kare + yuksek kontrast tatli noktasini arar.
- Eval: W7_v2_3_sweet ve W8_v2_3_f0lock vs A_raw, W3_v2_1, W5_v2_2_vuv (whisper-medium).
"""

import argparse
import copy
import datetime
import faulthandler
import json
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, N_MELS, download_dataset, write_wav_24k
from train_vtl_surrogate_opt import VTLSurrogateNet, load_wav_24k, update_ema
from test_vtl_opt_smooth import param_jitter_score
from train_vtl_surrogate_dagger import synth_vtl_geometric_rms, envelope_warble_metrics
from train_turkish_tensortract_v1 import TurkishTensorTractNet, silence_contrast_db, evaluate_wav_safe
from train_turkish_tensortract_v2_whisper import (
    SR_W,
    NMELS_W,
    whisper_encoder_features,
    compute_cer_wer,
)
from train_turkish_tensortract_v2_2_vuv import (
    _init_vuv_worker,
    _prep_worker_vuv,
    Mel80ToVUVNet,
    VUVInverseDataset,
)


def run_eval_only(args):
    import vocaltractlab_cython as vtl
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    t0_ev = time.time()
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    ev = np.load(os.path.join(args.out_dir, "eval_inputs_v2_3.npz"))
    val_real_wav = ev["val_real_wav"].astype(np.float32)
    m_W7 = ev["m_W7"].astype(np.float32)
    m_W8 = ev["m_W8"].astype(np.float32)
    t_lo, t_hi, g_lo, g_hi = ev["t_lo"], ev["t_hi"], ev["g_lo"], ev["g_hi"]
    m_std = ev["m_std"]
    sr_vtl = float(ev["sr_vtl"][0])
    dur_s = float(ev["dur_s"][0])
    vuv_acc = float(ev["vuv_acc"][0])
    best_val_wh = float(ev["best_val_wh"][0])
    inf_ms = float(ev["inf_ms"][0])
    elapsed_tr_min = float(ev["elapsed_tr_min"][0])

    work_vtl = os.path.join(args.data_dir, "vtl_inv_eval_v23")
    os.makedirs(work_vtl, exist_ok=True)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

    w_map = {"Orijinal": val_real_wav}
    results = {}
    for key, m_arr in [("W7_v2_3_sweet", m_W7), ("W8_v2_3_f0lock", m_W8)]:
        w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        w_map[key] = w
        rep = evaluate_wav_safe(val_real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        rep.update(envelope_warble_metrics(w))
        rep.update(silence_contrast_db(val_real_wav, w))
        results[key] = rep
        print(
            f"  [{key:20s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']:.3f} ({rep['f0_med_err_hz']:.2f} Hz) | Voiced={rep['gen_voiced']}/{rep['real_voiced']} | "
            f"Kontrast={rep['contrast_db']:.1f} dB ({rep['silence_db']:.1f} dB) | Warble={rep['warble_8_25hz_pct']:.1f}% | "
            f"Jitter={rep['param_jitter']:.4f}",
            flush=True,
        )

    if args.baseline_dir and os.path.isdir(args.baseline_dir):
        for bkey, bfn in [
            ("A_raw", "vtl_A_raw.wav"),
            ("W3_v2_1", "vtl_W3_v2_1_clean_sil.wav"),
            ("W5_v2_2_vuv", "vtl_W5_v2_2_vuv.wav"),
        ]:
            bp = os.path.join(args.baseline_dir, bfn)
            if os.path.isfile(bp):
                bw = load_wav_24k(bp)
                w_map[bkey] = bw
                brep = evaluate_wav_safe(val_real_wav, bw, mel_basis)
                brep.update(envelope_warble_metrics(bw))
                brep.update(silence_contrast_db(val_real_wav, bw))
                results[bkey] = brep

    # ---- WHISPER-MEDIUM TURKCE CER / WER KIYASLAMASI ----
    print("\n=== OPENAI/WHISPER-MEDIUM TURKCE CER & WER KIYASLAMA (A_raw vs W3 v2.1 vs W5 v2.2 vs W7/W8 v2.3) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_gen = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    def transcribe_tr(wav24):
        w16 = librosa.resample(wav24.astype(np.float32), orig_sr=SR, target_sr=SR_W)
        inp = proc(w16, sampling_rate=SR_W, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_gen.generate(inp, language="tr", task="transcribe", max_new_tokens=128)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ref_text = transcribe_tr(val_real_wav)
    print(f"  [REFERANS (Orijinal)] {ref_text}", flush=True)

    cer_table = {}
    eval_order = ["A_raw", "W3_v2_1", "W5_v2_2_vuv", "W7_v2_3_sweet", "W8_v2_3_f0lock"]
    for k in eval_order:
        if k not in w_map:
            continue
        hyp = transcribe_tr(w_map[k])
        cer, wer = compute_cer_wer(ref_text, hyp)
        cer_table[k] = {"cer_pct": cer, "wer_pct": wer, "transcript": hyp}
        if k in results:
            results[k]["cer_pct"] = cer
            results[k]["wer_pct"] = wer
            results[k]["transcript"] = hyp
        vc = results[k]["gen_voiced"] if k in results else 0
        cdb = results[k]["contrast_db"] if k in results else 0.0
        m1 = results[k]["mel100_l1"] if k in results else 0.0
        print(
            f"  [{k:20s}] CER={cer:5.1f}% | WER={wer:5.1f}% | Mel100={m1:.3f} | "
            f"Voiced={vc}/759 | Kontrast={cdb:.1f} dB | Metin: {hyp}",
            flush=True,
        )

    # Grafik (3 panel: Sesli Kare, CER vs Kontrast, Mel100)
    plot_keys = [k for k in eval_order if k in results]
    labels_map = {
        "A_raw": "Ham TT2",
        "W3_v2_1": "v2.1\n(W3)",
        "W5_v2_2_vuv": "v2.2 Sert\n(W5)",
        "W7_v2_3_sweet": "v2.3 Tatli\n(W7)",
        "W8_v2_3_f0lock": "v2.3+F0\n(W8)",
    }
    labels = [labels_map.get(k, k) for k in plot_keys]
    voiced_vals = [results[k]["gen_voiced"] for k in plot_keys]
    cer_vals = [cer_table[k]["cer_pct"] for k in plot_keys]
    con_vals = [results[k]["contrast_db"] for k in plot_keys]
    mel_vals = [results[k]["mel100_l1"] for k in plot_keys]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    x = np.arange(len(plot_keys))
    cols = ["#64748b", "#3b82f6", "#f59e0b", "#16a34a", "#0d9488"][:len(plot_keys)]

    b1 = axes[0].bar(x, voiced_vals, color=cols, width=0.58)
    axes[0].axhline(759, color="#dc2626", linestyle="--", lw=1.8, label="Gercek Hedef (759)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Sesli Kare Sayisi")
    axes[0].set_title("Sesli Kare (Gercek: 759)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, v in zip(b1, voiced_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 18, f"{v}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    w_bar = 0.36
    b2a = axes[1].bar(x - w_bar / 2, cer_vals, width=w_bar, color="#2563eb", label="CER % (Dusuk Iyi)")
    b2b = axes[1].bar(x + w_bar / 2, con_vals, width=w_bar, color="#16a34a", label="Kontrast dB (Yuksek Iyi)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_title("CER % vs Sessizlik Kontrasti (dB)")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, v in zip(b2a, cer_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    for bar, v in zip(b2b, con_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)

    b3 = axes[2].bar(x, mel_vals, color=cols, width=0.58)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=9)
    axes[2].set_ylabel("Mel100 L1 (Dusuk Iyi)")
    axes[2].set_title("Spektral Kalite (Mel100 L1)")
    axes[2].grid(axis="y", alpha=0.3)
    for bar, v in zip(b3, mel_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "turkish_tensortract_v2_3_sweet_grafik.png"), dpi=140)
    plt.close()

    total_min = round(elapsed_tr_min + (time.time() - t0_ev) / 60.0, 2)
    summary = {
        "version": "Step 2f-v2.3: Sweet-Spot Gentle VUV Judge (0.22x BCE + 0.35x ratio) + Strong Whisper/Mel",
        "vuv_judge_val_acc_pct": round(vuv_acc, 2),
        "inference_ms_14s_clip": inf_ms,
        "best_val_whisper_loss": round(best_val_wh, 4),
        "reference_transcript_tr": ref_text,
        "cer_wer_table": cer_table,
        "results": results,
        "elapsed_min": total_min,
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "turkish_tensortract_v2_3_sweet_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default=os.path.join(os.path.dirname(SCRIPT_DIR), "results", "antalia_opt.speaker"))
    parser.add_argument("--surr-ckpt", default="/content/vtl_surrogate_whisper80.pt")
    parser.add_argument("--init-inv-ckpt", default="/content/turkish_tensortract_v2_1_clean_sil.pt")
    parser.add_argument("--vuv-ckpt", default="/content/mel80_vuv_judge.pt")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_v23")
    parser.add_argument("--baseline-dir", default="/content/baseline_wavs")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    if args.eval_only:
        run_eval_only(args)
        return

    from transformers import WhisperFeatureExtractor, WhisperModel
    import vocaltractlab_cython as vtl

    t0_all = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Step 2f-v2.3 Tatli Nokta VUV + Whisper | lr={args.lr} | ep={args.epochs}", flush=True)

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

    # Vekil VTL yukle (v2.2 ile birebir ayni mimari)
    s_ckpt = torch.load(args.surr_ckpt, map_location=device, weights_only=False)
    m_mean, m_std = s_ckpt["m_mean"], s_ckpt["m_std"]
    surr_ema = VTLSurrogateNet(in_dim=30, out_dim=NMELS_W, dim=384, n_layers=8).to(device)
    surr_ema.load_state_dict(s_ckpt["model"])
    surr_ema.eval()
    for p in surr_ema.parameters():
        p.requires_grad_(False)

    # Hazir Mel80 -> VUV Hakemini yukle ve dondur
    v_ckpt = torch.load(args.vuv_ckpt, map_location=device, weights_only=False)
    vuv_net = Mel80ToVUVNet(in_dim=NMELS_W, dim=128).to(device)
    vuv_net.load_state_dict(v_ckpt["model"])
    vuv_net.eval()
    for p in vuv_net.parameters():
        p.requires_grad_(False)
    vuv_acc = float(v_ckpt.get("val_acc_pct", 92.47))
    print(f"Hazir Mel80->VUV hakemi yuklendi ve donduruldu (Val Acc={vuv_acc:.2f}%).", flush=True)

    # v2.1'den warm-start (v2.2 ile birebir ayni mimari)
    inv_ckpt = torch.load(args.init_inv_ckpt, map_location=device, weights_only=False)
    inv_net = TurkishTensorTractNet(in_dim=83, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).to(device)
    inv_net.load_state_dict(inv_ckpt["model"])
    inv_ema = copy.deepcopy(inv_net).eval()
    print(f"v2.1 warm-start agirliklari yuklendi: {args.init_inv_ckpt}", flush=True)

    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    if mel_filters.shape[0] != NMELS_W:
        mel_filters = mel_filters.T.copy()

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    n_workers = min(10, os.cpu_count() or 4)
    print(f"{len(npz_files)} klip Whisper-Mel80 + pyworld VUV olarak {n_workers} cekirdekte hazirlaniyor...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_vuv_worker, initargs=(mel_filters,)) as pool:
        raw_items = pool.map(_prep_worker_vuv, npz_files)
    items = [x for x in raw_items if x is not None]
    print(f"Hazir klip: {len(items)} ({time.time() - t0_all:.1f} sn)", flush=True)

    val_idx = next((i for i, x in enumerate(items) if "1064" in x[0]), len(items) - 1)
    train_items = [x for i, x in enumerate(items) if i != val_idx]
    val_name, val_rmel, val_vmel, val_m30, val_f0, val_vp, val_rms, val_rvuv, val_vvuv = items[val_idx]

    val_fp = [p for p in npz_files if "1064" in os.path.basename(p)][0]
    vd = np.load(val_fp)
    val_real_wav = vd["real_int16"].astype(np.float32) / 32768.0
    dur_s = len(val_real_wav) / float(SR)

    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    w_enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(device).eval()
    for p in w_enc.parameters():
        p.requires_grad_(False)

    ds_i = VUVInverseDataset(train_items, m_mean, m_std, seg_frames=160)
    dl_i = DataLoader(ds_i, batch_size=48, shuffle=True, drop_last=True, num_workers=0)

    opt_i = torch.optim.AdamW(inv_net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=args.epochs, eta_min=1e-5)
    scaler_i = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # PR (20), XB (21), XT (22) hafif esnek; ikincil girtlak (23..29) dogal capali
    anc_w = torch.full((1, 30, 1), 0.08, dtype=torch.float32, device=device)
    anc_w[:, 19, :] = 0.0
    anc_w[:, 20, :] = 0.12
    anc_w[:, 21, :] = 0.18
    anc_w[:, 22, :] = 0.22
    anc_w[:, 23:, :] = 0.45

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
    tv_rv = torch.from_numpy(val_rvuv.astype(np.float32)).unsqueeze(0).to(device)
    Tv_even = (t_val_rmel.shape[-1] // 2) * 2
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        val_real_wfeats = whisper_encoder_features(w_enc, t_val_rmel[..., :Tv_even])

    real_vuv_ratio = float(tv_rv.mean().item() * 100.0)
    best_val_score = 999.0
    best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
    t_i0 = time.time()
    pr_lo = float(g_lo[1])
    pr_scale = float(g_hi[1] - g_lo[1]) + 1e-4

    print(f"\n=== TR-TT v2.3 TATLI NOKTA EGITIMI ({args.epochs} ep, VUV ~5x yumusatilmis) ===", flush=True)
    for ep in range(1, args.epochs + 1):
        inv_net.train()
        ep_wh, ep_vuv, ep_ml = 0.0, 0.0, 0.0
        nb = 0
        for feat, rmel_tgt, tt2_n, f0_tgt, vp_tgt, rms_tgt, vuv_tgt in dl_i:
            feat = feat.to(device)
            rmel_tgt = rmel_tgt.to(device)
            tt2_n = tt2_n.to(device)
            f0_tgt = f0_tgt.to(device)
            vp_tgt = vp_tgt.to(device)
            rms_tgt = rms_tgt.to(device)
            vuv_tgt = vuv_tgt.to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                m_norm_raw = inv_net(feat)
                m_phys = torch.clamp(m_norm_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                m_norm = (m_phys - t_m_mean) / t_m_std

                pred_wmel = surr_ema(m_norm)

                # 1) Guclu Whisper-small Encoder Anlasilirlik Kaybi (CER %1-2 koruyucu)
                with torch.no_grad():
                    real_wfeats = whisper_encoder_features(w_enc, rmel_tgt)
                pred_wfeats = whisper_encoder_features(w_enc, pred_wmel)
                loss_wh = 0.0
                for pf, rf in zip(pred_wfeats, real_wfeats):
                    loss_wh = loss_wh + 0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean())
                loss_wh = loss_wh / len(pred_wfeats)

                # 2) ~5x Yumusatilmis Mel80 -> VUV Hakem Kaybi (unsuz sinirlarini kesmeden ugultuyu temizle)
                vuv_logits = vuv_net(pred_wmel)
                vuv_w = torch.where(vuv_tgt < 0.5, 1.35, 1.0)
                loss_vuv_bce = (F.binary_cross_entropy_with_logits(vuv_logits, vuv_tgt, reduction="none") * vuv_w).mean()
                vuv_prob = torch.sigmoid(vuv_logits)
                loss_vuv_cnt = torch.abs(vuv_prob.mean() - vuv_tgt.mean())
                loss_vuv = 0.22 * loss_vuv_bce + 0.35 * loss_vuv_cnt

                # 3) Guclu Whisper-Mel80 + zamansal turev (Mel100 kazanclarini koru)
                speech_w = torch.where(rms_tgt >= 0.014, 1.0, 0.60).unsqueeze(1)
                loss_mel = 1.20 * (torch.abs(pred_wmel - rmel_tgt) * speech_w).mean()
                loss_dmel = 0.35 * F.l1_loss(pred_wmel[..., 1:] - pred_wmel[..., :-1], rmel_tgt[..., 1:] - rmel_tgt[..., :-1])

                # 4) Temiz F0 + duraklama PR kapisi + guclu yumusaklik (Jitter koruyucu) + capa
                f0_pred = m_phys[:, 19, :]
                v_mask = (vp_tgt > 0.35).float()
                loss_f0 = 2.0 * (torch.abs(f0_pred - f0_tgt) / 50.0 * v_mask).sum() / (v_mask.sum() + 1e-4)

                sil_mask = torch.clamp((0.015 - rms_tgt) / 0.007, 0.0, 1.0)
                pr_pred = m_phys[:, 20, :]
                loss_sil = 2.0 * ((pr_pred - pr_lo) / pr_scale * sil_mask).pow(2).mean()

                vel = m_norm[..., 1:] - m_norm[..., :-1]
                acc = vel[..., 1:] - vel[..., :-1]
                loss_smooth = 0.20 * vel.pow(2).mean() + 0.45 * acc.pow(2).mean()
                loss_anc = ((m_norm - tt2_n).pow(2) * anc_w).mean()

                loss = 1.8 * loss_wh + loss_vuv + loss_mel + loss_dmel + loss_f0 + loss_sil + loss_smooth + loss_anc

            opt_i.zero_grad(set_to_none=True)
            scaler_i.scale(loss).backward()
            scaler_i.unscale_(opt_i)
            torch.nn.utils.clip_grad_norm_(inv_net.parameters(), 1.0)
            scaler_i.step(opt_i)
            scaler_i.update()
            update_ema(inv_ema, inv_net, decay=0.995)
            ep_wh += float(loss_wh.item())
            ep_vuv += float(loss_vuv.item())
            ep_ml += float(loss_mel.item())
            nb += 1
        sched_i.step()

        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            inv_ema.eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                vm_n = inv_ema(t_val_feat)
                vm_p = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                vm_n2 = (vm_p - t_m_mean) / t_m_std
                vp_wmel = surr_ema(vm_n2)
                vp_wfeats = whisper_encoder_features(w_enc, vp_wmel[..., :Tv_even])
                v_wh = sum(0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean()) for pf, rf in zip(vp_wfeats, val_real_wfeats)) / len(vp_wfeats)
                v_ml = float(F.l1_loss(vp_wmel, t_val_rmel).item())
                pred_vuv_ratio = float((torch.sigmoid(vuv_net(vp_wmel)) > 0.5).float().mean().item() * 100.0)
                v_tot = float(v_wh.item()) + v_ml
            # VUV orani hedef+8% icindeyse saf Whisper+Mel en dusuk olani sec
            vuv_excess = max(0.0, pred_vuv_ratio - (real_vuv_ratio + 8.0))
            score = v_tot + 0.002 * vuv_excess
            if ep > 1 and score < best_val_score:
                best_val_score = score
                best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
            print(
                f"TR-TT v2.3 Ep {ep:3d}/{args.epochs} | TrWh {ep_wh/max(1,nb):.4f} | TrVUV {ep_vuv/max(1,nb):.4f} | "
                f"TrMel {ep_ml/max(1,nb):.4f} | Val(Wh+Mel) {v_tot:.4f} | "
                f"VUV% Pred={pred_vuv_ratio:.1f}% (Gercek={real_vuv_ratio:.1f}%) | {(time.time()-t_i0)/60.0:.1f} dk",
                flush=True,
            )

    inv_ema.load_state_dict({k: v.to(device) for k, v in best_inv_state.items()})
    inv_ema.eval()

    torch.save({
        "model": best_inv_state,
        "m_mean": m_mean, "m_std": m_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_whisper_loss": round(best_val_score, 4),
    }, os.path.join(args.out_dir, "turkish_tensortract_v2_3_sweet.pt"))

    t_inf0 = time.time()
    with torch.inference_mode():
        vm_n = inv_ema(t_val_feat)
        m_W7 = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30).squeeze(0).cpu().numpy().T
    inf_ms = round((time.time() - t_inf0) * 1000.0, 1)
    print(f"Turkce TensorTract v2.3 (Tatli Nokta) tek klip cikis suresi: {inf_ms} ms!", flush=True)

    m_W8 = m_W7.copy()
    m_W8[:, 19] = np.clip(v_f0_f32, g_lo[0], g_hi[0])

    np.savez_compressed(
        os.path.join(args.out_dir, "eval_inputs_v2_3.npz"),
        val_real_wav=val_real_wav,
        m_W7=m_W7, m_W8=m_W8,
        t_lo=t_lo, t_hi=t_hi, g_lo=g_lo, g_hi=g_hi,
        m_std=m_std, sr_vtl=np.array([sr_vtl], dtype=np.float32),
        dur_s=np.array([dur_s], dtype=np.float32),
        vuv_acc=np.array([vuv_acc], dtype=np.float32),
        best_val_wh=np.array([best_val_score], dtype=np.float32),
        inf_ms=np.array([inf_ms], dtype=np.float32),
        elapsed_tr_min=np.array([(time.time() - t0_all) / 60.0], dtype=np.float32),
    )

    if args.train_only:
        print("TRAIN_ONLY (v2.3 Tatli Nokta) tamamlandi, temiz surecte degerlendirmeye geciliyor.", flush=True)
        return

    run_eval_only(args)


if __name__ == "__main__":
    main()
