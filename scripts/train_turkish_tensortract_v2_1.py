#!/usr/bin/env python3
"""
Seslab Adim 2f-v2.1: Warm-Start Ince Ayar (Kalan Epoch + Temiz Sessizlik & Otumsuz Girtlak)
- Drive'daki hazir vtl_surrogate_whisper80.pt ve turkish_tensortract_v2_whisper.pt uzerinden kaldigi yerden devam eder.
- v2.0 modeline dokunmaz; yeni modeli turkish_tensortract_v2_1_clean_sil.pt olarak ayri kaydeder.
- Whisper-small encoder anlasilirlik kaybini koruyarak:
  1) Duraklamalarda (rms < 0.014) PR -> 0 kaybini guclendirir (alt ugultuyu keser),
  2) Otumsuz unsuzlerde (vprob < 0.25) XT'ye dokunmadan sadece XB'ye cok hafif gevseme (>= 0.045) ogretir.
- Gercek VTL 2.4.2 (W3, W4) + openai/whisper-medium ile A_raw ve W1 (v2.0) karsisinda Turkce CER/WER + Kontrast kiyaslar.
"""

import argparse
import copy
import datetime
import faulthandler
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly
import torch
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
    NFFT_W,
    _init_prep_worker,
    _prep_worker_100fps,
    WhisperInverseDataset,
    whisper_encoder_features,
    compute_cer_wer,
)


def run_eval_only(args):
    import vocaltractlab_cython as vtl
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    t0_ev = time.time()
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    ev = np.load(os.path.join(args.out_dir, "eval_inputs_v2_1.npz"))
    val_real_wav = ev["val_real_wav"].astype(np.float32)
    m_W3 = ev["m_W3"].astype(np.float32)
    m_W4 = ev["m_W4"].astype(np.float32)
    t_lo, t_hi, g_lo, g_hi = ev["t_lo"], ev["t_hi"], ev["g_lo"], ev["g_hi"]
    m_std = ev["m_std"]
    sr_vtl = float(ev["sr_vtl"][0])
    dur_s = float(ev["dur_s"][0])
    val_hist_ep = ev["val_hist_ep"].tolist()
    val_hist_wh = ev["val_hist_wh"].tolist()
    best_val_wh = float(ev["best_val_wh"][0])
    inf_ms = float(ev["inf_ms"][0])
    elapsed_tr_min = float(ev["elapsed_tr_min"][0])

    work_vtl = os.path.join(args.data_dir, "vtl_inv_eval_v21")
    os.makedirs(work_vtl, exist_ok=True)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)

    w_map = {"Orijinal": val_real_wav}
    results = {}
    for key, m_arr in [("W3_v2_1_clean_sil", m_W3), ("W4_v2_1_f0lock", m_W4)]:
        w = synth_vtl_geometric_rms(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key, normalize_rms=True)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        w_map[key] = w
        rep = evaluate_wav_safe(val_real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        rep.update(envelope_warble_metrics(w))
        rep.update(silence_contrast_db(val_real_wav, w))
        results[key] = rep
        print(
            f"  [{key:22s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Voiced={rep['gen_voiced']}/{rep['real_voiced']} | "
            f"Kontrast={rep['contrast_db']} dB ({rep['silence_db']} dB) | Warble={rep['warble_8_25hz_pct']}% | Jitter={rep['param_jitter']}",
            flush=True,
        )

    if args.baseline_dir and os.path.isdir(args.baseline_dir):
        for lbl, fn in [("A_raw", "vtl_A_raw.wav"), ("W1_v2_0", "vtl_W1_whisper_trtt_v2.wav")]:
            p = os.path.join(args.baseline_dir, fn)
            if os.path.isfile(p):
                bw = load_wav_24k(p)
                w_map[lbl] = bw
                rep = evaluate_wav_safe(val_real_wav, bw, mel_basis)
                rep.update(envelope_warble_metrics(bw))
                rep.update(silence_contrast_db(val_real_wav, bw))
                results[lbl] = rep

    print("\n=== OPENAI/WHISPER-MEDIUM TURKCE CER & WER KIYASLAMA (A_raw vs W1 v2.0 vs W3/W4 v2.1) ===", flush=True)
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
    for k in ["A_raw", "W1_v2_0", "W3_v2_1_clean_sil", "W4_v2_1_f0lock"]:
        if k not in w_map:
            continue
        hyp = transcribe_tr(w_map[k])
        cer, wer = compute_cer_wer(ref_text, hyp)
        cer_table[k] = {"cer_pct": cer, "wer_pct": wer, "transcript": hyp}
        if k in results:
            results[k]["cer_pct"] = cer
            results[k]["wer_pct"] = wer
            results[k]["transcript"] = hyp
        print(f"  [{k:22s}] CER={cer:5.1f}% | WER={wer:5.1f}% | Metin: {hyp}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].plot(val_hist_ep, val_hist_wh, marker="o", color="#2563eb", lw=2, label=f"En iyi: {best_val_wh:.4f}")
    axes[0].set_title("TR-TT v2.1 Warm-Start Egitim Egrisi (Temiz Sessizlik)")
    axes[0].set_xlabel("Ek Epoch")
    axes[0].set_ylabel("Val Whisper + Mel Kaybi")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    pkeys = [k for k in ["A_raw", "W1_v2_0", "W3_v2_1_clean_sil", "W4_v2_1_f0lock"] if k in results]
    lbls = {"A_raw": "A: Ham TT2", "W1_v2_0": "W1: v2.0", "W3_v2_1_clean_sil": "W3: v2.1", "W4_v2_1_f0lock": "W4: v2.1+F0"}
    x = np.arange(len(pkeys))
    cers = [results[k].get("cer_pct", 0.0) for k in pkeys]
    ctrs = [results[k].get("contrast_db", 0.0) for k in pkeys]
    wb = 0.36
    axes[1].bar(x - wb / 2, cers, width=wb, color="#2563eb", label="Turkce CER % (Dusuk Iyi)")
    axes[1].bar(x + wb / 2, ctrs, width=wb, color="#16a34a", label="Kontrast dB (Yuksek Iyi)")
    for i, (cv, ctv) in enumerate(zip(cers, ctrs)):
        axes[1].text(i - wb / 2, cv + 0.6, f"{cv:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + wb / 2, ctv + 0.6, f"{ctv:.1f}dB", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbls[k] for k in pkeys])
    axes[1].set_title("v2.0 vs v2.1: Anlasilirlik (CER) ve Sessizlik Kontrasti")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "turkish_tensortract_v2_1_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Step 2f-v2.1: Warm-Start Clean Silence & Unvoiced Fine-Tune",
        "inference_ms_14s_clip": inf_ms,
        "best_val_whisper_loss": round(best_val_wh, 4),
        "reference_transcript_tr": ref_text,
        "cer_wer_table": cer_table,
        "results": results,
        "elapsed_min": round(elapsed_tr_min + (time.time() - t0_ev) / 60.0, 2),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "turkish_tensortract_v2_1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="/content/Seslab/results/antalia_opt.speaker")
    parser.add_argument("--surr-ckpt", default="/content/vtl_surrogate_whisper80.pt")
    parser.add_argument("--init-inv-ckpt", default="/content/turkish_tensortract_v2_whisper.pt")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_v21")
    parser.add_argument("--baseline-dir", default="/content/baseline_wavs")
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--lr", type=float, default=1.5e-4)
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

    # Hazir Whisper-Mel80 Vekil VTL'yi ve v2.0 agirliklarini yukle
    s_ckpt = torch.load(args.surr_ckpt, map_location=device, weights_only=False)
    m_mean, m_std = s_ckpt["m_mean"], s_ckpt["m_std"]

    surr_ema = VTLSurrogateNet(in_dim=30, out_dim=NMELS_W, dim=384, n_layers=8).to(device)
    surr_ema.load_state_dict(s_ckpt["model"])
    surr_ema.eval()
    for p in surr_ema.parameters():
        p.requires_grad_(False)

    inv_ckpt = torch.load(args.init_inv_ckpt, map_location=device, weights_only=False)
    inv_net = TurkishTensorTractNet(in_dim=83, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).to(device)
    inv_net.load_state_dict(inv_ckpt["model"])
    inv_ema = copy.deepcopy(inv_net).eval()
    print(f"Warm-start yuklendi: {args.init_inv_ckpt} (onceki en iyi: {inv_ckpt.get('best_val_whisper_loss')})", flush=True)

    # Whisper-small filterbank & dondurulmus encoder
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    if mel_filters.shape[0] != NMELS_W:
        mel_filters = mel_filters.T.copy()

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    n_workers = min(10, os.cpu_count() or 4)
    print(f"601 klip 100fps Whisper-Mel80 + temiz F0 olarak {n_workers} cekirdekte hazirlaniyor...", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers, initializer=_init_prep_worker, initargs=(mel_filters,)) as pool:
        prepped = [x for x in pool.map(_prep_worker_100fps, npz_files) if x is not None]

    val_item = [x for x in prepped if "1064" in x[0]][0]
    train_items = [x for x in prepped if x[0] != val_item[0]]
    print(f"Veri hazir: {len(train_items)} egitim klibi + {val_item[0]} ({time.time()-t0_all:.1f} sn)", flush=True)

    val_fp = [p for p in npz_files if "1064" in os.path.basename(p)][0]
    vd = np.load(val_fp)
    val_real_wav = vd["real_int16"].astype(np.float32) / 32768.0
    dur_s = len(val_real_wav) / float(SR)

    _, val_rmel, _, _, val_f0, val_vp, val_rms = val_item
    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    w_enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(device).eval()
    for p in w_enc.parameters():
        p.requires_grad_(False)

    ds_i = WhisperInverseDataset(train_items, m_mean, m_std, seg_frames=160)
    dl_i = DataLoader(ds_i, batch_size=48, shuffle=True, drop_last=True, num_workers=0)

    opt_i = torch.optim.AdamW(inv_net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=args.epochs, eta_min=1e-5)
    scaler_i = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    # Asimetrik anti-vizilti capasi: ses yolu serbest (0.08), F0 serbest (0.0), PR serbest (0.12), XB esnek (0.20), diger girtlak capali (0.45)
    anc_w = torch.full((1, 30, 1), 0.08, dtype=torch.float32, device=device)
    anc_w[:, 19, :] = 0.0
    anc_w[:, 20, :] = 0.12
    anc_w[:, 21, :] = 0.20
    anc_w[:, 22:, :] = 0.45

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
    Tv_even = (t_val_rmel.shape[-1] // 2) * 2
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        val_real_wfeats = whisper_encoder_features(w_enc, t_val_rmel[..., :Tv_even])

    val_hist_ep, val_hist_wh = [], []
    best_val_wh = 999.0
    best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
    t_i0 = time.time()
    pr_lo = float(g_lo[1])
    pr_scale = float(g_hi[1] - g_lo[1]) + 1e-4

    print(f"\n=== TR-TT v2.1 WARM-START INCE AYAR ({args.epochs} ep, lr={args.lr}) ===", flush=True)
    for ep in range(1, args.epochs + 1):
        inv_net.train()
        ep_wh, ep_sil = 0.0, 0.0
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

                # 1) Whisper-small Encoder Anlasilirlik Kaybi (CER koruyucu)
                with torch.no_grad():
                    real_wfeats = whisper_encoder_features(w_enc, rmel_tgt)
                pred_wfeats = whisper_encoder_features(w_enc, pred_wmel)
                loss_wh = 0.0
                for pf, rf in zip(pred_wfeats, real_wfeats):
                    loss_wh = loss_wh + 0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean())
                loss_wh = loss_wh / len(pred_wfeats)

                # 2) Sessizlikte guclendirilmis Whisper-Mel80 (0.55 agirlik) + zamansal turev
                speech_w = torch.where(rms_tgt >= 0.014, 1.0, 0.55).unsqueeze(1)
                loss_mel = (torch.abs(pred_wmel - rmel_tgt) * speech_w).mean()
                loss_dmel = 0.30 * F.l1_loss(pred_wmel[..., 1:] - pred_wmel[..., :-1], rmel_tgt[..., 1:] - rmel_tgt[..., :-1])

                # 3) Temiz F0 (60-260 Hz)
                f0_pred = m_phys[:, 19, :]
                v_mask = (vp_tgt > 0.35).float()
                loss_f0 = 2.0 * (torch.abs(f0_pred - f0_tgt) / 50.0 * v_mask).sum() / (v_mask.sum() + 1e-4)

                # 4) Guclendirilmis Duraklama Sessizligi (PR -> 0) + Nazik Otumsuz Unsuz Gevseme (sadece XB >= 0.045)
                sil_mask = torch.clamp((0.015 - rms_tgt) / 0.007, 0.0, 1.0)
                pr_pred = m_phys[:, 20, :]
                loss_sil = 3.5 * ((pr_pred - pr_lo) / pr_scale * sil_mask).pow(2).mean()

                unv_mask = (rms_tgt >= 0.014).float() * torch.clamp((0.30 - vp_tgt) / 0.25, 0.0, 1.0)
                xb_pred = m_phys[:, 21, :]
                loss_unv_xb = 1.0 * (F.relu(0.045 - xb_pred) / 0.05 * unv_mask).pow(2).mean()

                # 5) Yumusaklik + asimetrik anti-vizilti capasi
                vel = m_norm[..., 1:] - m_norm[..., :-1]
                acc = vel[..., 1:] - vel[..., :-1]
                loss_smooth = 0.15 * vel.pow(2).mean() + 0.35 * acc.pow(2).mean()
                loss_anc = ((m_norm - tt2_n).pow(2) * anc_w).mean()

                loss = 1.5 * loss_wh + loss_mel + loss_dmel + loss_f0 + loss_sil + loss_unv_xb + loss_smooth + loss_anc

            opt_i.zero_grad(set_to_none=True)
            scaler_i.scale(loss).backward()
            scaler_i.unscale_(opt_i)
            torch.nn.utils.clip_grad_norm_(inv_net.parameters(), 1.0)
            scaler_i.step(opt_i)
            scaler_i.update()
            update_ema(inv_ema, inv_net, decay=0.995)
            ep_wh += float(loss_wh.item())
            ep_sil += float(loss_sil.item())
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
                v_tot = float(v_wh.item()) + v_ml
            val_hist_ep.append(ep)
            val_hist_wh.append(v_tot)
            if v_tot < best_val_wh:
                best_val_wh = v_tot
                best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
            print(f"TR-TT v2.1 Ep {ep:3d}/{args.epochs} | TrWh {ep_wh/max(1,nb):.4f} | TrSil {ep_sil/max(1,nb):.4f} | Val(Wh+Mel) {v_tot:.4f} | {(time.time()-t_i0)/60.0:.1f} dk", flush=True)

    inv_ema.load_state_dict({k: v.to(device) for k, v in best_inv_state.items()})
    inv_ema.eval()

    torch.save({
        "model": best_inv_state,
        "m_mean": m_mean, "m_std": m_std,
        "lo_30": lo_30, "hi_30": hi_30,
        "best_val_whisper_loss": round(best_val_wh, 4),
    }, os.path.join(args.out_dir, "turkish_tensortract_v2_1_clean_sil.pt"))

    t_inf0 = time.time()
    with torch.inference_mode():
        vm_n = inv_ema(t_val_feat)
        m_W3 = torch.clamp(vm_n * t_m_std + t_m_mean, t_lo_30, t_hi_30).squeeze(0).cpu().numpy().T
    inf_ms = round((time.time() - t_inf0) * 1000.0, 1)
    print(f"Turkce TensorTract v2.1 tek klip cikis suresi: {inf_ms} ms!", flush=True)

    m_W4 = m_W3.copy()
    m_W4[:, 19] = np.clip(v_f0_f32, g_lo[0], g_hi[0])

    np.savez_compressed(
        os.path.join(args.out_dir, "eval_inputs_v2_1.npz"),
        val_real_wav=val_real_wav,
        m_W3=m_W3, m_W4=m_W4,
        t_lo=t_lo, t_hi=t_hi, g_lo=g_lo, g_hi=g_hi,
        m_std=m_std, sr_vtl=np.array([sr_vtl], dtype=np.float32),
        dur_s=np.array([dur_s], dtype=np.float32),
        val_hist_ep=np.array(val_hist_ep, dtype=np.int32),
        val_hist_wh=np.array(val_hist_wh, dtype=np.float32),
        best_val_wh=np.array([best_val_wh], dtype=np.float32),
        inf_ms=np.array([inf_ms], dtype=np.float32),
        elapsed_tr_min=np.array([(time.time() - t0_all) / 60.0], dtype=np.float32),
    )

    if args.train_only:
        print("TRAIN_ONLY (v2.1) tamamlandi, temiz surecte degerlendirmeye geciliyor.", flush=True)
        return

    run_eval_only(args)


if __name__ == "__main__":
    main()
