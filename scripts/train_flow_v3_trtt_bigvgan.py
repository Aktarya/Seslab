#!/usr/bin/env python3
"""
Seslab Adim 3 (v3): TR-TT v2.1 (W3) Motor30 + VTL Surrogate -> OT-CFM Flow Matching -> BigVGAN v2
- 100% saf biyomimetik ileri hat (sifir gercek-ses sizintisi):
  30 fiziksel artikulator (v2.1) -> Dondurulmus VTL Surrogate (80-bant) -> FlowMelNet (110 -> 100 BigVGAN Mel) -> BigVGAN v2 (24 kHz)
- Degerlendirme: openai/whisper-medium Turkce CER/WER + BigVGAN Mel100 L1 + MR-STFT + pyworld Voiced + Kontrast dB + Buzz 93 Hz
"""

import argparse
import datetime
import faulthandler
import json
import math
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
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR,
    HOP_LENGTH,
    N_MELS,
    SIGMA_MIN,
    write_wav_24k,
    load_bigvgan_v2,
    download_dataset,
    FlowMelNet,
    sample_ode_midpoint,
    full_acoustic_report,
    mr_stft_loss,
    update_ema,
)
from train_vtl_surrogate_opt import VTLSurrogateNet, load_wav_24k
from train_turkish_tensortract_v1 import TurkishTensorTractNet, silence_contrast_db, evaluate_wav_safe
from train_turkish_tensortract_v2_whisper import (
    SR_W,
    HOP_W,
    NMELS_W,
    compute_whisper_log_mel,
    extract_clean_prosody_16k,
    compute_cer_wer,
)


class FlowV3Dataset(Dataset):
    """(real_mel100 [100, T], cond110 [110, T]) ciftleri uretir."""

    def __init__(self, items, real_mean, real_std, cond_mean, cond_std, seg_frames=256):
        self.items = items
        self.real_mean = real_mean
        self.real_std = real_std
        self.cond_mean = cond_mean
        self.cond_std = cond_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rm, cond = self.items[idx]
        T = rm.shape[-1]
        if T > self.seg_frames:
            s = random.randint(0, T - self.seg_frames)
            rm = rm[:, s:s + self.seg_frames].astype(np.float32)
            cond = cond[:, s:s + self.seg_frames].astype(np.float32)
        else:
            pad = self.seg_frames - T
            rm = np.pad(rm.astype(np.float32), ((0, 0), (0, pad)), mode="edge")
            cond = np.pad(cond.astype(np.float32), ((0, 0), (0, pad)), mode="edge")

        rm_n = (rm - self.real_mean) / self.real_std
        cond_n = (cond - self.cond_mean) / self.cond_std
        return torch.from_numpy(rm_n.copy()), torch.from_numpy(cond_n.copy())


def resample_time_2d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """[C, T_in] -> [C, target_len] hizli dogrusal enterpolasyon."""
    C, T_in = arr.shape
    if T_in == target_len:
        return arr.astype(np.float32)
    t_tensor = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
    out = F.interpolate(t_tensor, size=target_len, mode="linear", align_corners=False)
    return out.squeeze(0).numpy()


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--surr-ckpt", default="/content/vtl_surrogate_whisper80.pt")
    parser.add_argument("--inv-ckpt", default="/content/turkish_tensortract_v2_1_clean_sil.pt")
    parser.add_argument("--w3-wav", default="/content/vtl_W3_v2_1_clean_sil.wav")
    parser.add_argument("--data-dir", default="/content/data_flow_v3")
    parser.add_argument("--out-dir", default="/content/out_flow_v3")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--sway-coef", type=float, default=-0.5)
    parser.add_argument("--max-minutes", type=float, default=24.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    t0_all = time.time()
    print(f"Seslab Adim 3 (v3): TR-TT v2.1 + VTL Surrogate -> OT-CFM Flow -> BigVGAN v2 | GPU: {gpu_name} | ep={args.epochs}", flush=True)

    # 1. BigVGAN v2 yukle
    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    print(f"BigVGAN v2 yuklendi (sr={h_bv.sampling_rate}, mels={h_bv.num_mels}, hop={h_bv.hop_size})", flush=True)

    # 2. Dondurulmus TR-TT v2.1 (W3) ve VTL Surrogate (Whisper-Mel80) yukle
    s_ck = torch.load(args.surr_ckpt, map_location=device, weights_only=False)
    m_mean = s_ck["m_mean"].astype(np.float32)
    m_std = s_ck["m_std"].astype(np.float32)
    lo_30 = s_ck["lo_30"].astype(np.float32)
    hi_30 = s_ck["hi_30"].astype(np.float32)
    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    surr_net = VTLSurrogateNet(in_dim=30, out_dim=NMELS_W, dim=384, n_layers=8).to(device).eval()
    surr_net.load_state_dict(s_ck["model"])
    for p in surr_net.parameters():
        p.requires_grad_(False)

    i_ck = torch.load(args.inv_ckpt, map_location=device, weights_only=False)
    inv_net = TurkishTensorTractNet(in_dim=83, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).to(device).eval()
    inv_net.load_state_dict(i_ck["model"])
    for p in inv_net.parameters():
        p.requires_grad_(False)
    print("Dondurulmus TR-TT v2.1 (W3) + VTL Surrogate yuklendi.", flush=True)

    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    if mel_filters.shape[0] != NMELS_W:
        mel_filters = mel_filters.T.copy()

    # 3. 5 saatlik veri setinden v2.1 motor30 + surrogate80 + BigVGAN Mel100 on-hazirligi
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    val_matches = [p for p in npz_files if "1064" in os.path.basename(p)]
    val_file = val_matches[0] if val_matches else npz_files[-1]

    t_prep = time.time()
    all_items = []
    val_item = None
    val_real_wav = None

    sum_rm, sum_rm2, sum_c, sum_c2, total_fr = 0.0, 0.0, 0.0, 0.0, 0
    COND_DIM = NMELS_W + 30  # 80 (VTL Surrogate) + 30 (v2.1 motor30) = 110 saf biyomimetik kanal

    with torch.inference_mode():
        for idx, fp in enumerate(npz_files):
            d = np.load(fp)
            r24 = d["real_int16"].astype(np.float32) / 32768.0
            rm_t = get_mel_spec(torch.from_numpy(r24).unsqueeze(0), h_bv).squeeze(0).numpy()  # [100, T_bv]
            T_bv = rm_t.shape[-1]
            if fp != val_file and T_bv < 64:
                continue

            # 16 kHz -> Whisper-Mel80 + temiz prosodi -> TR-TT v2.1 -> motor30 -> VTL Surrogate
            r16 = resample_poly(r24, 2, 3).astype(np.float32)
            rmel_w = compute_whisper_log_mel(r16, mel_filters)
            n_w = rmel_w.shape[1]
            if n_w < 32:
                continue
            f0_c, vp_c, rms_c = extract_clean_prosody_16k(r16[:n_w * HOP_W], n_w, fmin=60.0, fmax=260.0)
            feat = np.concatenate([
                rmel_w,
                ((f0_c - 130.0) / 50.0)[None, :],
                vp_c[None, :],
                ((np.log(rms_c + 1e-4) + 4.5) / 2.0)[None, :],
            ], axis=0).astype(np.float32)
            t_feat = torch.from_numpy(feat).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                m_raw = inv_net(t_feat)
                m_phys = torch.clamp(m_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                m_norm = (m_phys - t_m_mean) / t_m_std
                surr_wmel = surr_net(m_norm)

            m30_np = m_phys.squeeze(0).float().cpu().numpy()       # [30, n_w]
            surr_np = surr_wmel.squeeze(0).float().cpu().numpy()   # [80, n_w]

            m30_bv = resample_time_2d(m30_np, T_bv)
            surr_bv = resample_time_2d(surr_np, T_bv)
            cond110 = np.concatenate([surr_bv, m30_bv], axis=0).astype(np.float32)  # [110, T_bv]

            entry = (rm_t.astype(np.float16), cond110.astype(np.float16))
            if fp == val_file:
                val_item = entry
                val_real_wav = r24[:T_bv * HOP_LENGTH]
            else:
                all_items.append(entry)
                sum_rm = sum_rm + rm_t.sum(axis=1, keepdims=True)
                sum_rm2 = sum_rm2 + (rm_t ** 2).sum(axis=1, keepdims=True)
                sum_c = sum_c + cond110.sum(axis=1, keepdims=True)
                sum_c2 = sum_c2 + (cond110 ** 2).sum(axis=1, keepdims=True)
                total_fr += T_bv

            if (idx + 1) % 150 == 0:
                print(f"  v2.1 motor30 + BigVGAN Mel100 on-hazirlik: {idx + 1}/{len(npz_files)} ({time.time() - t_prep:.1f} sn)", flush=True)

    # Egitim sirasinda VRAM acmak icin yardimci modelleri CPU'ya al
    bigvgan_model = bigvgan_model.cpu()
    inv_net = inv_net.cpu()
    surr_net = surr_net.cpu()
    del inv_net, surr_net
    if use_cuda:
        torch.cuda.empty_cache()

    real_mean = (sum_rm / total_fr).astype(np.float32)
    real_std = np.maximum(np.sqrt(np.maximum(sum_rm2 / total_fr - real_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    cond_mean = (sum_c / total_fr).astype(np.float32)
    cond_std = np.maximum(np.sqrt(np.maximum(sum_c2 / total_fr - cond_mean ** 2, 1e-6)), 1e-2).astype(np.float32)

    print(f"On-hazirlik bitti: {len(all_items)} egitim + 1 val ({os.path.basename(val_file)}), {total_fr} kare ({time.time() - t_prep:.1f} sn)", flush=True)

    v_rm = val_item[0].astype(np.float32)
    v_cond = val_item[1].astype(np.float32)
    val_cond_n = (v_cond - cond_mean) / cond_std
    t_val_cond = torch.from_numpy(val_cond_n).unsqueeze(0).to(device)
    t_val_real_mel = torch.from_numpy(v_rm).unsqueeze(0).to(device)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)

    # 4. FlowMelNet (OT-CFM) + EMA egitimi
    ds = FlowV3Dataset(all_items, real_mean, real_std, cond_mean, cond_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=False)

    net_raw = FlowMelNet(mel_dim=N_MELS, cond_dim=COND_DIM, dim=512, n_layers=12).to(device)
    net_ema = FlowMelNet(mel_dim=N_MELS, cond_dim=COND_DIM, dim=512, n_layers=12).to(device).eval()
    net_ema.load_state_dict(net_raw.state_dict())

    n_params = sum(p.numel() for p in net_raw.parameters()) / 1e6
    print(f"FlowMelNet v3: {n_params:.2f}M param | cond_dim={COND_DIM} (80 Surr + 30 v2.1 Motor) | batch={args.batch_size}", flush=True)

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    warmup_ep = 20

    def lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(max(1, warmup_ep))
        prog = float(ep_idx - warmup_ep) / float(max(1, args.epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    train_hist = []
    val_epochs, val_mel_hist = [], []
    best_val_mel = 999.0
    best_ema_state = None
    t_train = time.time()
    completed_ep = 0

    for ep in range(1, args.epochs + 1):
        net_raw.train()
        ep_loss, steps = 0.0, 0
        for x1, cond in loader:
            x1 = x1.to(device)
            cond = cond.to(device)
            B = x1.shape[0]

            if args.p_uncond > 0.0:
                drop_mask = (torch.rand(B, 1, 1, device=device) < args.p_uncond).to(cond.dtype)
                cond_in = cond * (1.0 - drop_mask)
            else:
                cond_in = cond

            t = torch.sigmoid(torch.randn(B, device=device) * 0.8)
            t_view = t.view(B, 1, 1)
            x0 = torch.randn_like(x1)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_view) * x0 + t_view * x1
            u_t = x1 - (1.0 - SIGMA_MIN) * x0

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                v_pred = net_raw(x_t, t, cond_in)
                loss = F.mse_loss(v_pred, u_t) + 0.25 * F.l1_loss(v_pred, u_t)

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

            update_ema(net_ema, net_raw, decay=0.998)
            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        completed_ep = ep
        train_hist.append(ep_loss / max(1, steps))

        if ep == 1 or ep % 100 == 0 or ep == args.epochs:
            net_ema.eval()
            mel_norm_pred = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=1.0, sway_coef=args.sway_coef, seed=42)
            mel_pred = mel_norm_pred * t_real_std + t_real_mean
            val_mel = float(F.l1_loss(mel_pred, t_val_real_mel).item())
            val_epochs.append(ep)
            val_mel_hist.append(val_mel)
            if val_mel < best_val_mel:
                best_val_mel = val_mel
                best_ema_state = {k: v.detach().cpu() for k, v in net_ema.state_dict().items()}
            el_m = (time.time() - t_train) / 60.0
            vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
            print(f"Flow v3 Ep {ep:4d}/{args.epochs} | Loss {train_hist[-1]:.4f} | ValMel100 {val_mel:.4f} (Best {best_val_mel:.4f}) | VRAM {vram:.2f} GB | {el_m:.1f} dk", flush=True)

        if (time.time() - t0_all) / 60.0 >= args.max_minutes:
            print(f"Zaman tavani ({args.max_minutes} dk) doldu, temiz kapanis (Ep {ep}).", flush=True)
            break

    if best_ema_state is not None:
        net_ema.load_state_dict({k: v.to(device) for k, v in best_ema_state.items()})
    net_ema.eval()

    # 5. BigVGAN v2 sentezi (CFG 1.0 vs 1.15)
    bigvgan_model = bigvgan_model.to(device).eval()
    best_cfg, best_mel_l1, best_mel_pred = 1.0, 999.0, None
    cfg_results = {}
    for cfg in [1.0, 1.15]:
        mn = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=cfg, sway_coef=args.sway_coef, seed=42)
        mp = mn * t_real_std + t_real_mean
        ml1 = float(F.l1_loss(mp, t_val_real_mel).item())
        cfg_results[str(cfg)] = round(ml1, 4)
        if ml1 < best_mel_l1:
            best_mel_l1 = ml1
            best_cfg = cfg
            best_mel_pred = mp

    t_inf0 = time.time()
    with torch.inference_mode():
        wav_gen = bigvgan_model(best_mel_pred).squeeze().float().cpu().numpy()
        wav_oracle = bigvgan_model(t_val_real_mel).squeeze().float().cpu().numpy()
    voc_ms = round((time.time() - t_inf0) * 1000.0 / 2.0, 1)

    L = min(len(val_real_wav), len(wav_gen), len(wav_oracle))
    val_real_wav = val_real_wav[:L]
    wav_gen = wav_gen[:L]
    wav_oracle = wav_oracle[:L]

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
    write_wav_24k(os.path.join(args.out_dir, "val_flow_v3_bigvgan.wav"), wav_gen)
    write_wav_24k(os.path.join(args.out_dir, "val_bigvgan_oracle.wav"), wav_oracle)

    ckpt_path = os.path.join(args.out_dir, "flow_v3_trtt_v21.pt")
    torch.save({
        "model": {k: v.detach().cpu() for k, v in net_ema.state_dict().items()},
        "cond_dim": COND_DIM,
        "real_mean": real_mean,
        "real_std": real_std,
        "cond_mean": cond_mean,
        "cond_std": cond_std,
        "epochs_completed": completed_ep,
        "best_cfg": best_cfg,
        "ode_steps": args.ode_steps,
    }, ckpt_path)

    # 6. Kapsamli akustik + Whisper-medium Turkce CER/WER kiyaslamasi
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
    diag = full_acoustic_report(val_real_wav, wav_gen)
    ev_flow = evaluate_wav_safe(val_real_wav, wav_gen, mel_basis)
    ev_flow.update(silence_contrast_db(val_real_wav, wav_gen))

    w_map = {
        "Orijinal": val_real_wav,
        "Flow_v3_BigVGAN": wav_gen,
        "BigVGAN_Oracle": wav_oracle,
    }
    if args.w3_wav and os.path.isfile(args.w3_wav):
        w_map["W3_v2_1_VTL"] = load_wav_24k(args.w3_wav)[:L]

    # GPU VRAM bosalt, whisper-medium yukle
    bigvgan_model = bigvgan_model.cpu()
    net_raw = net_raw.cpu()
    net_ema = net_ema.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_gen = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-medium",
        torch_dtype=torch.float16 if use_cuda else torch.float32,
    ).to(device).eval()

    def transcribe_tr(wav24):
        w16 = librosa.resample(wav24.astype(np.float32), orig_sr=SR, target_sr=SR_W)
        inp = proc(w16, sampling_rate=SR_W, return_tensors="pt").input_features.to(device=device, dtype=w_gen.dtype)
        with torch.inference_mode():
            ids = w_gen.generate(inp, language="tr", task="transcribe", max_new_tokens=128)
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ref_text = transcribe_tr(val_real_wav)
    print(f"\n=== OPENAI/WHISPER-MEDIUM TURKCE CER/WER (ADIM 3 FLOW v3 + BIGVGAN) ===", flush=True)
    print(f"  [REFERANS] {ref_text}", flush=True)
    cer_table = {}
    for k in ["W3_v2_1_VTL", "Flow_v3_BigVGAN", "BigVGAN_Oracle"]:
        if k not in w_map:
            continue
        hyp = transcribe_tr(w_map[k])
        cer, wer = compute_cer_wer(ref_text, hyp)
        cer_table[k] = {"cer_pct": cer, "wer_pct": wer, "transcript": hyp}
        print(f"  [{k:18s}] CER={cer:5.1f}% | WER={wer:5.1f}% | Metin: {hyp}", flush=True)

    # 7. Grafik
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(range(1, len(train_hist) + 1), train_hist, color="#2563eb", lw=1.8, label="Train OT-CFM Loss")
    axes[0].set_title("Adim 3 Flow v3 (v2.1 Motor) Egitim Kaybi")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_epochs, val_mel_hist, marker="o", color="#16a34a", lw=2, label=f"Val BigVGAN Mel100 L1 (en iyi: {best_mel_l1:.4f})")
    axes[1].axhline(0.888, color="#f59e0b", ls="--", label="Adim 2 W3 (v2.1 VTL) ~0.888")
    axes[1].set_title("Gormedigi Klipte Mel100 L1 Ilerlemesi")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_flow_v3_grafik.png"), dpi=160)
    plt.close()

    elapsed_total = round((time.time() - t0_all) / 60.0, 2)
    peak_vram = round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2)
    now_tr = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S")

    summary = {
        "version": "Adim 3 Flow v3 (TR-TT v2.1 Motor30 + VTL Surrogate -> OT-CFM -> BigVGAN v2)",
        "gpu": gpu_name,
        "peak_vram_gb": peak_vram,
        "params_m": round(n_params, 2),
        "epochs_completed": completed_ep,
        "val_clip": os.path.basename(val_file),
        "val_flow_mel100_l1": round(best_mel_l1, 4),
        "val_post_bigvgan_mel100_l1": round(post_voc_mel_l1, 4),
        "val_mrstft": round(val_mrstft, 4),
        "best_cfg": best_cfg,
        "cfg_mel_l1": cfg_results,
        "bigvgan_inf_ms": voc_ms,
        "ev_safe": ev_flow,
        "diag": diag,
        "reference_transcript_tr": ref_text,
        "cer_wer_table": cer_table,
        "ckpt_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "elapsed_min": elapsed_total,
        "timestamp": f"{now_tr} (TR)",
    }
    with open(os.path.join(args.out_dir, "step3_flow_v3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE STEP 3 FLOW v3 + BIGVGAN:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
