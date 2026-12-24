#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 3.2: 20 Saatlik Noriko BigVGAN v2 Dalga+Zarf Ince Ayari
- 1. Asama: Drive'dan dataset-20h-noriko-vtl-r2-400hz (6.533 egitim + 20 val klip) ve
            noriko_flow_v23_ep500.pt yuklenir; tum klipler icin 16-adimli Sway Midpoint ODE
            ile Flow Ep 500 Mel onbellegi hizli batched (bf16) uretilir.
- 2. Asama: Pretrained nvidia/bigvgan_v2_24khz_100band_256x (112M) jeneratoru MPD + MRD
            diskriminatorleri + Dalga+Zarf 93.75 Hz Anti-Comb Empedans + asal hop (191, 313)
            STFT kaybiyla ince ayarlanir (%85 Flow Mel + %15 Gercek Mel capasi, FP32 G + EMA 0.999).
- 3. Asama: Zorunlu Cift Dogrulama (Zero-Shot BigVGAN v2 vs Fine-Tuned BigVGAN v2 Dalga+Zarf):
            1) Gorulmemis Noriko Japonca val klibi (noriko_val_00001) -> JA whisper-medium CER, Mel100, MR-STFT, Buzz93
            2) Diller-arasi Sifir-Atis Turkce Test A (clip_c4_1064.npz -> Noriko W3 -> Noriko VTL -> Flow Ep 500)
               -> TR whisper-medium CER/WER, Buzz93
"""

import os
import sys
import io
import math
import time
import json
import copy
import random
import shutil
import tarfile
import argparse
import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR, HOP_LENGTH, N_MELS,
    FlowMelNet, sample_ode_midpoint, load_bigvgan_v2,
    write_wav_24k, mr_stft_loss,
)
from finetune_bigvgan_flow_v22 import (
    GPUSTFTLoss,
    AntiCombImpedanceLoss,
    GPUMelExtractor,
    CombinedDiscriminator,
    VocoderFTDataset,
    update_ema,
)
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    extract_f0_voicing_energy_female,
    compute_buzz93_db,
    char_error_rate,
    word_error_rate,
    synth_vtl_400hz,
    download_tr_clip,
)
from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--flow-drive-file", default="noriko_flow_v23_ep500.pt")
    parser.add_argument("--out-ckpt-name", default="noriko_bigvgan_v2_ft_dalgazarf.pt")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--tr-dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--tr-val-clip", default="clip_c4_1064.npz")
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument("--d-warmup-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seg-frames", type=int, default=32)
    parser.add_argument("--lr-g", type=float, default=2e-5)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--anti-comb-weight", type=float, default=1.0)
    parser.add_argument("--cache-ode-steps", type=int, default=16)
    parser.add_argument("--cache-batch-size", type=int, default=16)
    parser.add_argument("--backup-every-steps", type=int, default=3000)
    parser.add_argument("--max-minutes", type=float, default=180.0)
    parser.add_argument("--work-dir", default="/content/work_step3_2_bv")
    parser.add_argument("--out-dir", default="/content/out_step3_2_bv")
    args = parser.parse_args()

    t0_all = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    print(
        f"=== FAZ 2 ADIM 3.2: NORIKO 20H BIGVGAN V2 DALGA+ZARF FT | GPU: {gpu_name} | "
        f"max_steps={args.max_steps} | anti_comb={args.anti_comb_weight} ===",
        flush=True,
    )

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) Pretrained BigVGAN v2 + Flow Ep 500 yukle
    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    bigvgan_model = bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    flow_p = os.path.join(args.work_dir, args.flow_drive_file)
    gd.download_file(args.drive_dst, args.flow_drive_file, flow_p)
    ck_flow = torch.load(flow_p, map_location=device, weights_only=False)
    flow_net = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    flow_net.load_state_dict(ck_flow["model"])
    real_mean = np.asarray(ck_flow["real_mean"], dtype=np.float32)
    real_std = np.asarray(ck_flow["real_std"], dtype=np.float32)
    vtl_mean = np.asarray(ck_flow["vtl_mean"], dtype=np.float32)
    vtl_std = np.asarray(ck_flow["vtl_std"], dtype=np.float32)
    c33_mean = np.asarray(ck_flow["c33_mean"], dtype=np.float32)
    c33_std = np.asarray(ck_flow["c33_std"], dtype=np.float32)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)
    print(
        f"[FLOW OK] {args.flow_drive_file} yuklendi (Ep {ck_flow.get('epochs_completed', '?')}, "
        f"Val4 Mel100={ck_flow.get('best_val_mel100_l1', '?')})",
        flush=True,
    )

    # 2) Drive'dan 14 egitim shard + val indir ve hizli batched Flow Mel onbellegi uret
    t_prep = time.time()
    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)

    raw_train = []  # (n_fr, cond_f16 [133, n_fr], rm_f16 [100, n_fr], r16 [n_fr*256])
    val0_info = None

    def extract_tar(tar_path: str, is_val: bool):
        nonlocal val0_info
        cnt = 0
        with tarfile.open(tar_path, "r") as tf:
            members = sorted([m for m in tf.getmembers() if m.name.endswith(".npz")], key=lambda x: x.name)
            with torch.no_grad():
                for m in members:
                    d = np.load(io.BytesIO(tf.extractfile(m).read()))
                    r16 = d["real_wav"].astype(np.int16)
                    v16 = d["vtl_wav"].astype(np.int16)
                    m30_400 = d["motor30"].astype(np.float32)
                    L = min(len(r16), len(v16))
                    if L < 4800:
                        continue
                    r16 = r16[:L]
                    r = r16.astype(np.float32) / 32768.0
                    v = v16[:L].astype(np.float32) / 32768.0

                    rm = get_mel_spec(torch.from_numpy(r).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
                    vm = get_mel_spec(torch.from_numpy(v).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
                    n_fr = min(rm.shape[1], vm.shape[1])
                    if not is_val and n_fr < args.seg_frames + 4:
                        continue
                    if n_fr < 40:
                        continue
                    rm, vm = rm[:, :n_fr].astype(np.float32), vm[:, :n_fr].astype(np.float32)

                    m30_t = F.interpolate(
                        torch.from_numpy(m30_400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
                    ).squeeze(0).numpy()
                    pros = extract_f0_voicing_energy_female(v, n_fr)
                    c33 = np.concatenate([m30_t, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
                    cond = np.concatenate([(vm - vtl_mean) / vtl_std, (c33 - c33_mean) / c33_std], axis=0).astype(np.float16)

                    if is_val:
                        if val0_info is None:
                            cid = os.path.splitext(os.path.basename(m.name))[0]
                            val0_info = (cid, r[:n_fr * HOP_LENGTH], rm, cond.astype(np.float32))
                    else:
                        raw_train.append((n_fr, cond, rm.astype(np.float16), r16[:n_fr * HOP_LENGTH]))
                    cnt += 1
        return cnt

    val_tar = os.path.join(tar_dir, "noriko_init_vtl_val.tar")
    gd.download_file(args.drive_src, "noriko_init_vtl_val.tar", val_tar)
    n_v = extract_tar(val_tar, is_val=True)
    os.remove(val_tar)
    print(f"  Val hazir: {n_v} klip (ilk klip: {val0_info[0]})", flush=True)

    for si in range(14):
        sn = f"noriko_init_vtl_shard_{si:03d}.tar"
        sp = os.path.join(tar_dir, sn)
        gd.download_file(args.drive_src, sn, sp)
        extract_tar(sp, is_val=False)
        os.remove(sp)
        if (si + 1) % 3 == 0 or si == 13:
            print(f"  Shard {si+1:2d}/14 okundu | klip={len(raw_train)} | {(time.time()-t_prep)/60:.1f} dk", flush=True)

    # Uzunluk sirasina gore hizli batched Flow Mel onbellegi
    t_cache = time.time()
    raw_train.sort(key=lambda x: x[0])
    train_items = []
    bs_c = max(1, args.cache_batch_size)
    with torch.inference_mode():
        for i in range(0, len(raw_train), bs_c):
            chunk = raw_train[i:i + bs_c]
            max_t = max(x[0] for x in chunk)
            B = len(chunk)
            cond_b = np.zeros((B, N_MELS + 33, max_t), dtype=np.float32)
            for bi, (n_fr, cond16, _, _) in enumerate(chunk):
                c32 = cond16.astype(np.float32)
                cond_b[bi, :, :n_fr] = c32
                if n_fr < max_t:
                    cond_b[bi, :, n_fr:] = c32[:, -1:]
            t_cond = torch.from_numpy(cond_b).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                mn = sample_ode_midpoint(
                    flow_net, t_cond, steps=args.cache_ode_steps, cfg_scale=1.0, sway_coef=-0.5, seed=i + 1
                )
            fm_b = (mn.float() * t_real_std + t_real_mean).cpu().numpy()
            for bi, (n_fr, _, rm16, r16) in enumerate(chunk):
                train_items.append((fm_b[bi, :, :n_fr].astype(np.float16), rm16, r16))
            if ((i // bs_c) + 1) % 50 == 0 or (i + bs_c) >= len(raw_train):
                print(
                    f"  Flow Mel onbellek: {min(i + bs_c, len(raw_train))}/{len(raw_train)} "
                    f"({(time.time() - t_cache) / 60.0:.1f} dk)",
                    flush=True,
                )
    del raw_train

    # Val Japonca + Sifir-Atis Turkce Test A icin Flow Mel'lerini onceden uret (sonra Flow'u GPU'dan sil)
    ja_cid, ja_ref_wav, ja_rm, ja_cond = val0_info
    with torch.inference_mode():
        t_ja_c = torch.from_numpy(ja_cond).unsqueeze(0).to(device)
        ja_mn10 = sample_ode_midpoint(flow_net, t_ja_c, steps=16, cfg_scale=1.0, sway_coef=-0.5, seed=42)
        ja_mn125 = sample_ode_midpoint(flow_net, t_ja_c, steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42)
        ja_mel_cfg10 = (ja_mn10 * t_real_std + t_real_mean).float().cpu()
        ja_mel_cfg125 = (ja_mn125 * t_real_std + t_real_mean).float().cpu()

    print("\n=== SIFIR-ATIS TURKCE TEST A (NORIKO W3 -> VTL -> FLOW EP500) MEL HAZIRLANIYOR ===", flush=True)
    tr_npz_p = download_tr_clip(args.repo, args.tr_dataset_tag, args.tr_val_clip, os.path.join(args.work_dir, "tr_val"))
    td = np.load(tr_npz_p)
    tr_ref_male = td["real_int16"].astype(np.float32) / 32768.0
    rms_ref_tr = float(np.sqrt(np.mean(tr_ref_male ** 2)) + 1e-6)

    w3_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    ck_w3 = torch.load(w3_p, map_location=device, weights_only=False)
    w3_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device).eval()
    w3_net.load_state_dict(ck_w3["state_dict"])
    w3_mean = np.asarray(ck_w3["m_mean"], dtype=np.float32)
    w3_std = np.asarray(ck_w3["m_std"], dtype=np.float32)
    w3_lo = np.asarray(ck_w3["lo_30"], dtype=np.float32)
    w3_hi = np.asarray(ck_w3["hi_30"], dtype=np.float32)
    sr_vtl_w3 = float(ck_w3.get("sr_vtl", SR_VTL_DEFAULT))

    n_vtl_tr = max(10, int(round(len(tr_ref_male) * (sr_vtl_w3 / float(SR)))))
    mel4_tr, rms4_tr = compute_400hz_audio_feats(tr_ref_male, n_vtl_tr, sr_vtl_w3)
    lr4_tr = ((np.log(rms4_tr.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
    f81_tr = np.concatenate([mel4_tr.astype(np.float32), lr4_tr], axis=0)
    with torch.inference_mode():
        mn_w3 = w3_net(torch.from_numpy(f81_tr).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
    mp_w3_400 = np.clip(mn_w3 * w3_std[:, None] + w3_mean[:, None], w3_lo[:, None], w3_hi[:, None]).T
    del w3_net, ck_w3

    tr_w3_vtl = synth_vtl_400hz(mp_w3_400, args.speaker, args.work_dir, "tr_w3_noriko")
    tr_w3_vtl = tr_w3_vtl * (rms_ref_tr / (float(np.sqrt(np.mean(tr_w3_vtl ** 2))) + 1e-6))
    pk = float(np.max(np.abs(tr_w3_vtl)) + 1e-6)
    if pk > 0.96:
        tr_w3_vtl = tr_w3_vtl * (0.96 / pk)

    with torch.no_grad():
        tr_w3_vm = get_mel_spec(torch.from_numpy(tr_w3_vtl).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
    n_fr_tr = tr_w3_vm.shape[1]
    mp_w3_93 = F.interpolate(
        torch.from_numpy(mp_w3_400.T).unsqueeze(0), size=n_fr_tr, mode="linear", align_corners=False
    ).squeeze(0).numpy()
    tr_w3_pros = extract_f0_voicing_energy_female(tr_w3_vtl, n_fr_tr)
    tr_w3_c33 = np.concatenate([mp_w3_93, tr_w3_pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
    tr_cond = np.concatenate([(tr_w3_vm - vtl_mean) / vtl_std, (tr_w3_c33 - c33_mean) / c33_std], axis=0)
    with torch.inference_mode():
        tr_mn125 = sample_ode_midpoint(
            flow_net, torch.from_numpy(tr_cond).unsqueeze(0).to(device), steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42
        )
        tr_mel_cfg125 = (tr_mn125 * t_real_std + t_real_mean).float().cpu()

    # Flow modelini GPU'dan tamamen temizle
    del flow_net, ck_flow
    if use_cuda:
        torch.cuda.empty_cache()
    print(f"On-hazirlik + Flow Mel onbellegi tamam: {len(train_items)} klip ({(time.time() - t0_all) / 60.0:.1f} dk)", flush=True)

    # 3) Zero-Shot BigVGAN v2 taban cizgisi
    G_raw = bigvgan_model.to(device).float()
    G_raw.eval()
    mel_gpu = GPUMelExtractor(h_bv).to(device)
    stft_gpu = GPUSTFTLoss().to(device)
    anti_comb_gpu = AntiCombImpedanceLoss(sr=SR).to(device) if args.anti_comb_weight > 0.0 else None

    with torch.inference_mode():
        ja_zs_wav10 = G_raw(ja_mel_cfg10.to(device)).squeeze().float().cpu().numpy()
        ja_zs_wav125 = G_raw(ja_mel_cfg125.to(device)).squeeze().float().cpu().numpy()
        tr_zs_wav125 = G_raw(tr_mel_cfg125.to(device)).squeeze().float().cpu().numpy()

    L_ja = min(len(ja_ref_wav), len(ja_zs_wav10), len(ja_zs_wav125))
    ja_ref_wav = ja_ref_wav[:L_ja]
    ja_zs_wav10 = ja_zs_wav10[:L_ja]
    ja_zs_wav125 = ja_zs_wav125[:L_ja]

    L_tr = min(len(tr_ref_male), len(tr_zs_wav125))
    tr_ref_male = tr_ref_male[:L_tr]
    tr_zs_wav125 = tr_zs_wav125[:L_tr]

    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_ja_ref.wav"), ja_ref_wav)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_ja_zs_cfg125.wav"), ja_zs_wav125)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_tr_zs_cfg125.wav"), tr_zs_wav125)

    @torch.no_grad()
    def eval_generator(g_model, mel_in, ref_wav):
        g_model.eval()
        w = g_model(mel_in.to(device)).squeeze().float().cpu().numpy()[:len(ref_wav)]
        tw = torch.from_numpy(w).unsqueeze(0).to(device)
        tr = torch.from_numpy(ref_wav).unsqueeze(0).to(device)
        mg = mel_gpu(tw)
        mr = mel_gpu(tr)
        tm = min(mg.shape[-1], mr.shape[-1])
        m_l1 = float(F.l1_loss(mg[..., :tm], mr[..., :tm]).item())
        s_l = float(mr_stft_loss(tw, tr))
        bz = compute_buzz93_db(w)
        return w, m_l1, s_l, bz

    _, zs_mel125, zs_stft125, zs_buzz125 = eval_generator(G_raw, ja_mel_cfg125, ja_ref_wav)
    _, zs_mel10, zs_stft10, zs_buzz10 = eval_generator(G_raw, ja_mel_cfg10, ja_ref_wav)
    tr_zs_buzz125 = compute_buzz93_db(tr_zs_wav125)
    print(
        f"ZERO-SHOT TABAN (JA CFG 1.25): Mel100={zs_mel125:.4f} | MR-STFT={zs_stft125:.4f} | "
        f"Buzz93={zs_buzz125:.2f} dB | TR Buzz93={tr_zs_buzz125:.2f} dB",
        flush=True,
    )

    # 4) Fine-Tune Kurulumu: FP32 G + EMA (0.999) + MPD/MRD + Dalga+Zarf AntiComb
    G_ema = copy.deepcopy(G_raw).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)

    D_raw = CombinedDiscriminator().to(device)
    opt_g = torch.optim.AdamW(G_raw.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D_raw.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_g, T_max=max(1, args.max_steps - args.d_warmup_steps), eta_min=args.lr_g * 0.1
    )
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_d, T_max=args.max_steps, eta_min=args.lr_d * 0.1
    )

    ds = VocoderFTDataset(train_items, seg_frames=args.seg_frames, p_real_mel=0.15)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

    val_steps, val_mel_hist, val_stft_hist, val_buzz_hist = [0], [zs_mel125], [zs_stft125], [zs_buzz125]
    best_val_score = zs_mel125 + 0.35 * zs_stft125
    best_state = {k: v.detach().cpu().half() for k, v in G_ema.state_dict().items()}
    best_step = 0

    ckpt_path = os.path.join(args.out_dir, args.out_ckpt_name)
    step = 0
    skipped_nan = 0
    t_ft = time.time()
    acc_mel = acc_stft = acc_d = 0.0
    acc_n = 0

    while step < args.max_steps:
        for mel_b, wav_b in loader:
            if step >= args.max_steps:
                break
            if (time.time() - t0_all) / 60.0 >= args.max_minutes:
                print(f"[SURE SINIRI] {args.max_minutes:.0f} dk doldu, Step {step}'de temiz kapanis.", flush=True)
                step = args.max_steps
                break

            step += 1
            mel_b = mel_b.to(device, non_blocking=True)
            wav_b = wav_b.to(device, non_blocking=True)

            # --- 1) Discriminator step ---
            G_raw.eval() if step <= args.d_warmup_steps else G_raw.train()
            D_raw.train()
            with torch.no_grad():
                wav_fake_det = G_raw(mel_b)
                L_b = min(wav_fake_det.shape[-1], wav_b.shape[-1])
                wav_fake_det = wav_fake_det[..., :L_b]
                wav_real = wav_b[..., :L_b]

            real_outs, _ = D_raw(wav_real)
            fake_outs, _ = D_raw(wav_fake_det)
            loss_d = 0.0
            for ro, fo in zip(real_outs, fake_outs):
                loss_d = loss_d + torch.mean((1.0 - ro) ** 2) + torch.mean(fo ** 2)
            loss_d = loss_d / len(real_outs)

            if torch.isfinite(loss_d):
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(D_raw.parameters(), 1.0)
                opt_d.step()
            sched_d.step()

            # --- 2) Generator step (D isinmasindan sonra) ---
            loss_mel_val = 0.0
            loss_stft_val = 0.0
            if step > args.d_warmup_steps:
                G_raw.train()
                D_raw.eval()
                wav_fake = G_raw(mel_b)
                L_b = min(wav_fake.shape[-1], wav_b.shape[-1])
                wav_fake = wav_fake[..., :L_b]
                wav_real = wav_b[..., :L_b]

                mel_fake = mel_gpu(wav_fake)
                mel_real = mel_gpu(wav_real)
                tm = min(mel_fake.shape[-1], mel_real.shape[-1])
                loss_mel = F.l1_loss(mel_fake[..., :tm], mel_real[..., :tm])
                loss_stft = stft_gpu(wav_fake, wav_real)

                adv_w = min(1.0, float(step - args.d_warmup_steps) / 1000.0)
                with torch.no_grad():
                    _, real_fmaps = D_raw(wav_real)
                fake_outs_g, fake_fmaps = D_raw(wav_fake)

                loss_adv = 0.0
                for fo in fake_outs_g:
                    loss_adv = loss_adv + torch.mean((1.0 - fo) ** 2)
                loss_adv = loss_adv / len(fake_outs_g)

                loss_fm = 0.0
                n_fm = 0
                for rf, ff in zip(real_fmaps, fake_fmaps):
                    for r_t, f_t in zip(rf, ff):
                        loss_fm = loss_fm + F.l1_loss(f_t, r_t.detach())
                        n_fm += 1
                loss_fm = loss_fm / max(1, n_fm)

                loss_g = 45.0 * loss_mel + 2.0 * loss_stft + adv_w * (1.0 * loss_adv + 2.0 * loss_fm)
                if anti_comb_gpu is not None:
                    loss_imp, loss_env_imp, loss_cp = anti_comb_gpu(wav_fake, wav_real)
                    loss_g = loss_g + args.anti_comb_weight * (6.0 * loss_imp + 8.0 * loss_env_imp + 1.5 * loss_cp)

                if torch.isfinite(loss_g):
                    opt_g.zero_grad(set_to_none=True)
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(G_raw.parameters(), 1.0)
                    opt_g.step()
                    update_ema(G_ema, G_raw, decay=0.999)
                    loss_mel_val = float(loss_mel.item())
                    loss_stft_val = float(loss_stft.item())
                else:
                    skipped_nan += 1
                    opt_g.zero_grad(set_to_none=True)
                sched_g.step()

            acc_mel += loss_mel_val
            acc_stft += loss_stft_val
            acc_d += float(loss_d.item()) if torch.isfinite(loss_d) else 0.0
            acc_n += 1

            if step in (100, args.d_warmup_steps) or step % 500 == 0:
                tr_m = acc_mel / max(1, acc_n)
                tr_d = acc_d / max(1, acc_n)
                acc_mel = acc_stft = acc_d = 0.0
                acc_n = 0
                if step >= args.d_warmup_steps:
                    _, vm125, vs125, vbz125 = eval_generator(G_ema, ja_mel_cfg125, ja_ref_wav)
                    val_steps.append(step)
                    val_mel_hist.append(vm125)
                    val_stft_hist.append(vs125)
                    val_buzz_hist.append(vbz125)
                    score = vm125 + 0.35 * vs125
                    tag = ""
                    if score < best_val_score:
                        best_val_score = score
                        best_step = step
                        best_state = {k: v.detach().cpu().half() for k, v in G_ema.state_dict().items()}
                        tag = " *BEST*"
                    vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
                    el_m = (time.time() - t_ft) / 60.0
                    print(
                        f"Step {step:5d}/{args.max_steps} | D {tr_d:.3f} | TrMel {tr_m:.4f} | "
                        f"ValMel {vm125:.4f} | ValSTFT {vs125:.4f} | Buzz93 {vbz125:+.2f} dB | "
                        f"VRAM {vram:.2f} GB | {el_m:.1f} dk{tag}",
                        flush=True,
                    )
                else:
                    print(f"Step {step:5d} (D warmup) | D {tr_d:.3f}", flush=True)

            if args.backup_every_steps > 0 and step % args.backup_every_steps == 0 and step < args.max_steps:
                torch.save({
                    "generator_fp16": best_state,
                    "best_step": best_step,
                    "total_steps": step,
                    "flow_ckpt": args.flow_drive_file,
                    "anti_comb_weight": args.anti_comb_weight,
                }, ckpt_path)
                gd.upload_file(ckpt_path, args.drive_dst)
                print(f"  [DRIVE YEDEK OK] Step {step} (best={best_step}) -> {args.drive_dst}/{args.out_ckpt_name}", flush=True)

    # 5) En iyi EMA agirliklarini yukle, Drive'a kaydet ve Zorunlu Cift Dogrulama yap
    print(f"\nFinal degerlendirme: best_step={best_step} / {step} (skipped_nan={skipped_nan})", flush=True)
    G_ema.load_state_dict({k: v.float().to(device) for k, v in best_state.items()})
    ja_ft_wav125, ft_mel125, ft_stft125, ft_buzz125 = eval_generator(G_ema, ja_mel_cfg125, ja_ref_wav)
    ja_ft_wav10, ft_mel10, ft_stft10, ft_buzz10 = eval_generator(G_ema, ja_mel_cfg10, ja_ref_wav)
    with torch.inference_mode():
        tr_ft_wav125 = G_ema(tr_mel_cfg125.to(device)).squeeze().float().cpu().numpy()[:L_tr]
    tr_ft_buzz125 = compute_buzz93_db(tr_ft_wav125)

    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_ja_ft_cfg125.wav"), ja_ft_wav125)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_ja_ft_cfg10.wav"), ja_ft_wav10)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_2_tr_ft_cfg125.wav"), tr_ft_wav125)

    torch.save({
        "generator_fp16": best_state,
        "best_step": best_step,
        "total_steps": step,
        "flow_ckpt": args.flow_drive_file,
        "speaker": os.path.basename(args.speaker),
        "anti_comb_weight": args.anti_comb_weight,
        "ja_zs_mel125": round(zs_mel125, 4),
        "ja_zs_stft125": round(zs_stft125, 4),
        "ja_ft_mel125": round(ft_mel125, 4),
        "ja_ft_stft125": round(ft_stft125, 4),
    }, ckpt_path)
    ckpt_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
    gd.upload_file(ckpt_path, args.drive_dst)
    print(f"[DRIVE MODEL OK] {args.drive_dst}/{args.out_ckpt_name} ({ckpt_mb:.1f} MB, best_step={best_step})", flush=True)

    # Whisper-medium JA + TR ASR
    G_raw.cpu()
    G_ema.cpu()
    D_raw.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    def transcribe(wav24, lang: str):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ja_txt_ref = transcribe(ja_ref_wav, "ja")
    ja_txt_zs125 = transcribe(ja_zs_wav125, "ja")
    ja_txt_ft125 = transcribe(ja_ft_wav125, "ja")
    ja_txt_ft10 = transcribe(ja_ft_wav10, "ja")

    tr_txt_ref = transcribe(tr_ref_male, "tr")
    tr_txt_zs125 = transcribe(tr_zs_wav125, "tr")
    tr_txt_ft125 = transcribe(tr_ft_wav125, "tr")

    # 6) Karsilastirma grafigi
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    axes[0].plot(val_steps, val_mel_hist, marker="o", color="#2563eb", lw=2, label=f"FT ({zs_mel125:.4f} -> {ft_mel125:.4f})")
    axes[0].axhline(zs_mel125, color="#94a3b8", ls="--", lw=1.2, label="Zero-Shot Taban")
    axes[0].set_title("JA Val Mel100 L1 (CFG 1.25)")
    axes[0].set_xlabel("Adim")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_steps, val_stft_hist, marker="o", color="#16a34a", lw=2, label=f"FT ({zs_stft125:.4f} -> {ft_stft125:.4f})")
    axes[1].axhline(zs_stft125, color="#94a3b8", ls="--", lw=1.2, label="Zero-Shot Taban")
    axes[1].set_title("JA Val MR-STFT (CFG 1.25)")
    axes[1].set_xlabel("Adim")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(val_steps, val_buzz_hist, marker="o", color="#dc2626", lw=2, label=f"Buzz93 ({zs_buzz125:+.2f} -> {ft_buzz125:+.2f} dB)")
    axes[2].axhline(compute_buzz93_db(ja_ref_wav), color="#0f172a", ls="--", lw=1.2, label="Gerçek Ref")
    axes[2].set_title("93.75 Hz Dalga+Zarf Buzz (dB)")
    axes[2].set_xlabel("Adim")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_2_noriko_bigvgan_ft_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 2 Adim 3.2: Noriko 20h BigVGAN v2 Dalga+Zarf FT",
        "gpu": gpu_name,
        "peak_vram_gb": round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2),
        "train_clips": len(train_items),
        "total_steps": step,
        "best_step": best_step,
        "skipped_nan": skipped_nan,
        "anti_comb_weight": args.anti_comb_weight,
        "ckpt_name": args.out_ckpt_name,
        "ckpt_mb": round(ckpt_mb, 2),
        "ja_val_clip": ja_cid,
        "ja_ref_buzz93_db": round(compute_buzz93_db(ja_ref_wav), 2),
        "ja_zs_cfg125": {
            "mel100": round(zs_mel125, 4),
            "mrstft": round(zs_stft125, 4),
            "buzz93_db": round(zs_buzz125, 2),
            "cer_pct": round(char_error_rate(ja_txt_ref, ja_txt_zs125) * 100.0, 2),
        },
        "ja_ft_cfg125": {
            "mel100": round(ft_mel125, 4),
            "mrstft": round(ft_stft125, 4),
            "buzz93_db": round(ft_buzz125, 2),
            "cer_pct": round(char_error_rate(ja_txt_ref, ja_txt_ft125) * 100.0, 2),
        },
        "ja_ft_cfg10": {
            "mel100": round(ft_mel10, 4),
            "mrstft": round(ft_stft10, 4),
            "buzz93_db": round(ft_buzz10, 2),
            "cer_pct": round(char_error_rate(ja_txt_ref, ja_txt_ft10) * 100.0, 2),
        },
        "tr_zeroshot_clip": args.tr_val_clip,
        "tr_zs_cfg125": {
            "cer_pct": round(char_error_rate(tr_txt_ref, tr_txt_zs125) * 100.0, 2),
            "wer_pct": round(word_error_rate(tr_txt_ref, tr_txt_zs125) * 100.0, 2),
            "buzz93_db": round(tr_zs_buzz125, 2),
            "text": tr_txt_zs125,
        },
        "tr_ft_cfg125": {
            "cer_pct": round(char_error_rate(tr_txt_ref, tr_txt_ft125) * 100.0, 2),
            "wer_pct": round(word_error_rate(tr_txt_ref, tr_txt_ft125) * 100.0, 2),
            "buzz93_db": round(tr_ft_buzz125, 2),
            "text": tr_txt_ft125,
        },
        "tr_ref_text": tr_txt_ref,
        "ja_ref_text": ja_txt_ref,
        "ja_ft125_text": ja_txt_ft125,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step3_2_noriko_bigvgan_ft_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    gd.upload_file(sum_p, args.drive_dst)
    print("\n=== FAZ 2 ADIM 3.2 NORIKO 20H BIGVGAN V2 DALGA+ZARF FT OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
