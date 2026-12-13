#!/usr/bin/env python3
"""
Seslab Adim 3a: dataset-5h-v21 Uretici (Shard Worker)
- 601 klibin kendi shard'ina dusen kismini (idx % num_shards == shard_idx) isler.
- Her klip icin:
  1) TR-TT v2.1 (W3) ile temiz 30 fiziksel motor parametresi (motor30) cikarir.
  2) Gercek C++ VTL 2.4.2 (antalia_opt.speaker, geometrik girtlak) ile 24 kHz WAV sentezler.
  3) train_flow_bigvgan.py ile %100 uyumlu .npz (real_int16, vtl_int16, motor30_f16) kaydeder.
  4) Shard'i .tar.gz olarak paketler.
"""

import argparse
import faulthandler
import json
import multiprocessing as mp
import os
import shutil
import sys
import tarfile
import time

import numpy as np
from scipy.signal import resample_poly
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, download_dataset
from train_vtl_surrogate_dagger import synth_vtl_geometric_rms
from train_turkish_tensortract_v1 import TurkishTensorTractNet
from train_turkish_tensortract_v2_whisper import (
    HOP_W,
    NMELS_W,
    compute_whisper_log_mel,
    extract_clean_prosody_16k,
)

_G_SPEAKER = None
_G_WORK_ROOT = None
_G_OUT_DIR = None
_G_T_LO = None
_G_T_HI = None
_G_G_LO = None
_G_G_HI = None
_G_SR_VTL = None


def _init_synth_worker(speaker_path, work_root, out_dir, t_lo, t_hi, g_lo, g_hi, sr_vtl):
    global _G_SPEAKER, _G_WORK_ROOT, _G_OUT_DIR, _G_T_LO, _G_T_HI, _G_G_LO, _G_G_HI, _G_SR_VTL
    import vocaltractlab_cython as vtl

    _G_SPEAKER = speaker_path
    _G_WORK_ROOT = work_root
    _G_OUT_DIR = out_dir
    _G_T_LO, _G_T_HI = t_lo, t_hi
    _G_G_LO, _G_G_HI = g_lo, g_hi
    _G_SR_VTL = sr_vtl
    shutil.copyfile(os.path.abspath(speaker_path), vtl.DEFAULT_SPEAKER_PATH)


def _synth_one_clip(task):
    """Tek klip icin gercek C++ VTL 2.4.2 sentezler ve yeni .npz kaydeder."""
    clip_name, real_int16, m30_100 = task
    stem = os.path.splitext(clip_name)[0]
    w_dir = os.path.join(_G_WORK_ROOT, f"w_{os.getpid()}_{stem}")
    os.makedirs(w_dir, exist_ok=True)
    try:
        dur_s = len(real_int16) / float(SR)
        # m30_100: [T_100, 30]
        vtl_wav = synth_vtl_geometric_rms(
            m30_100, dur_s, _G_SR_VTL, _G_T_LO, _G_T_HI, _G_G_LO, _G_G_HI,
            w_dir, stem, normalize_rms=True,
        )
        # Uzunluk esitle (real_int16 ile birebir ayni ornek sayisi)
        L = len(real_int16)
        if len(vtl_wav) >= L:
            vtl_wav = vtl_wav[:L]
        else:
            vtl_wav = np.pad(vtl_wav, (0, L - len(vtl_wav)), mode="constant")

        # Real RMS ile kabaca hizali, clipping olmayan int16
        vtl_i16 = np.clip(np.round(vtl_wav * 32767.0), -32767, 32767).astype(np.int16)

        # BigVGAN hop=256 kare sayisina (93.75 fps) dogrusal esle: [T_bv, 30]
        n_bv = max(1, L // 256)
        x_old = np.linspace(0.0, 1.0, len(m30_100))
        x_new = np.linspace(0.0, 1.0, n_bv)
        m30_bv = np.empty((n_bv, 30), dtype=np.float32)
        for c in range(30):
            m30_bv[:, c] = np.interp(x_new, x_old, m30_100[:, c])

        out_npz = os.path.join(_G_OUT_DIR, clip_name)
        np.savez_compressed(
            out_npz,
            real_int16=real_int16,
            vtl_int16=vtl_i16,
            motor30_f16=m30_bv.astype(np.float16),
        )
        return (clip_name, True, "")
    except Exception as e:
        return (clip_name, False, str(e))
    finally:
        shutil.rmtree(w_dir, ignore_errors=True)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default=os.path.join(os.path.dirname(SCRIPT_DIR), "results", "antalia_opt.speaker"))
    parser.add_argument("--surr-ckpt", required=True)
    parser.add_argument("--inv-ckpt", required=True)
    parser.add_argument("--data-dir", default="/tmp/raw_dataset_5h")
    parser.add_argument("--out-dir", default="/tmp/shard_out")
    parser.add_argument("--shard-idx", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    npz_out_dir = os.path.join(args.out_dir, "npz")
    work_root = os.path.join(args.out_dir, "vtl_tmp")
    os.makedirs(npz_out_dir, exist_ok=True)
    os.makedirs(work_root, exist_ok=True)

    import vocaltractlab_cython as vtl
    from transformers import WhisperFeatureExtractor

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

    # 1. Tum 601 klibi sirali indir ve kendi shard'ini sec
    all_npz = sorted(download_dataset(args.repo, args.dataset_tag, args.data_dir))
    my_files = [fp for i, fp in enumerate(all_npz) if (i % args.num_shards) == args.shard_idx]
    print(f"[Shard {args.shard_idx}/{args.num_shards}] Toplam {len(all_npz)} klipten {len(my_files)} klip secildi.", flush=True)

    # 2. TR-TT v2.1 (W3) ile tum shard kliplerinin temiz motor30 yorungelerini cikar (CPU ~5-10 sn)
    s_ck = torch.load(args.surr_ckpt, map_location="cpu", weights_only=False)
    m_mean = s_ck["m_mean"].astype(np.float32)
    m_std = s_ck["m_std"].astype(np.float32)
    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1)

    i_ck = torch.load(args.inv_ckpt, map_location="cpu", weights_only=False)
    inv_net = TurkishTensorTractNet(in_dim=83, out_dim=30, dim=384, n_layers=8, smooth_sigma=1.2).eval()
    inv_net.load_state_dict(i_ck["model"])

    fe = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    mel_filters = np.asarray(fe.mel_filters, dtype=np.float32)
    if mel_filters.shape[0] != NMELS_W:
        mel_filters = mel_filters.T.copy()

    tasks = []
    t_inv = time.time()
    with torch.inference_mode():
        for fp in my_files:
            d = np.load(fp)
            r_i16 = d["real_int16"].astype(np.int16)
            r24 = r_i16.astype(np.float32) / 32768.0
            r16 = resample_poly(r24, 2, 3).astype(np.float32)
            rmel_w = compute_whisper_log_mel(r16, mel_filters)
            n_w = rmel_w.shape[1]
            f0_c, vp_c, rms_c = extract_clean_prosody_16k(r16[:n_w * HOP_W], n_w, fmin=60.0, fmax=260.0)
            feat = np.concatenate([
                rmel_w,
                ((f0_c - 130.0) / 50.0)[None, :],
                vp_c[None, :],
                ((np.log(rms_c + 1e-4) + 4.5) / 2.0)[None, :],
            ], axis=0).astype(np.float32)
            m_raw = inv_net(torch.from_numpy(feat).unsqueeze(0))
            m_phys = torch.clamp(m_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
            m30_100 = m_phys.squeeze(0).numpy().T.astype(np.float32)  # [T_100, 30]
            tasks.append((os.path.basename(fp), r_i16, m30_100))

    print(f"[Shard {args.shard_idx}] TR-TT v2.1 motor30 cikarimi bitti ({len(tasks)} klip, {time.time() - t_inv:.1f} sn).", flush=True)

    # 3. Gercek C++ VTL 2.4.2 paralel sentezi
    n_workers = args.workers if args.workers > 0 else max(1, min(4, os.cpu_count() or 2))
    print(f"[Shard {args.shard_idx}] Gercek VTL 2.4.2 sentezi basliyor ({n_workers} cekirdek)...", flush=True)
    ctx = mp.get_context("spawn")
    ok_cnt, err_list = 0, []
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_synth_worker,
        initargs=(args.speaker, work_root, npz_out_dir, t_lo, t_hi, g_lo, g_hi, sr_vtl),
    ) as pool:
        for idx, (cname, ok, err) in enumerate(pool.imap_unordered(_synth_one_clip, tasks), 1):
            if ok:
                ok_cnt += 1
            else:
                err_list.append({"clip": cname, "error": err})
            if idx % 15 == 0 or idx == len(tasks):
                print(f"  [Shard {args.shard_idx}] {idx}/{len(tasks)} bitti | basarili={ok_cnt} | hata={len(err_list)} | {(time.time() - t0)/60.0:.1f} dk", flush=True)

    # 4. Shard tar.gz ve manifest yaz
    tar_path = os.path.join(args.out_dir, f"dataset_5h_v21_part_{args.shard_idx:02d}.tar.gz")
    npz_written = sorted([f for f in os.listdir(npz_out_dir) if f.endswith(".npz")])
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in npz_written:
            tf.add(os.path.join(npz_out_dir, fn), arcname=fn)

    meta = {
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "expected": len(tasks),
        "ok": ok_cnt,
        "errors": err_list,
        "tar_mb": round(os.path.getsize(tar_path) / (1024 * 1024), 2),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(os.path.join(args.out_dir, f"shard_{args.shard_idx:02d}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[Shard {args.shard_idx}] TAMAMLANDI:", json.dumps(meta, ensure_ascii=False), flush=True)
    if err_list:
        raise RuntimeError(f"Shard {args.shard_idx} icinde {len(err_list)} klip hata verdi!")


if __name__ == "__main__":
    main()
