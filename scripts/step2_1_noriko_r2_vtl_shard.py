#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 2.1 (Tur 2): Tam 20 Saatlik Noriko (6533 klip + 20 val)
Tur-1 W3 (400.909 Hz) Kadin Motorlari + YENI EN IYI ANATOMI (noriko_w02_r2_classic_opt.speaker) ile Gercek C++ VTL Sentez.
- Girdi: Drive Projeler/Seslab/datasets/dataset-20h-noriko/ (24 kHz ham WAV'lar)
- Motor Modeli: Drive Projeler/Seslab/models/step2-noriko-w3-400hz/noriko_tensortract_v2_1_400hz.pt
- Anatomi: results/noriko_w02_r2_classic_opt.speaker (WavLM-SV %83.74, Geometrik Glottis)
- Cozunurluk: Tam VTL ic fizik adimi sr_vtl = 44100/110 = 400.9090909 Hz (2.49433 ms)
- Cikti: Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz/ (eski init seti ASLA ezilmez!)
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import wave
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
)

SR = 24000
VTL_HEADER = (
    "# Motor series for VocalTractLab\n"
    "# Glottis + Vocal tract parameters\n"
    "# Step: 110 samples (~2.5 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis\n"
    "# Line 2: 19 tract\n"
    "#\n"
)


def parse_speaker_meta(speaker_path: str):
    root = ET.parse(speaker_path).getroot()
    g_info, t_info = [], []
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            for pm in gm.findall("./control_params/param"):
                g_info.append({
                    "name": pm.attrib["name"],
                    "min": float(pm.attrib["min"]),
                    "max": float(pm.attrib["max"]),
                    "standard": float(pm.attrib.get("neutral", pm.attrib.get("default", 0.0))),
                })
    for pm in root.findall(".//vocal_tract_model/control_params/param"):
        t_info.append({
            "name": pm.attrib["name"],
            "min": float(pm.attrib["min"]),
            "max": float(pm.attrib["max"]),
            "standard": float(pm.attrib.get("neutral", pm.attrib.get("default", 0.0))),
        })
    return g_info, t_info


def load_wav_24k_from_44k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_in = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_in == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    elif sr_in != SR:
        y = librosa.resample(y, orig_sr=sr_in, target_sr=SR).astype(np.float32)
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-id", required=True, help="val veya 000..013")
    parser.add_argument("--speaker", default="results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--work-dir", default="/tmp/work_r2_shard")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    import vocaltractlab_cython as vtl
    from gdrive_sync import GDriveClient

    gd = GDriveClient()
    if args.shard_id == "val":
        in_tar_name = "noriko_24k_val.tar"
        out_tar_name = "noriko_init_vtl_val.tar"
    else:
        in_tar_name = f"noriko_24k_shard_{args.shard_id}.tar"
        out_tar_name = f"noriko_init_vtl_shard_{args.shard_id}.tar"

    # Zaten Drive'da varsa atla (--force yoksa)
    if not args.force:
        existing = {x["name"] for x in gd.list_dir(args.drive_dst)}
        if out_tar_name in existing:
            print(f"[ATLANDI] {args.drive_dst}/{out_tar_name} zaten Drive'da mevcut.", flush=True)
            return

    if not os.path.isfile(args.speaker):
        raise FileNotFoundError(f"Speaker bulunamadi: {args.speaker}")

    g_info, t_info = parse_speaker_meta(args.speaker)
    print(f"=== TUR-2 SHARD {args.shard_id} | speaker={os.path.basename(args.speaker)} | workers={args.workers} ===", flush=True)

    # 1) W3 400.909Hz motor modelini yukle
    w3_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    ck = torch.load(w3_p, map_location="cpu", weights_only=False)
    sr_vtl = float(ck["sr_vtl"])
    m_mean = np.asarray(ck["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck["m_std"], dtype=np.float32)
    lo_30 = np.asarray(ck["lo_30"], dtype=np.float32)
    hi_30 = np.asarray(ck["hi_30"], dtype=np.float32)
    inv_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30)
    inv_net.load_state_dict(ck["state_dict"])
    inv_net.eval()
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    # 2) Ham ses shard'ini indir ve ac
    in_tar_p = os.path.join(args.work_dir, in_tar_name)
    gd.download_file(args.drive_src, in_tar_name, in_tar_p)
    wav_dir = os.path.join(args.work_dir, "wavs")
    mot_dir = os.path.join(args.work_dir, "mots")
    syn_dir = os.path.join(args.work_dir, "syns")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(mot_dir, exist_ok=True)
    os.makedirs(syn_dir, exist_ok=True)

    clips = []
    with tarfile.open(in_tar_p, "r") as tf:
        members = sorted([m for m in tf.getmembers() if m.name.endswith(".wav")], key=lambda x: x.name)
        for m in members:
            cid = os.path.splitext(os.path.basename(m.name))[0]
            wp = os.path.join(wav_dir, f"{cid}.wav")
            with tf.extractfile(m) as src_f, open(wp, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            clips.append((cid, wp))
    os.remove(in_tar_p)
    print(f"Shard {args.shard_id}: {len(clips)} klip indirildi ({(time.perf_counter()-t0)/60:.1f} dk)", flush=True)

    # 3) W3 400.909 Hz motor cikarimi (F0 kilidi yok)
    meta_map = {}
    for idx, (cid, wp) in enumerate(clips):
        y, sr_in = sf.read(wp, dtype="float32")
        if y.ndim > 1:
            y = y[:, 0]
        if sr_in != SR:
            y = librosa.resample(y, orig_sr=sr_in, target_sr=SR).astype(np.float32)
        n_vtl = max(20, int(round(len(y) * sr_vtl / float(SR))))
        mel_400, rms_400 = compute_400hz_audio_feats(y, n_vtl, sr_vtl)
        log_rms = ((np.log(rms_400.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
        feat81 = np.concatenate([mel_400.astype(np.float32), log_rms], axis=0)
        with torch.inference_mode():
            mn = inv_net(torch.from_numpy(feat81).unsqueeze(0)).squeeze(0).numpy()
        mp = np.clip(mn * m_std[:, None] + m_mean[:, None], lo_30[:, None], hi_30[:, None]).T  # (T_400, 30)
        g_mat = mp[:, :11]
        t_mat = mp[:, 11:]
        med_f0 = float(np.median(g_mat[:, 0][g_mat[:, 1] > 2000.0])) if np.any(g_mat[:, 1] > 2000.0) else float(np.median(g_mat[:, 0]))

        mp_path = os.path.join(mot_dir, f"{cid}.txt")
        with open(mp_path, "w", encoding="utf-8") as f:
            f.write(VTL_HEADER)
            f.write("Geometric glottis\n")
            f.write(f"{mp.shape[0]}\n")
            for i in range(mp.shape[0]):
                f.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
                f.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")
        meta_map[cid] = (y, mp.astype(np.float32), med_f0, mp_path, os.path.join(syn_dir, f"{cid}_44k.wav"))
        if (idx + 1) % 100 == 0 or (idx + 1) == len(clips):
            print(f"  Motor cikarimi: {idx+1}/{len(clips)} ({(time.perf_counter()-t0)/60:.1f} dk)", flush=True)

    del inv_net, ck

    # 4) Paralel gercek C++ VTL sentezi (noriko_w02_r2_classic_opt.speaker)
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    n_w = max(1, min(args.workers, len(clips)))
    worker_dirs = []
    for w in range(n_w):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        shutil.copyfile(args.speaker, os.path.join(wdest, "resources", "JD3.speaker"))
        worker_dirs.append(wroot)

    chunks = [[] for _ in range(n_w)]
    for idx, (cid, _) in enumerate(clips):
        chunks[idx % n_w].append((cid, meta_map[cid][3], meta_map[cid][4]))

    def run_worker(tup):
        wid, items = tup
        env = dict(os.environ)
        env["PYTHONPATH"] = worker_dirs[wid] + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        # 10'arli gruplar halinde sentezle (bellek & crash izolasyonu, genis timeout)
        for st in range(0, len(items), 10):
            sub = items[st:st + 10]
            py_code = (
                "import vocaltractlab_cython as vtl\n"
                + "\n".join(
                    f"try:\n  vtl.motor_file_to_audio_file({json.dumps(mp)}, {json.dumps(op)})\nexcept Exception as e:\n  print('SKIP', {json.dumps(cid)}, e)"
                    for cid, mp, op in sub
                )
            )
            try:
                subprocess.run([sys.executable, "-c", py_code], env=env, timeout=1800)
            except subprocess.TimeoutExpired:
                print(f"  [UYARI] Worker {wid} batch {st} zaman asimi, tekil fallback deneniyor...", flush=True)
                for cid, mp, op in sub:
                    if os.path.isfile(op) and os.path.getsize(op) >= 1000:
                        continue
                    one_code = f"import vocaltractlab_cython as vtl\nvtl.motor_file_to_audio_file({json.dumps(mp)}, {json.dumps(op)})"
                    try:
                        subprocess.run([sys.executable, "-c", one_code], env=env, timeout=300)
                    except Exception as e:
                        print(f"  [SKIP] {cid}: {e}", flush=True)
            if (st + len(sub)) % 40 == 0 or (st + len(sub)) == len(items):
                print(f"  VTL Worker {wid}: {st+len(sub)}/{len(items)} ({(time.perf_counter()-t0)/60:.1f} dk)", flush=True)

    with ThreadPoolExecutor(max_workers=n_w) as ex:
        list(ex.map(run_worker, list(enumerate(chunks))))

    # 5) .tar paketleme ve Drive'a yukleme
    out_tar_path = os.path.join(args.work_dir, out_tar_name)
    ok_cnt, skip_cnt, tot_sec = 0, 0, 0.0
    with tarfile.open(out_tar_path, "w") as tf_out:
        for cid, _ in clips:
            y_real, m30, med_f0, _, syn_p = meta_map[cid]
            if not os.path.isfile(syn_p) or os.path.getsize(syn_p) < 1000:
                skip_cnt += 1
                continue
            y_vtl = load_wav_24k_from_44k(syn_p)
            L = min(len(y_real), len(y_vtl))
            if L < 4800:
                skip_cnt += 1
                continue
            yr = y_real[:L]
            yv = y_vtl[:L]
            # RMS hizalama
            rms_r = float(np.sqrt(np.mean(yr ** 2)) + 1e-6)
            rms_v = float(np.sqrt(np.mean(yv ** 2)) + 1e-6)
            yv = yv * (rms_r / rms_v)
            pk = float(np.max(np.abs(yv)) + 1e-6)
            if pk > 0.96:
                yv = yv * (0.96 / pk)

            n_fr = max(10, int(round(L * (sr_vtl / float(SR)))))
            if m30.shape[0] > n_fr:
                m30_use = m30[:n_fr]
            elif m30.shape[0] < n_fr:
                pad = np.repeat(m30[-1:], n_fr - m30.shape[0], axis=0)
                m30_use = np.concatenate([m30, pad], axis=0)
            else:
                m30_use = m30

            buf = io.BytesIO()
            np.savez(
                buf,
                real_wav=np.clip(yr * 32767.0, -32768, 32767).astype(np.int16),
                vtl_wav=np.clip(yv * 32767.0, -32768, 32767).astype(np.int16),
                motor30=m30_use.astype(np.float32),
                sr_audio=np.int32(SR),
                sr_vtl=np.float64(sr_vtl),
                f0_med_hz=np.float32(med_f0),
            )
            raw_bytes = buf.getvalue()
            ti = tarfile.TarInfo(name=f"{cid}.npz")
            ti.size = len(raw_bytes)
            tf_out.addfile(ti, io.BytesIO(raw_bytes))
            ok_cnt += 1
            tot_sec += L / float(SR)

    gd.upload_file(out_tar_path, args.drive_dst)
    print(f"[DRIVE OK] {args.drive_dst}/{out_tar_name} | ok={ok_cnt} skip={skip_cnt} | {tot_sec/3600:.3f} saat | {(time.perf_counter()-t0)/60:.1f} dk", flush=True)

    if args.shard_id == "val":
        meta = {
            "dataset": "dataset-20h-noriko-vtl-r2-400hz",
            "speaker": os.path.basename(args.speaker),
            "motor_source": "noriko_tensortract_v2_1_400hz.pt (Round 1 W3)",
            "sr_audio": SR,
            "sr_vtl": sr_vtl,
            "step_ms": 1000.0 / sr_vtl,
            "glottis_model": "Geometric glottis",
            "g_names": [p["name"] for p in g_info],
            "g_lo": [float(p["min"]) for p in g_info],
            "g_hi": [float(p["max"]) for p in g_info],
            "t_names": [p["name"] for p in t_info],
            "t_lo": [float(p["min"]) for p in t_info],
            "t_hi": [float(p["max"]) for p in t_info],
        }
        mp_json = os.path.join(args.work_dir, "noriko_init_vtl_meta.json")
        with open(mp_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        gd.upload_file(mp_json, args.drive_dst)
        print(f"[DRIVE OK] {args.drive_dst}/noriko_init_vtl_meta.json", flush=True)


if __name__ == "__main__":
    main()
