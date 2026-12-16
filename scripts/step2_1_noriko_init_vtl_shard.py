#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 2.1: Tam 20 Saatlik Noriko (6533 klip + 20 val) Ilk Motor + Gercek C++ VTL Sentez Shard Isleyici
- Girdi: Drive Projeler/Seslab/datasets/dataset-20h-noriko/ (noriko_24k_shard_000..013.tar ve noriko_24k_val.tar)
- Anatomi: results/noriko_w02_opt.speaker (W02 MRI Kadin + 17-parametre kalibre, Geometrik Glottis)
- Cozunurluk: Tam VTL ic fizik adimi sr_vtl = 44100/110 = 400.9090909 Hz (2.49433 ms) — 10.67 ms dusurme YOK!
- Cikti: Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-init-400hz/ altina shard bazli .tar paketleri
  (her klipte real_wav int16@24k, vtl_wav int16@24k, motor30 float32@400.909Hz, sr_vtl, f0_med_hz).
"""

import os
import sys
import io
import json
import time
import wave
import shutil
import tarfile
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import pyworld as pw
from scipy.signal import resample_poly
import torch
import torchaudio

# Torchaudio / soundfile uyumlulugu
def _sf_load(path, *args, **kwargs):
    data, sr_l = sf.read(str(path), dtype="float32")
    if data.ndim == 1:
        data = data[None, :]
    else:
        data = data.T
    return torch.from_numpy(data.copy()), int(sr_l)

torchaudio.load = _sf_load
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda fn, *a, **kw: fn

import vocaltractlab_cython as vtl
from tensortract2 import TensorTract2

SR = 24000
G_ALIASES = {
    "F0": ["f0", "fundamental_frequency"],
    "PR": ["pr", "pressure", "lung_pressure"],
    "XB": ["xb", "x_bottom", "lower_displacement"],
    "XT": ["xt", "x_top", "upper_displacement"],
    "CA": ["ca", "chink_area"],
    "PL": ["pl", "lag", "phase_lag"],
    "RA": ["ra", "rel_amp", "relative_amplitude"],
    "DP": ["dp", "double_pulsing"],
    "PS": ["ps", "pulse_skewness"],
    "FL": ["fl", "flutter"],
    "AS": ["as", "aspiration_strength"],
}

VTL_HEADER = (
    "# Motor series for VocalTractLab\n"
    "# Glottis + Vocal tract parameters\n"
    "# Step: 110 samples (~2.49433 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis\n"
    "# Line 2: 19 tract\n"
    "#\n"
)


def extract_true_f0_female(wav24: np.ndarray, n_out: int):
    x64 = wav24.astype(np.float64)
    f0, t = pw.harvest(x64, SR, f0_floor=100.0, f0_ceil=500.0, frame_period=5.0)
    f0 = pw.stonemask(x64, f0, t, SR)
    voiced = f0 > 80.0
    if np.sum(voiced) >= 5:
        med_f0 = float(np.median(f0[voiced]))
        idx = np.arange(len(f0))
        f0_interp = np.interp(idx, idx[voiced], f0[voiced])
    else:
        med_f0 = 220.0
        f0_interp = np.full(len(f0), med_f0, dtype=np.float64)
    f0_out = np.interp(np.linspace(0.0, 1.0, n_out), np.linspace(0.0, 1.0, len(f0_interp)), f0_interp)
    return np.clip(f0_out, 100.0, 480.0), med_f0


def read_vtl_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_w = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_w == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    return y


def write_motor_file(mot_path: str, m30: np.ndarray):
    n_out = m30.shape[0]
    with open(mot_path, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{n_out}\n")
        for i in range(n_out):
            f.write(" ".join(f"{v:.5g}" for v in m30[i, :11]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in m30[i, 11:]) + "\n")


def synth_chunk_subprocess(wroot: str, pairs: list):
    """Tek alt-surec icinde bir grup (mot_path, wav_out) ciftini C++ VTL ile sentezler."""
    env = dict(os.environ)
    env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    lines = ["import vocaltractlab_cython as vtl"]
    for m, w in pairs:
        lines.append(
            f"try:\n"
            f"    vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})\n"
            f"except Exception as e:\n"
            f"    print('SKIP_CLIP', {json.dumps(m)}, e)\n"
        )
    py_code = "\n".join(lines)
    r = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        # Eger tek bir klip SIGSEGV verirse, tek tek dene ki diger klipler kurtulsun
        for m, w in pairs:
            c1 = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})"
            subprocess.run([sys.executable, "-c", c1], env=env, capture_output=True, text=True, timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-id", required=True, help="000..013 veya val")
    parser.add_argument("--speaker", default="results/noriko_w02_opt.speaker")
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-init-400hz")
    parser.add_argument("--work-dir", default="/tmp/work_s21")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    if args.shard_id == "val":
        in_tar_name = "noriko_24k_val.tar"
        out_tar_name = "noriko_init_vtl_val.tar"
    else:
        sid = f"{int(args.shard_id):03d}"
        in_tar_name = f"noriko_24k_shard_{sid}.tar"
        out_tar_name = f"noriko_init_vtl_shard_{sid}.tar"

    # Resume / skip kontrolu
    if not args.force:
        existing = gd.list_dir(args.drive_dst)
        if any(f["name"] == out_tar_name for f in existing):
            print(f"[ATLANDI - ZATEN VAR] {args.drive_dst}/{out_tar_name}", flush=True)
            return

    if not os.path.isfile(args.speaker):
        raise FileNotFoundError(f"Speaker dosyasi bulunamadi: {args.speaker}")

    # 1) Kaynak tar dosyasini indir ve WAV'lari cikar
    in_tar_path = os.path.join(args.work_dir, in_tar_name)
    wav_dir = os.path.join(args.work_dir, "wavs")
    mot_dir = os.path.join(args.work_dir, "motors")
    vtl_dir = os.path.join(args.work_dir, "vtl_wavs")
    for d in (wav_dir, mot_dir, vtl_dir):
        os.makedirs(d, exist_ok=True)

    print(f"=== ADIM 2.1 SHARD [{args.shard_id}] | {in_tar_name} indiriliyor ===", flush=True)
    gd.download_file(args.drive_src, in_tar_name, in_tar_path)
    wav_paths = []
    with tarfile.open(in_tar_path, "r") as tf:
        for m in sorted(tf.getmembers(), key=lambda x: x.name):
            if m.name.endswith(".wav"):
                out_p = os.path.join(wav_dir, os.path.basename(m.name))
                with tf.extractfile(m) as sf_in, open(out_p, "wb") as sf_out:
                    shutil.copyfileobj(sf_in, sf_out)
                wav_paths.append(out_p)
    os.remove(in_tar_path)
    print(f"Toplam klip: {len(wav_paths)} | Anatomi: {args.speaker}", flush=True)

    # 2) Izole VTL worker paketlerini noriko_w02_opt.speaker ile kur
    n_workers = max(1, min(args.workers, os.cpu_count() or 4))
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_roots = []
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        shutil.copyfile(args.speaker, os.path.join(wdest, "resources", "JD3.speaker"))
        worker_roots.append(wroot)

    t_info = vtl.get_param_info("tract")
    g_info = vtl.get_param_info("glottis")
    sr_vtl = float(vtl.get_constants()["sr_internal"])  # 400.90909090909093 Hz (2.49433 ms)
    print(f"VTL dogal motor ornekleme hizi: sr_vtl = {sr_vtl:.7f} Hz ({1000.0/sr_vtl:.5f} ms/kare)", flush=True)

    # 3) TensorTract2 (CPU 4-thread) ile 30 motor cikarimi (400.909 Hz)
    torch.set_num_threads(n_workers)
    tt2 = TensorTract2()
    t_tt0 = time.perf_counter()
    raw_items = []
    for idx, wp in enumerate(wav_paths):
        cid = os.path.splitext(os.path.basename(wp))[0]
        y, sr_in = sf.read(wp, dtype="float32")
        if y.ndim > 1:
            y = y[:, 0]
        if sr_in != SR:
            y = resample_poly(y, SR, sr_in).astype(np.float32)
        n_vtl_exact = max(10, int(round(len(y) * (sr_vtl / float(SR)))))

        m_list = tt2.speech_to_motor(wp)
        m_obj = m_list[0] if isinstance(m_list, list) else m_list
        df = m_obj.series
        cols_lower = {c.lower(): c for c in df.columns}
        n_in = len(df)
        x_old = np.linspace(0.0, 1.0, n_in)
        x_new = np.linspace(0.0, 1.0, n_vtl_exact)

        def get_col(name, default_val, lo, hi, aliases=None):
            for key in [name.lower()] + (aliases or []):
                if key in cols_lower:
                    vals = df[cols_lower[key]].to_numpy(dtype=np.float32)
                    if n_vtl_exact != n_in:
                        vals = np.interp(x_new, x_old, vals).astype(np.float32)
                    return np.clip(vals, lo, hi)
            return np.full(n_vtl_exact, float(default_val), dtype=np.float32)

        g_mat = np.stack([get_col(p["name"], p["standard"], float(p["min"]), float(p["max"]), G_ALIASES.get(p["name"])) for p in g_info], axis=1)
        t_mat = np.stack([get_col(p["name"], p["standard"], float(p["min"]), float(p["max"])) for p in t_info], axis=1)
        m30 = np.concatenate([g_mat, t_mat], axis=1).astype(np.float32)
        raw_items.append((cid, y, m30))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(wav_paths):
            print(f"  [TensorTract2] {idx+1:4d}/{len(wav_paths)} | {(time.perf_counter()-t_tt0)/60:.1f} dk", flush=True)
    del tt2

    # 4) Paralel pyworld Harvest kadin F0 (100-500 Hz) + motor dosyasi yazimi
    t_f0 = time.perf_counter()
    f0_idx = next(gi for gi, p in enumerate(g_info) if p["name"].upper() in ("F0", "FUNDAMENTAL_FREQUENCY"))
    f0_lo, f0_hi = float(g_info[f0_idx]["min"]), float(g_info[f0_idx]["max"])

    def _f0_and_write(item):
        cid, y, m30 = item
        true_f0, med_f0 = extract_true_f0_female(y, m30.shape[0])
        m30[:, f0_idx] = np.clip(true_f0, f0_lo, f0_hi).astype(np.float32)
        mp = os.path.join(mot_dir, f"{cid}.txt")
        vp = os.path.join(vtl_dir, f"{cid}.wav")
        write_motor_file(mp, m30)
        return (cid, y, m30, med_f0, mp, vp)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        prepped = list(ex.map(_f0_and_write, raw_items))
    print(f"  [pyworld F0 + Motor TXT] {len(prepped)} klip hazir ({(time.perf_counter()-t_f0)/60:.1f} dk)", flush=True)

    # 5) Paralel C++ VTL 2.4.2 Sentez (noriko_w02_opt.speaker, 12'li mini-batch'ler halinde)
    t_v0 = time.perf_counter()
    all_pairs = [(it[4], it[5]) for it in prepped]
    # 12 kliplik parcalara bolup worker havuzuna dagit
    batch_sz = 12
    batches = [all_pairs[i:i + batch_sz] for i in range(0, len(all_pairs), batch_sz)]
    worker_queues = [[] for _ in range(n_workers)]
    for bi, b in enumerate(batches):
        worker_queues[bi % n_workers].append(b)

    done_vtl = [0]
    def _run_worker(wid):
        wroot = worker_roots[wid]
        for b in worker_queues[wid]:
            synth_chunk_subprocess(wroot, b)
            done_vtl[0] += len(b)
            if done_vtl[0] % 60 < batch_sz or done_vtl[0] >= len(all_pairs):
                print(f"  [C++ VTL Sentez] ~{min(done_vtl[0], len(all_pairs)):4d}/{len(all_pairs)} | {(time.perf_counter()-t_v0)/60:.1f} dk", flush=True)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(_run_worker, range(n_workers)))

    # 6) .npz olarak tek .tar shard'ina paketle ve Drive'a yukle
    out_tar_path = os.path.join(args.work_dir, out_tar_name)
    ok_cnt = 0
    skip_cnt = 0
    tot_sec = 0.0
    with tarfile.open(out_tar_path, "w") as tf_out:
        for cid, y_real, m30, med_f0, mp, vp in prepped:
            if not os.path.isfile(vp) or os.path.getsize(vp) < 2048:
                skip_cnt += 1
                continue
            y_vtl = read_vtl_wav_24k(vp)
            L = min(len(y_real), len(y_vtl))
            if L < int(0.4 * SR):
                skip_cnt += 1
                continue
            yr = y_real[:L]
            yv = y_vtl[:L]
            # VTL ciktisini gercek sesin RMS'ine hizala (clip onleyerek)
            rms_r = float(np.sqrt(np.mean(yr ** 2)) + 1e-6)
            rms_v = float(np.sqrt(np.mean(yv ** 2)) + 1e-6)
            yv = yv * (rms_r / rms_v)
            pk = float(np.max(np.abs(yv)) + 1e-6)
            if pk > 0.98:
                yv = yv * (0.98 / pk)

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

    # Val shard isinde meta json'u da yukle
    if args.shard_id == "val":
        meta = {
            "dataset": "dataset-20h-noriko-vtl-init-400hz",
            "speaker": os.path.basename(args.speaker),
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
