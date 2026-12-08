#!/usr/bin/env python3
"""Seslab 5 Saatlik Veri Fabrikasi (Paralel Parca Ureticisi + DeepFilterNet 3 Tam Temizlik)."""

import argparse
import concurrent.futures
import glob
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HF_BASE = "https://huggingface.co/datasets/cloud0day3/antalia-voice-corpus/resolve/main"
DF_BIN_URL = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl"
SR_TARGET = 24000
HOP_LENGTH = 256

VTL_HEADER = (
    "# Motor series generated for VocalTractLab\n"
    "# Glottis + Vocal tract control parameters\n"
    "# Step size: 110 samples (~2.5 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis params\n"
    "# Line 2: 19 tract params\n"
    "#\n"
)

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

# Worker-local globals (initialized once per process)
_W_TT2 = None
_W_SR_VTL = None
_W_T_INFO = None
_W_G_INFO = None
_W_DF_BIN = None


def _init_worker(df_bin_path: str):
    global _W_TT2, _W_SR_VTL, _W_T_INFO, _W_G_INFO, _W_DF_BIN
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    import torchaudio

    torch.set_num_threads(2)

    def _sf_load(path, *args, **kwargs):
        data, sr_l = sf.read(str(path), dtype="float32")
        if data.ndim == 1:
            data = data[None, :]
        else:
            data = data.T
        return torch.from_numpy(data.copy()), int(sr_l)

    torchaudio.load = _sf_load

    import vocaltractlab_cython as vtl
    from tensortract2 import TensorTract2

    _W_SR_VTL = float(vtl.get_constants()["sr_internal"])
    _W_T_INFO = vtl.get_param_info("tract")
    _W_G_INFO = vtl.get_param_info("glottis")
    _W_TT2 = TensorTract2()
    _W_DF_BIN = df_bin_path


def _motor_df_to_arrays(motor_obj, n_frames_target=None):
    df = motor_obj.series
    cols_lower = {c.lower(): c for c in df.columns}
    sr_m = float(getattr(motor_obj, "sr", 400.9090909))
    n_in = len(df)
    n_out = n_frames_target if n_frames_target else (
        max(10, int(round(n_in * (_W_SR_VTL / sr_m)))) if abs(sr_m - _W_SR_VTL) > 5.0 else n_in
    )
    x_old = np.linspace(0.0, 1.0, n_in)
    x_new = np.linspace(0.0, 1.0, n_out)

    def get_col(name, default_val, lo, hi, aliases=None):
        for key in [name.lower()] + (aliases or []):
            if key in cols_lower:
                vals = df[cols_lower[key]].to_numpy(dtype=float)
                if n_out != n_in:
                    vals = np.interp(x_new, x_old, vals)
                return np.clip(vals, lo, hi)
        return np.full(n_out, float(default_val), dtype=float)

    g_mat = np.stack(
        [get_col(p["name"], p["standard"], float(p["min"]), float(p["max"]), G_ALIASES.get(p["name"])) for p in _W_G_INFO],
        axis=1,
    )
    t_mat = np.stack(
        [get_col(p["name"], p["standard"], float(p["min"]), float(p["max"])) for p in _W_T_INFO],
        axis=1,
    )
    return g_mat, t_mat


def _load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_w = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if sr_w == 44100:
        arr = resample_poly(arr, 80, 147).astype(np.float32)
    elif sr_w == 48000:
        arr = resample_poly(arr, 1, 2).astype(np.float32)
    elif sr_w != 24000:
        x_o = np.linspace(0, 1, len(arr))
        x_n = np.linspace(0, 1, int(round(len(arr) * 24000.0 / sr_w)))
        arr = np.interp(x_n, x_o, arr).astype(np.float32)
    return arr


def _write_wav_i16(path: str, arr: np.ndarray, sr: int):
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _process_one_clip(task):
    global_idx, wav_rel, chunk_idx, clips_dir, tmp_root = task
    pid = os.getpid()
    wdir = os.path.join(tmp_root, f"w_{pid}_{global_idx}")
    os.makedirs(wdir, exist_ok=True)
    tmp_48k = os.path.join(wdir, "in_48k.wav")
    df_out_dir = os.path.join(wdir, "df_out")
    tmp_clean = os.path.join(wdir, "clean_24k.wav")
    tmp_mot = os.path.join(wdir, "motor.txt")
    tmp_vtl = os.path.join(wdir, "vtl.wav")

    try:
        # 1) Ham ses dosyasini indir (2 denemeli)
        raw_bytes = None
        for _ in range(2):
            try:
                wreq = urllib.request.Request(f"{HF_BASE}/{wav_rel}", headers={"User-Agent": "Seslab-5h-Factory"})
                with urllib.request.urlopen(wreq, timeout=45) as wr:
                    raw_bytes = wr.read()
                break
            except Exception:
                time.sleep(1.0)
        if not raw_bytes:
            return ("fail", global_idx, "download")

        arr, sr_in = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if int(sr_in) != SR_TARGET:
            x_o = np.linspace(0, 1, len(arr))
            x_n = np.linspace(0, 1, int(round(len(arr) * SR_TARGET / float(sr_in))))
            arr = np.interp(x_n, x_o, arr).astype(np.float32)

        dur = len(arr) / float(SR_TARGET)
        if dur < 1.5 or dur > 18.0:
            return ("skip", global_idx, f"dur={dur:.2f}")

        # 2) DeepFilterNet 3 (Tam Temizlik, 48 kHz -> 24 kHz)
        os.makedirs(df_out_dir, exist_ok=True)
        arr_48k = resample_poly(arr, 2, 1).astype(np.float32)
        _write_wav_i16(tmp_48k, arr_48k, 48000)
        subprocess.run(
            [_W_DF_BIN, "-D", "-o", df_out_dir, tmp_48k],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        df_48k_path = os.path.join(df_out_dir, "in_48k.wav")
        clean_24k = _load_wav_24k(df_48k_path)[: len(arr)]
        clean_24k = clean_24k / (np.max(np.abs(clean_24k)) + 1e-6) * 0.95
        sf.write(tmp_clean, clean_24k, SR_TARGET)

        # 3) TensorTract2 -> 30 dinamik VTL parametresi (2.5 ms)
        m_list = _W_TT2.speech_to_motor(tmp_clean)
        m_obj = m_list[0] if isinstance(m_list, list) else m_list
        g_mat, t_mat = _motor_df_to_arrays(m_obj)

        with open(tmp_mot, "w", encoding="utf-8") as mf:
            mf.write(VTL_HEADER)
            mf.write("Geometric glottis\n")
            mf.write(f"{len(g_mat)}\n")
            for i in range(len(g_mat)):
                mf.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
                mf.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

        # 4) Izole subprocess ile optimize Pro speaker uzerinden VTL sentezi
        cmd = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(tmp_mot)}, {json.dumps(tmp_vtl)})"
        subprocess.run(
            [sys.executable, "-c", cmd],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )

        vtl_24k = _load_wav_24k(tmp_vtl)
        vtl_24k = vtl_24k / (np.max(np.abs(vtl_24k)) + 1e-6) * 0.95

        L = min(len(clean_24k), len(vtl_24k))
        if L < SR_TARGET:
            return ("skip", global_idx, "short_vtl")

        real_cut = clean_24k[:L]
        vtl_cut = vtl_24k[:L]
        n_mel_frames = L // HOP_LENGTH
        g_aligned, t_aligned = _motor_df_to_arrays(m_obj, n_frames_target=n_mel_frames)
        motor30 = np.concatenate([t_aligned, g_aligned], axis=1).astype(np.float16)

        clip_name = f"clip_c{chunk_idx}_{global_idx:04d}.npz"
        np.savez_compressed(
            os.path.join(clips_dir, clip_name),
            real_int16=np.clip(real_cut * 32767.0, -32768, 32767).astype(np.int16),
            vtl_int16=np.clip(vtl_cut * 32767.0, -32768, 32767).astype(np.int16),
            motor30_f16=motor30,
        )
        return (
            "ok",
            global_idx,
            {
                "file": clip_name,
                "source": wav_rel,
                "duration_sec": round(L / float(SR_TARGET), 3),
                "samples": int(L),
                "frames": int(n_mel_frames),
            },
        )
    except Exception as e:
        return ("fail", global_idx, str(e)[:120])
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def gh_api(method: str, url: str, gh_token: str, data=None, extra=None):
    h = {
        "Authorization": f"Bearer {gh_token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "Seslab-5h-Factory",
    }
    if extra:
        h.update(extra)
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-idx", type=int, required=True)
    parser.add_argument("--num-chunks", type=int, default=5)
    parser.add_argument("--release-tag", default="dataset-5h")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    gh_token = os.environ["GITHUB_TOKEN"]
    repo = os.environ["GITHUB_REPOSITORY"]

    work_dir = os.path.abspath(f"work_5h_c{args.chunk_idx}")
    clips_dir = os.path.join(work_dir, "clips")
    tmp_root = os.path.join(work_dir, "tmp")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(tmp_root, exist_ok=True)

    # 1) Pro speaker dosyasini aktif et
    import vocaltractlab_cython as vtl

    opt_spk = os.path.abspath("results/antalia_opt.speaker")
    if os.path.isfile(opt_spk):
        shutil.copyfile(opt_spk, vtl.DEFAULT_SPEAKER_PATH)
        print(f"[Chunk {args.chunk_idx}] Pro speaker aktif: {opt_spk}", flush=True)

    # 2) DeepFilterNet 3 tekli binary indir
    df_bin = os.path.abspath("deep-filter")
    if not os.path.isfile(df_bin):
        req = urllib.request.Request(DF_BIN_URL, headers={"User-Agent": "Seslab-5h-Factory"})
        with urllib.request.urlopen(req, timeout=90) as r, open(df_bin, "wb") as f:
            f.write(r.read())
        os.chmod(df_bin, os.stat(df_bin).st_mode | stat.S_IEXEC)
    print(f"[Chunk {args.chunk_idx}] DeepFilterNet 3 hazir.", flush=True)

    # 3) metadata.jsonl indir ve bu parcanin kliplerini sec (strided dagilim)
    meta_req = urllib.request.Request(f"{HF_BASE}/metadata.jsonl", headers={"User-Agent": "Seslab-5h-Factory"})
    with urllib.request.urlopen(meta_req, timeout=60) as r:
        meta_rows = [json.loads(ln) for ln in r.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]

    tasks = []
    for idx, row in enumerate(meta_rows):
        if idx % args.num_chunks != args.chunk_idx:
            continue
        wav_rel = row.get("file_name", "")
        if wav_rel:
            tasks.append((idx, wav_rel, args.chunk_idx, clips_dir, tmp_root))

    print(f"[Chunk {args.chunk_idx}/{args.num_chunks}] Toplam aday klip: {len(tasks)} (workers={args.workers})", flush=True)

    manifest = []
    acc_sec = 0.0
    failed = 0
    skipped = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(df_bin,),
    ) as ex:
        for done_i, res in enumerate(ex.map(_process_one_clip, tasks), 1):
            status, gidx, payload = res
            if status == "ok":
                manifest.append(payload)
                acc_sec += payload["duration_sec"]
            elif status == "skip":
                skipped += 1
            else:
                failed += 1
            if done_i % 25 == 0 or done_i == len(tasks):
                el_m = (time.perf_counter() - t0) / 60.0
                print(
                    f"[Chunk {args.chunk_idx}] {done_i}/{len(tasks)} | ok={len(manifest)} skip={skipped} fail={failed} | {acc_sec/60.0:.1f} dk ses | {el_m:.1f} dk",
                    flush=True,
                )

    if not manifest:
        raise RuntimeError(f"Chunk {args.chunk_idx}: hic klip islenemedi!")

    manifest_path = os.path.join(work_dir, f"manifest_c{args.chunk_idx}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "chunk_idx": args.chunk_idx,
                "num_chunks": args.num_chunks,
                "denoiser": "DeepFilterNet3 (0.5.6, full)",
                "speaker": "results/antalia_opt.speaker",
                "clips": len(manifest),
                "skipped": skipped,
                "failed": failed,
                "total_minutes": round(acc_sec / 60.0, 2),
                "items": manifest,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    asset_name = f"seslab_5h_chunk_{args.chunk_idx}.tar.gz"
    tar_path = os.path.join(work_dir, asset_name)
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(glob.glob(os.path.join(clips_dir, "*.npz"))):
            tf.add(p, arcname=os.path.join("clips", os.path.basename(p)))
        tf.add(manifest_path, arcname=os.path.basename(manifest_path))
        if os.path.isfile(opt_spk):
            tf.add(opt_spk, arcname="antalia_opt.speaker")

    tar_mb = os.path.getsize(tar_path) / (1024 * 1024)
    print(f"[Chunk {args.chunk_idx}] Paketlendi: {asset_name} ({tar_mb:.1f} MB)", flush=True)

    # 4) Release'e yukle (varsa eski ayni isimli asset'i sil)
    rel_url = f"https://api.github.com/repos/{repo}/releases/tags/{args.release_tag}"
    rel = json.loads(gh_api("GET", rel_url, gh_token).decode())
    for a in rel.get("assets", []):
        if a["name"] == asset_name:
            try:
                gh_api("DELETE", f"https://api.github.com/repos/{repo}/releases/assets/{a['id']}", gh_token)
            except Exception:
                pass

    upload_base = rel["upload_url"].split("{")[0]
    with open(tar_path, "rb") as f:
        tar_bytes = f.read()
    gh_api(
        "POST",
        f"{upload_base}?name={asset_name}",
        gh_token,
        data=tar_bytes,
        extra={"Content-Type": "application/gzip"},
    )
    el_m = (time.perf_counter() - t0) / 60.0
    print(f"[Chunk {args.chunk_idx}] TAMAMLANDI -> {args.release_tag}/{asset_name} ({len(manifest)} klip, {acc_sec/60.0:.1f} dk ses, {el_m:.1f} dk surdu)", flush=True)


if __name__ == "__main__":
    main()
