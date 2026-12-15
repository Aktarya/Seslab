#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 1: Noriko Kadin Ses Yolu (VTL 2.4.2 Geometrik Glottis) Yuksek Hassasiyetli Anatomi Kalibrasyonu
- 14 shard'lik 20 saatlik Noriko veri setinden cesitli bolumlerden 16 kalibrasyon klibi + gorulmemis validasyondan 4 test klibi secer.
- GPU uzerinde TensorTract2 + pyworld Harvest (100-500 Hz kadin F0) ile 30 motor yorungesi cikarir.
- 11 sabit fiziksel anatomi parametresini (4 Geometrik Glottis + 7 damak/cene/dis olcegi) kadin ses yolu sinirlarinda
  [0, 1] normalize uzayda 2000 turluk IPOP-CMA-ES ile (tum CPU cekirdeklerinde paralel /dev/shm iscileriyle) optimize eder.
- En iyi 15 aday anatomiyi 16 tam klip + 4 gorulmemis validasyon klibinde yeniden olcerek kuresel kazanani secer.
- Sonuc: noriko_opt.speaker (antalia_opt.speaker'a hic dokunulmaz!).
"""

import os
import sys
import json
import time
import wave
import shutil
import tarfile
import argparse
import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import pyworld as pw
from scipy.signal import resample_poly
import optuna
import torch
import torchaudio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

import vocaltractlab_cython as vtl
from tensortract2 import TensorTract2

optuna.logging.set_verbosity(optuna.logging.WARNING)

SR = 24000

# Kadin ses yolu (kisa vokal trakt + ince/kisa ses teli + tiz dinlenme F0) icin 11 fiziksel parametre siniri
PARAM_BOUNDS = {
    "RT": (0.18, 0.72),          # resting thickness
    "RL": (0.55, 1.55),          # resting length (kadin ses teli daha kisa)
    "RF0": (140.0, 320.0),       # resting F0 (kadin temel frekansi)
    "CL": (0.08, 0.45),          # chink/cord length
    "palate_x": (0.68, 1.05),    # damak X (vokal trakt uzunlugu)
    "palate_z": (0.70, 1.10),    # damak Z (genislik)
    "palate_h": (0.68, 1.15),    # damak yuksekligi
    "palate_angle": (0.75, 1.25),
    "jaw_x": (0.68, 1.05),       # cene X
    "jaw_h": (0.68, 1.15),       # cene yuksekligi
    "teeth_h": (0.68, 1.15),     # dis yuksekligi
}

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
    "# Step: 110 samples (~2.5 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis\n"
    "# Line 2: 19 tract\n"
    "#\n"
)


def denorm(u_dict):
    return {k: lo + u_dict[k] * (hi - lo) for k, (lo, hi) in PARAM_BOUNDS.items()}


def build_speaker_xml(base_spk_xml: str, out_xml_path: str, p: dict):
    root = ET.fromstring(base_spk_xml)
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            for pm in gm.findall("./static_params/param"):
                nm = pm.attrib.get("name")
                if nm in p:
                    pm.attrib["neutral"] = f"{p[nm]:.6f}"
    anat = root.find(".//anatomy")
    if anat is not None:
        for tag in anat.findall(".//palate/*"):
            if "x" in tag.attrib:
                tag.attrib["x"] = f"{float(tag.attrib['x']) * p['palate_x']:.4f}"
            if "z" in tag.attrib:
                tag.attrib["z"] = f"{float(tag.attrib['z']) * p['palate_z']:.4f}"
            if "palate_height" in tag.attrib:
                tag.attrib["palate_height"] = f"{float(tag.attrib['palate_height']) * p['palate_h']:.4f}"
            if "palate_angle_deg" in tag.attrib:
                tag.attrib["palate_angle_deg"] = f"{float(tag.attrib['palate_angle_deg']) * p['palate_angle']:.4f}"
            if "teeth_height" in tag.attrib:
                tag.attrib["teeth_height"] = f"{float(tag.attrib['teeth_height']) * p['teeth_h']:.4f}"
        for tag in anat.findall(".//jaw/*"):
            if "x" in tag.attrib:
                tag.attrib["x"] = f"{float(tag.attrib['x']) * p['jaw_x']:.4f}"
            if "jaw_height" in tag.attrib:
                tag.attrib["jaw_height"] = f"{float(tag.attrib['jaw_height']) * p['jaw_h']:.4f}"
            if "teeth_height" in tag.attrib:
                tag.attrib["teeth_height"] = f"{float(tag.attrib['teeth_height']) * p['teeth_h']:.4f}"
    ET.ElementTree(root).write(out_xml_path, encoding="utf-8", xml_declaration=True)


def load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_w = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_w == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    return y


def extract_true_f0_female(wav24: np.ndarray, n_out: int) -> np.ndarray:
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


def prepare_motor_clip(tt2, wav_path: str, out_mot_path: str, max_sec: float, t_info, g_info, sr_vtl: float):
    y, sr_in = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y[:, 0]
    if sr_in != SR:
        y = librosa.resample(y, orig_sr=sr_in, target_sr=SR)
    # Aktif konusma bolgesini ortadan sec (max_sec)
    target_n = int(max_sec * SR)
    if len(y) > target_n:
        st = (len(y) - target_n) // 2
        y = y[st:st + target_n]
    y = y / (np.max(np.abs(y)) + 1e-6) * 0.92
    trim_wav = out_mot_path.replace(".txt", "_ref.wav")
    sf.write(trim_wav, y, SR, subtype="PCM_16")

    m_list = tt2.speech_to_motor(trim_wav)
    m_obj = m_list[0] if isinstance(m_list, list) else m_list
    df = m_obj.series
    cols_lower = {c.lower(): c for c in df.columns}
    sr_m = float(getattr(m_obj, "sr", 400.9090909))
    n_in = len(df)
    n_out = max(10, int(round(n_in * (sr_vtl / sr_m)))) if abs(sr_m - sr_vtl) > 5.0 else n_in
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

    g_mat = np.stack([get_col(p["name"], p["standard"], float(p["min"]), float(p["max"]), G_ALIASES.get(p["name"])) for p in g_info], axis=1)
    t_mat = np.stack([get_col(p["name"], p["standard"], float(p["min"]), float(p["max"])) for p in t_info], axis=1)

    # Gercek kadin F0'ini pyworld Harvest ile yerine koy (VTL erkek F0'ina sapmasin)
    true_f0, med_f0 = extract_true_f0_female(y, n_out)
    for gi, p in enumerate(g_info):
        if p["name"].upper() in ("F0", "FUNDAMENTAL_FREQUENCY"):
            g_mat[:, gi] = np.clip(true_f0, float(p["min"]), float(p["max"]))

    with open(out_mot_path, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{n_out}\n")
        for i in range(n_out):
            f.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

    # Referans akustik ozellikleri (100-band Log-Mel + MFCC 1..13) onceden hesapla
    ref_mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000))
    ref_mfcc = librosa.feature.mfcc(S=ref_mel, n_mfcc=14)[1:]
    return {
        "mot_path": out_mot_path,
        "ref_wav": trim_wav,
        "ref_y": y,
        "ref_mel": ref_mel,
        "ref_mfcc": ref_mfcc,
        "med_f0_hz": med_f0,
        "dur_s": len(y) / SR,
    }


def clip_acoustic_loss(clip_info: dict, syn_y: np.ndarray) -> float:
    L = min(len(clip_info["ref_y"]), len(syn_y))
    if L < 2048:
        return 999.0
    sy = syn_y[:L]
    mx = float(np.max(np.abs(sy)))
    if mx < 1e-5 or not np.isfinite(mx):
        return 999.0
    sy = sy / mx
    sm = librosa.power_to_db(librosa.feature.melspectrogram(y=sy, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000))
    rm = clip_info["ref_mel"]
    T = min(rm.shape[1], sm.shape[1])
    mel_l1 = float(np.mean(np.abs(rm[:, :T] - sm[:, :T])))
    s_mfcc = librosa.feature.mfcc(S=sm[:, :T], n_mfcc=14)[1:]
    mfcc_l1 = float(np.mean(np.abs(clip_info["ref_mfcc"][:, :T] - s_mfcc)))
    # Yuksek frekans (formant / kadin parlakligi) egim uyumu (ust 40 mel bandi)
    hi_l1 = float(np.mean(np.abs(rm[60:, :T] - sm[60:, :T])))
    return 0.50 * mel_l1 + 0.35 * mfcc_l1 + 0.15 * hi_l1


def download_calibration_clips(gd, drive_folder: str, work_dir: str, n_train: int = 16, n_val: int = 4):
    """Drive'daki cesitli shard'lardan 16 egitim + 4 gorulmemis validasyon klibi ceker."""
    wav_dir = os.path.join(work_dir, "clips")
    os.makedirs(wav_dir, exist_ok=True)
    # 1) Validasyon tar'indan 4 klip
    val_tar = os.path.join(work_dir, "noriko_24k_val.tar")
    gd.download_file(drive_folder, "noriko_24k_val.tar", val_tar)
    val_wavs = []
    with tarfile.open(val_tar, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".wav")]
        step = max(1, len(members) // n_val)
        for m in members[::step][:n_val]:
            out_p = os.path.join(wav_dir, f"val_{os.path.basename(m.name)}")
            with tf.extractfile(m) as src_f, open(out_p, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            val_wavs.append(out_p)
    os.remove(val_tar)

    # 2) 4 farkli shard'dan (000, 004, 008, 012) dorder klip = 16 cesitli egitim klibi
    train_wavs = []
    shard_ids = [0, 4, 8, 12]
    per_shard = max(1, n_train // len(shard_ids))
    for sid in shard_ids:
        sname = f"noriko_24k_shard_{sid:03d}.tar"
        sp = os.path.join(work_dir, sname)
        gd.download_file(drive_folder, sname, sp)
        with tarfile.open(sp, "r") as tf:
            members = [m for m in tf.getmembers() if m.name.endswith(".wav")]
            # Klipleri farkli bolumlerden secmek icin esit aralikli ornekleme
            idxs = np.linspace(0, len(members) - 1, per_shard, dtype=int)
            for idx in idxs:
                m = members[idx]
                out_p = os.path.join(wav_dir, f"trn_s{sid:02d}_{os.path.basename(m.name)}")
                with tf.extractfile(m) as src_f, open(out_p, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                train_wavs.append(out_p)
        os.remove(sp)
    print(f"Klipler hazir: {len(train_wavs)} kalibrasyon + {len(val_wavs)} gorulmemis validasyon", flush=True)
    return train_wavs[:n_train], val_wavs[:n_val]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-dataset-folder", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-dst-folder", default="Projeler/Seslab/models/step1-noriko-anatomy")
    parser.add_argument("--n-trials", type=int, default=2000)
    parser.add_argument("--fast-clips", type=int, default=8)
    parser.add_argument("--full-clips", type=int, default=16)
    parser.add_argument("--val-clips", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=3.2)
    parser.add_argument("--max-minutes", type=float, default=55.0)
    parser.add_argument("--work-dir", default="/content/work_step1")
    parser.add_argument("--out-dir", default="/content/out_step1_noriko")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    n_cpus = os.cpu_count() or 4
    n_workers = min(12, max(2, n_cpus))
    print(f"Seslab Adim 1 (Noriko Kadin Anatomi) | n_trials={args.n_trials} | cpus={n_cpus} | workers={n_workers} | clips={args.fast_clips}/{args.full_clips}+{args.val_clips} val | clip_sec={args.clip_sec}", flush=True)

    # 1) Klipleri indir
    train_wavs, val_wavs = download_calibration_clips(gd, args.drive_dataset_folder, args.work_dir, args.full_clips, args.val_clips)

    # 2) TensorTract2 + pyworld Harvest ile 30 motor parametresi cikar
    print("=== FAZ 1: TensorTract2 + Kadin F0 (100-500 Hz) Motor Cikarimi ===", flush=True)
    tt2 = TensorTract2()
    t_info = vtl.get_param_info("tract")
    g_info = vtl.get_param_info("glottis")
    sr_vtl = float(vtl.get_constants()["sr_internal"])

    mot_dir = os.path.join(args.work_dir, "motors")
    os.makedirs(mot_dir, exist_ok=True)
    train_clips = []
    for i, wp in enumerate(train_wavs):
        ci = prepare_motor_clip(tt2, wp, os.path.join(mot_dir, f"trn_{i:02d}.txt"), args.clip_sec, t_info, g_info, sr_vtl)
        train_clips.append(ci)
    val_clips = []
    for i, wp in enumerate(val_wavs):
        ci = prepare_motor_clip(tt2, wp, os.path.join(mot_dir, f"val_{i:02d}.txt"), 6.0 if i == 0 else args.clip_sec, t_info, g_info, sr_vtl)
        val_clips.append(ci)
    del tt2
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    med_f0_all = float(np.median([c["med_f0_hz"] for c in train_clips]))
    print(f"Noriko medyan F0 = {med_f0_all:.1f} Hz | {len(train_clips)} egitim + {len(val_clips)} validasyon motoru hazir ({(time.perf_counter()-t0)/60:.1f} dk)", flush=True)

    # 3) Izole VTL worker paketleri (/dev/shm uzerinde sifir disk gecikmesi)
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_dirs = []
    worker_locks = [threading.Lock() for _ in range(n_workers)]
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        worker_dirs.append((wroot, os.path.join(wdest, "resources", "JD3.speaker")))

    with open(vtl.DEFAULT_SPEAKER_PATH, "r", encoding="utf-8") as f:
        base_spk_xml = f.read()

    def synth_batch_worker(wid: int, spk_xml_path: str, clips_list: list) -> float:
        wroot, wspk = worker_dirs[wid]
        shutil.copyfile(spk_xml_path, wspk)
        env = dict(os.environ)
        env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        pairs = []
        tmp_wavs = []
        for idx_c, ci in enumerate(clips_list):
            wout = os.path.join(args.work_dir, f"w{wid}_c{idx_c}_{threading.get_ident()}.wav")
            pairs.append((ci["mot_path"], wout))
            tmp_wavs.append(wout)
        # Tek Python subprocess icinde tum klipleri sentezle (subprocess acma maliyetini 8x dusurur!)
        py_code = (
            "import vocaltractlab_cython as vtl\n"
            + "\n".join(f"vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})" for m, w in pairs)
        )
        try:
            r_sub = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, timeout=240)
            if r_sub.returncode != 0:
                raise RuntimeError(f"VTL synth hata ({r_sub.returncode}): {(r_sub.stderr or r_sub.stdout)[-400:]}")
            losses = [clip_acoustic_loss(ci, load_wav_24k(w)) for ci, w in zip(clips_list, tmp_wavs)]
            return float(np.mean(losses))
        finally:
            for w in tmp_wavs:
                if os.path.exists(w):
                    os.remove(w)

    def synth_single(wid: int, spk_xml_path: str, mot_path: str, out_wav: str):
        wroot, wspk = worker_dirs[wid]
        shutil.copyfile(spk_xml_path, wspk)
        env = dict(os.environ)
        env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(mot_path)}, {json.dumps(out_wav)})"
        subprocess.run([sys.executable, "-c", cmd], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)

    # Baslangic JD3 kayiplari
    jd3_spk = os.path.join(args.work_dir, "jd3_orig.speaker")
    with open(jd3_spk, "w", encoding="utf-8") as f:
        f.write(base_spk_xml)

    def synth_batch_parallel(spk_xml_path: str, clips_list: list) -> float:
        chunks = [[] for _ in range(min(n_workers, len(clips_list)))]
        for idx_c, ci in enumerate(clips_list):
            chunks[idx_c % len(chunks)].append(ci)
        def _run_chunk(args_tup):
            wid, sub_clips = args_tup
            with worker_locks[wid]:
                return synth_batch_worker(wid, spk_xml_path, sub_clips), len(sub_clips)
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            res = list(ex.map(_run_chunk, [(i, ch) for i, ch in enumerate(chunks)]))
        tot_loss = sum(l * n for l, n in res)
        tot_n = sum(n for _, n in res)
        return float(tot_loss / max(1, tot_n))

    fast_subset = train_clips[:args.fast_clips]
    t_b0 = time.perf_counter()
    base_fast_loss = synth_batch_worker(0, jd3_spk, fast_subset)
    t_b1 = time.perf_counter()
    base_full_loss = synth_batch_parallel(jd3_spk, train_clips)
    base_val_loss = synth_batch_parallel(jd3_spk, val_clips)
    print(f"BASLANGIC JD3 (Erkek): fast8={base_fast_loss:.3f} ({t_b1-t_b0:.1f}s/1-core) | full16={base_full_loss:.3f} | val4={base_val_loss:.3f} ({time.perf_counter()-t_b1:.1f}s parallel)", flush=True)

    # 4) 2000 Turluk IPOP-CMA-ES Arama (12 cekirdek paralel)
    print(f"=== FAZ 2: {args.n_trials} Tur IPOP-CMA-ES Kadin Anatomi Optimizasyonu ({args.fast_clips} klip/tur) ===", flush=True)
    sampler = optuna.samplers.CmaEsSampler(seed=42, restart_strategy="ipop")
    study = optuna.create_study(direction="minimize", sampler=sampler)

    best_seen = [base_fast_loss]
    done_cnt = [0]
    cnt_lock = threading.Lock()
    deadline = t0 + args.max_minutes * 60.0

    def objective(trial):
        if time.perf_counter() > deadline:
            study.stop()
            return 999.0
        wid = trial.number % n_workers
        u = {k: trial.suggest_float(k, 0.0, 1.0) for k in PARAM_BOUNDS}
        p = denorm(u)
        tmp_spk = os.path.join(args.work_dir, f"spk_{trial.number}.speaker")
        build_speaker_xml(base_spk_xml, tmp_spk, p)
        with worker_locks[wid]:
            try:
                loss = synth_batch_worker(wid, tmp_spk, fast_subset)
            except Exception:
                loss = 999.0
            finally:
                if os.path.exists(tmp_spk):
                    os.remove(tmp_spk)
        with cnt_lock:
            done_cnt[0] += 1
            if loss < best_seen[0]:
                best_seen[0] = loss
            if done_cnt[0] % 100 == 0:
                el_m = (time.perf_counter() - t0) / 60.0
                print(f"  Tur {done_cnt[0]:4d}/{args.n_trials} | En Iyi (8 klip): {best_seen[0]:.4f} (JD3: {base_fast_loss:.4f}) | {el_m:.1f} dk", flush=True)
        return loss

    study.optimize(objective, n_trials=args.n_trials, n_jobs=n_workers, timeout=int(args.max_minutes * 60))

    # 5) En iyi 15 aday anatomiyi 16 tam klip + 4 gorulmemis validasyon klibinde dogrula!
    print("=== FAZ 3: En Iyi 15 Adayin 16 Tam Klip + 4 Gorulmemis Validasyon Dogrulamasi ===", flush=True)
    valid_trials = sorted([t for t in study.trials if t.value is not None and t.value < 900], key=lambda t: t.value)
    top_candidates = valid_trials[:15]

    best_full = 999.0
    best_p = None
    best_u = None
    best_val = 999.0
    cand_results = []
    for rank, tr in enumerate(top_candidates):
        p = denorm(tr.params)
        cspk = os.path.join(args.work_dir, f"cand_{rank}.speaker")
        build_speaker_xml(base_spk_xml, cspk, p)
        fl = synth_batch_parallel(cspk, train_clips)
        vl = synth_batch_parallel(cspk, val_clips)
        cand_results.append({"rank": rank + 1, "trial": tr.number, "fast8": round(tr.value, 4), "full16": round(fl, 4), "val4": round(vl, 4)})
        print(f"  Aday #{rank+1:2d} (trial {tr.number:4d}): fast8={tr.value:.4f} | full16={fl:.4f} | val4={vl:.4f}", flush=True)
        if fl < best_full:
            best_full = fl
            best_val = vl
            best_p = p
            best_u = tr.params
        if os.path.exists(cspk):
            os.remove(cspk)

    # 6) Kazanan noriko_opt.speaker kaydet + oncesi/sonrasi ornek sesler + grafik
    opt_spk_path = os.path.join(args.out_dir, "noriko_opt.speaker")
    build_speaker_xml(base_spk_xml, opt_spk_path, best_p)

    # Ilk gorulmemis validasyon klibinde (6 sn) once/sonra kiyaslama sesi
    v0 = val_clips[0]
    shutil.copy2(v0["ref_wav"], os.path.join(args.out_dir, "noriko_step1_ref_val.wav"))
    vtl_before_raw = os.path.join(args.work_dir, "vtl_before_44k.wav")
    vtl_after_raw = os.path.join(args.work_dir, "vtl_after_44k.wav")
    synth_single(0, jd3_spk, v0["mot_path"], vtl_before_raw)
    synth_single(0, opt_spk_path, v0["mot_path"], vtl_after_raw)
    y_bef = load_wav_24k(vtl_before_raw)
    y_aft = load_wav_24k(vtl_after_raw)
    sf.write(os.path.join(args.out_dir, "noriko_step1_vtl_once_jd3.wav"), y_bef / (np.max(np.abs(y_bef)) + 1e-6) * 0.9, SR, subtype="PCM_16")
    sf.write(os.path.join(args.out_dir, "noriko_step1_vtl_sonra_noriko.wav"), y_aft / (np.max(np.abs(y_aft)) + 1e-6) * 0.9, SR, subtype="PCM_16")

    # Grafik: Yakinsama + Oncesi/Sonrasi Spektral Zarf
    hist = [t.value for t in study.trials if t.value is not None and t.value < 900]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(hist, color="#2563eb", alpha=0.25, label="Deneme Kaybi (8 klip)")
    if hist:
        axes[0].plot(np.minimum.accumulate(hist), color="#dc2626", lw=2.2, label=f"En Iyi ({min(hist):.3f})")
    axes[0].axhline(base_fast_loss, color="#64748b", ls="--", label=f"JD3 Baslangic ({base_fast_loss:.3f})")
    axes[0].set_title(f"Noriko Adim 1: {len(hist)} Tur IPOP-CMA-ES Yakinsama")
    axes[0].set_xlabel("Deneme")
    axes[0].set_ylabel("Birlesik Mel100 + MFCC + HiFreq Kaybi")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Ortalama 100-band Mel profili (Gercek vs JD3 vs Noriko_opt)
    m_ref = np.mean(v0["ref_mel"], axis=1)
    m_bef = np.mean(librosa.power_to_db(librosa.feature.melspectrogram(y=y_bef/(np.max(np.abs(y_bef))+1e-6), sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000)), axis=1)
    m_aft = np.mean(librosa.power_to_db(librosa.feature.melspectrogram(y=y_aft/(np.max(np.abs(y_aft))+1e-6), sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000)), axis=1)
    axes[1].plot(m_ref, color="#0f172a", lw=2.2, label="Gercek Noriko (Val)")
    axes[1].plot(m_bef, color="#94a3b8", ls="--", lw=1.6, label=f"JD3 Erkek (val4={base_val_loss:.3f})")
    axes[1].plot(m_aft, color="#16a34a", lw=2.0, label=f"Noriko_opt (val4={best_val:.3f})")
    axes[1].set_title("Gorulmemis Validasyon Klibinde 100-Band Spektral Uyum")
    axes[1].set_xlabel("Mel Bandi (0 -> 12 kHz)")
    axes[1].set_ylabel("Ortalama dB")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step1_noriko_anatomy_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "speaker_file": "noriko_opt.speaker",
        "dataset": "dataset-20h-noriko",
        "method": f"IPOP-CMA-ES ([0,1] normalize, {n_workers} cekirdek, {args.fast_clips} klip/tur + Top-15 -> {args.full_clips} tam + {args.val_clips} val)",
        "trials_completed": len(hist),
        "noriko_median_f0_hz": round(med_f0_all, 1),
        "base_jd3_fast8": round(base_fast_loss, 4),
        "base_jd3_full16": round(base_full_loss, 4),
        "base_jd3_val4": round(base_val_loss, 4),
        "best_noriko_full16": round(best_full, 4),
        "best_noriko_val4": round(best_val, 4),
        "improvement_full16": round(base_full_loss - best_full, 4),
        "improvement_val4": round(base_val_loss - best_val, 4),
        "best_params_physical": {k: round(float(v), 4) for k, v in best_p.items()},
        "top5_candidates": cand_results[:5],
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step1_noriko_anatomy.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Drive'a yukle
    gd.upload_file(opt_spk_path, args.drive_dst_folder)
    gd.upload_file(sum_p, args.drive_dst_folder)
    print(f"[DRIVE OK] {args.drive_dst_folder}/noriko_opt.speaker", flush=True)
    print("\n=== ADIM 1 NORIKO ANATOMI OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
