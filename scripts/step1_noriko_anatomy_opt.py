#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 1 (v2 - Resmi MRI Kadin W02 + Tam 17 Parametreli Anatomi):
- Baslangic noktasi: Resmi VTL 2.4 MRI kadin anatomisi (W02_female_base.speaker).
- 14 shard'lik 20 saatlik Noriko veri setinden cesitli bolumlerden 16 kalibrasyon + 4 gorulmemis validasyon klibi secer.
- GPU uzerinde TensorTract2 + pyworld Harvest (100-500 Hz kadin F0) ile 30 motor yorungesi cikarir.
- Tum 17 fiziksel anatomi parametresini (4 Geometrik Glottis + 4 Damak + 3 Cene/Dis + 2 Bogaz/Pharynx +
  2 Girtlak/Epiglotis + 2 Dil/Velum/Dudak/Burun) [0, 1] normalize uzayda IPOP-CMA-ES ile optimize eder.
- En iyi 15 aday anatomiyi 16 tam klip + 4 gorulmemis validasyon klibinde paralel dogrular.
- Sonuc: noriko_w02_opt.speaker (antalia_opt.speaker ve onceki noriko_opt.speaker'a hic dokunulmaz!).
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

# Resmi MRI kadin W02 uzerinde TUM 17 fiziksel anatomi parametresi (4 glottis + 13 tam ses yolu organi)
PARAM_BOUNDS = {
    # 1-4: Geometrik Glottis (Ses teli)
    "RT": (0.22, 0.65),              # Rest thickness (W02: 0.40)
    "RL": (0.70, 1.50),              # Rest length (W02: 1.20)
    "RF0": (160.0, 300.0),           # Rest F0 (W02: 220.0)
    "CL": (0.10, 0.45),              # Chink length (W02: 0.30)
    # 5-8: Damak (Palate)
    "palate_x": (0.82, 1.18),        # Damak uzunlugu X
    "palate_z": (0.82, 1.18),        # Damak genisligi Z
    "palate_h": (0.82, 1.18),        # Damak kubbe yuksekligi
    "palate_angle": (0.85, 1.15),    # Damak acisi
    # 9-11: Cene ve Disler (Jaw & Teeth)
    "jaw_x": (0.82, 1.18),           # Cene uzunlugu X
    "jaw_h": (0.82, 1.18),           # Cene yuksekligi
    "teeth_h": (0.82, 1.18),         # Dis yuksekligi
    # 12-13: Bogaz / Yutak (Pharynx & Subglottal)
    "pharynx_depth": (0.82, 1.18),   # Bogaz ust/alt derinlik ve yan genislik
    "pharynx_y": (0.84, 1.16),       # Bogaz dikey uzunluk + subglottal + top_rib_y
    # 14-15: Girtlak ve Epiglotis (Larynx)
    "larynx_scale": (0.82, 1.18),    # Girtlak boslugu derinlik + narrow/wide kontur
    "epiglottis_scale": (0.82, 1.18),# Epiglotis genislik/yukseklik/derinlik
    # 16-17: Dil/Velum/Dudak & Burun/Piriform Bosluk
    "tongue_scale": (0.84, 1.16),    # Dil govde/uc yaricapi + velum uvula + dudak genisligi
    "cavity_scale": (0.84, 1.16),    # Burun boslugu uzunlugu + piriform fossa
}

W02_CENTER_PHYS = {
    "RT": 0.40, "RL": 1.20, "RF0": 220.0, "CL": 0.30,
    "palate_x": 1.0, "palate_z": 1.0, "palate_h": 1.0, "palate_angle": 1.0,
    "jaw_x": 1.0, "jaw_h": 1.0, "teeth_h": 1.0,
    "pharynx_depth": 1.0, "pharynx_y": 1.0,
    "larynx_scale": 1.0, "epiglottis_scale": 1.0,
    "tongue_scale": 1.0, "cavity_scale": 1.0,
}

assert len(PARAM_BOUNDS) == 17, f"Expected 17 params, got {len(PARAM_BOUNDS)}"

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


def norm01(p_dict):
    return {k: float(np.clip((p_dict[k] - lo) / (hi - lo), 0.0, 1.0)) for k, (lo, hi) in PARAM_BOUNDS.items()}


def _scale_attr(elem, key: str, factor: float):
    if elem is not None and key in elem.attrib:
        elem.attrib[key] = f"{float(elem.attrib[key]) * factor:.4f}"


def _scale_points_str(points_str: str, factor: float) -> str:
    vals = [float(tok) * factor for tok in points_str.strip().split()]
    return " ".join(f"{v:.4g}" for v in vals) + " "


def build_speaker_xml(base_spk_xml: str, out_xml_path: str, p: dict):
    root = ET.fromstring(base_spk_xml)
    # 1-4: Geometric glottis static params
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            gm.attrib["selected"] = "1"
            for pm in gm.findall("./static_params/param"):
                nm = pm.attrib.get("name")
                if nm in p:
                    pm.attrib["neutral"] = f"{p[nm]:.6f}"
        else:
            gm.attrib["selected"] = "0"

    anat = root.find(".//anatomy")
    if anat is not None:
        # 5-8: Palate (+ teeth_h)
        for tag in anat.findall("./palate/*"):
            _scale_attr(tag, "x", p["palate_x"])
            _scale_attr(tag, "z", p["palate_z"])
            _scale_attr(tag, "palate_height", p["palate_h"])
            _scale_attr(tag, "palate_angle_deg", p["palate_angle"])
            _scale_attr(tag, "teeth_height", p["teeth_h"])

        # 9-11: Jaw (+ teeth_h)
        jaw = anat.find("./jaw")
        if jaw is not None:
            _scale_attr(jaw, "fulcrum_x", p["jaw_x"])
            _scale_attr(jaw, "rest_pos_y", p["jaw_h"])
            for tag in jaw:
                _scale_attr(tag, "x", p["jaw_x"])
                _scale_attr(tag, "jaw_height", p["jaw_h"])
                _scale_attr(tag, "teeth_height", p["teeth_h"])

        # 12-13: Pharynx & Subglottal cavity
        ph = anat.find("./pharynx")
        if ph is not None:
            _scale_attr(ph, "upper_depth", p["pharynx_depth"])
            _scale_attr(ph, "lower_depth", p["pharynx_depth"])
            _scale_attr(ph, "back_side_width", p["pharynx_depth"])
            _scale_attr(ph, "top_rib_y", p["pharynx_y"])
            _scale_attr(ph, "fulcrum_y", p["pharynx_y"])
        subg = anat.find("./subglottal_cavity")
        if subg is not None:
            _scale_attr(subg, "length", p["pharynx_y"])

        # 14-15: Larynx & Epiglottis
        lx = anat.find("./larynx")
        if lx is not None:
            _scale_attr(lx, "upper_depth", p["larynx_scale"])
            _scale_attr(lx, "lower_depth", p["larynx_scale"])
            for sub_nm in ("narrow", "wide"):
                sub = lx.find(f"./{sub_nm}")
                if sub is not None and "points" in sub.attrib:
                    sub.attrib["points"] = _scale_points_str(sub.attrib["points"], p["larynx_scale"])
            _scale_attr(lx, "epiglottis_width", p["epiglottis_scale"])
            _scale_attr(lx, "epiglottis_height", p["epiglottis_scale"])
            _scale_attr(lx, "epiglottis_depth", p["epiglottis_scale"])

        # 16: Tongue, Velum uvula & Lips
        tg = anat.find("./tongue")
        if tg is not None:
            _scale_attr(tg.find("./tip"), "radius", p["tongue_scale"])
            body = tg.find("./body")
            _scale_attr(body, "radius_x", p["tongue_scale"])
            _scale_attr(body, "radius_y", p["tongue_scale"])
        vel = anat.find("./velum")
        if vel is not None:
            _scale_attr(vel, "uvula_width", p["tongue_scale"])
            _scale_attr(vel, "uvula_height", p["tongue_scale"])
            _scale_attr(vel, "uvula_depth", p["tongue_scale"])
        lips = anat.find("./lips")
        if lips is not None:
            _scale_attr(lips, "width", p["tongue_scale"])

        # 17: Nasal cavity & Piriform fossa
        nas = anat.find("./nasal_cavity")
        if nas is not None:
            _scale_attr(nas, "length", p["cavity_scale"])
        pir = anat.find("./piriform_fossa")
        if pir is not None:
            _scale_attr(pir, "length", p["cavity_scale"])
            _scale_attr(pir, "volume", p["cavity_scale"])

    ET.ElementTree(root).write(out_xml_path, encoding="utf-8", xml_declaration=True)


def load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_w = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_w == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    return y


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


def prepare_motor_clip(tt2, wav_path: str, out_mot_path: str, max_sec: float, t_info, g_info, sr_vtl: float):
    y, sr_in = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y[:, 0]
    if sr_in != SR:
        y = librosa.resample(y, orig_sr=sr_in, target_sr=SR)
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
    sy = sy / mx * 0.92
    sm = librosa.power_to_db(librosa.feature.melspectrogram(y=sy, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000))
    rm = clip_info["ref_mel"]
    T = min(rm.shape[1], sm.shape[1])
    rm_t, sm_t = rm[:, :T], sm[:, :T]
    # 1) Standart Mel100 (siddet + spektral egim korunur)
    mel_l1 = float(np.mean(np.abs(rm_t - sm_t)))
    # 2) Ortalama merkezlenmis spektral sekil (saf formant / tini uyumu)
    rm_shape = rm_t - np.mean(rm_t, axis=0, keepdims=True)
    sm_shape = sm_t - np.mean(sm_t, axis=0, keepdims=True)
    shape_l1 = float(np.mean(np.abs(rm_shape - sm_shape)))
    # 3) MFCC 1..13 (ses yolu zarf sekli)
    s_mfcc = librosa.feature.mfcc(S=sm_t, n_mfcc=14)[1:]
    mfcc_l1 = float(np.mean(np.abs(clip_info["ref_mfcc"][:, :T] - s_mfcc)))
    # 4) Yuksek frekans formant / parlaklik uyumu (ust 40 mel bandi)
    hi_l1 = float(np.mean(np.abs(rm_t[60:, :] - sm_t[60:, :])))
    return 0.35 * mel_l1 + 0.25 * shape_l1 + 0.25 * mfcc_l1 + 0.15 * hi_l1


def download_calibration_clips(gd, drive_folder: str, work_dir: str, n_train: int = 16, n_val: int = 4):
    wav_dir = os.path.join(work_dir, "clips")
    os.makedirs(wav_dir, exist_ok=True)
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

    train_wavs = []
    shard_ids = [0, 4, 8, 12]
    per_shard = max(1, n_train // len(shard_ids))
    for sid in shard_ids:
        sname = f"noriko_24k_shard_{sid:03d}.tar"
        sp = os.path.join(work_dir, sname)
        gd.download_file(drive_folder, sname, sp)
        with tarfile.open(sp, "r") as tf:
            members = [m for m in tf.getmembers() if m.name.endswith(".wav")]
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
    parser.add_argument("--drive-dst-folder", default="Projeler/Seslab/models/step1-noriko-w02-17p")
    parser.add_argument("--base-speaker", default="/content/Seslab/results/W02_female_base.speaker")
    parser.add_argument("--n-trials", type=int, default=1500)
    parser.add_argument("--fast-clips", type=int, default=8)
    parser.add_argument("--full-clips", type=int, default=16)
    parser.add_argument("--val-clips", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=2.5)
    parser.add_argument("--max-minutes", type=float, default=110.0)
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
    print(
        f"Seslab Adim 1 v2 (W02 MRI Kadin + 17 Parametre) | n_trials={args.n_trials} | "
        f"cpus={n_cpus} | workers={n_workers} | clips={args.fast_clips}/{args.full_clips}+{args.val_clips} val | clip_sec={args.clip_sec}",
        flush=True,
    )

    if not os.path.isfile(args.base_speaker):
        raise FileNotFoundError(f"Resmi W02 taban dosyasi bulunamadi: {args.base_speaker}")
    with open(args.base_speaker, "r", encoding="utf-8") as f:
        base_spk_xml = f.read()
    with open(vtl.DEFAULT_SPEAKER_PATH, "r", encoding="utf-8") as f:
        jd3_spk_xml = f.read()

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

    # 3) Izole VTL worker paketleri
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_dirs = []
    worker_locks = [threading.Lock() for _ in range(n_workers)]
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        worker_dirs.append((wroot, os.path.join(wdest, "resources", "JD3.speaker")))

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

    def synth_single(wid: int, spk_xml_path: str, mot_path: str, out_wav: str):
        wroot, wspk = worker_dirs[wid]
        shutil.copyfile(spk_xml_path, wspk)
        env = dict(os.environ)
        env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(mot_path)}, {json.dumps(out_wav)})"
        r_sub = subprocess.run([sys.executable, "-c", cmd], env=env, capture_output=True, text=True, timeout=120)
        if r_sub.returncode != 0:
            raise RuntimeError(f"VTL single synth hata: {(r_sub.stderr or r_sub.stdout)[-400:]}")

    # Baslangic JD3 (Erkek) ve W02 (Resmi MRI Kadin) kayiplari
    jd3_spk = os.path.join(args.work_dir, "jd3_orig.speaker")
    w02_spk = os.path.join(args.work_dir, "w02_base.speaker")
    with open(jd3_spk, "w", encoding="utf-8") as f:
        f.write(jd3_spk_xml)
    with open(w02_spk, "w", encoding="utf-8") as f:
        f.write(base_spk_xml)

    fast_subset = train_clips[:args.fast_clips]
    jd3_full_loss = synth_batch_parallel(jd3_spk, train_clips)
    jd3_val_loss = synth_batch_parallel(jd3_spk, val_clips)
    print(f"REFERANS JD3 (Erkek):     full16={jd3_full_loss:.3f} | val4={jd3_val_loss:.3f}", flush=True)

    t_b0 = time.perf_counter()
    w02_fast_loss = synth_batch_worker(0, w02_spk, fast_subset)
    t_b1 = time.perf_counter()
    w02_full_loss = synth_batch_parallel(w02_spk, train_clips)
    w02_val_loss = synth_batch_parallel(w02_spk, val_clips)
    print(
        f"BASLANGIC W02 (MRI Kadin): fast8={w02_fast_loss:.3f} ({t_b1-t_b0:.1f}s/1-core) | "
        f"full16={w02_full_loss:.3f} | val4={w02_val_loss:.3f} ({time.perf_counter()-t_b1:.1f}s parallel)",
        flush=True,
    )

    # 4) IPOP-CMA-ES 17-Parametreli Tam Anatomi Optimizasyonu
    print(f"=== FAZ 2: {args.n_trials} Tur IPOP-CMA-ES 17-Parametre Kadin Anatomi Optimizasyonu ===", flush=True)
    sampler = optuna.samplers.CmaEsSampler(seed=42, restart_strategy="ipop")
    study = optuna.create_study(direction="minimize", sampler=sampler)
    # 0. turu dogrudan resmi W02 merkezinden baslat
    study.enqueue_trial(norm01(W02_CENTER_PHYS))

    best_seen = [w02_fast_loss]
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
                print(f"  Tur {done_cnt[0]:4d}/{args.n_trials} | En Iyi (8 klip): {best_seen[0]:.4f} (W02: {w02_fast_loss:.4f}) | {el_m:.1f} dk", flush=True)
        return loss

    study.optimize(objective, n_trials=args.n_trials, n_jobs=n_workers, timeout=int(args.max_minutes * 60))

    # 5) En iyi 15 aday anatomiyi 16 tam klip + 4 gorulmemis validasyon klibinde dogrula!
    print("=== FAZ 3: En Iyi 15 Adayin 16 Tam Klip + 4 Gorulmemis Validasyon Dogrulamasi ===", flush=True)
    valid_trials = sorted([t for t in study.trials if t.value is not None and t.value < 900], key=lambda t: t.value)
    top_candidates = valid_trials[:15]

    best_score = 999.0
    best_full = 999.0
    best_val = 999.0
    best_p = W02_CENTER_PHYS
    cand_results = []
    for rank, tr in enumerate(top_candidates):
        p = denorm(tr.params)
        cspk = os.path.join(args.work_dir, f"cand_{rank}.speaker")
        build_speaker_xml(base_spk_xml, cspk, p)
        fl = synth_batch_parallel(cspk, train_clips)
        vl = synth_batch_parallel(cspk, val_clips)
        # Genelleme guvencesi: 0.70*full16 + 0.30*val4
        comb = 0.70 * fl + 0.30 * vl
        cand_results.append({"rank": rank + 1, "trial": tr.number, "fast8": round(tr.value, 4), "full16": round(fl, 4), "val4": round(vl, 4)})
        print(f"  Aday #{rank+1:2d} (trial {tr.number:4d}): fast8={tr.value:.4f} | full16={fl:.4f} | val4={vl:.4f}", flush=True)
        if comb < best_score:
            best_score = comb
            best_full = fl
            best_val = vl
            best_p = p
        if os.path.exists(cspk):
            os.remove(cspk)

    # 6) Kazanan noriko_w02_opt.speaker kaydet + oncesi/sonrasi ornek sesler + grafik
    opt_spk_path = os.path.join(args.out_dir, "noriko_w02_opt.speaker")
    build_speaker_xml(base_spk_xml, opt_spk_path, best_p)

    v0 = val_clips[0]
    shutil.copy2(v0["ref_wav"], os.path.join(args.out_dir, "noriko_step1_ref_val.wav"))
    vtl_w02_raw = os.path.join(args.work_dir, "vtl_w02_44k.wav")
    vtl_after_raw = os.path.join(args.work_dir, "vtl_after_44k.wav")
    synth_single(0, w02_spk, v0["mot_path"], vtl_w02_raw)
    synth_single(0, opt_spk_path, v0["mot_path"], vtl_after_raw)
    y_w02 = load_wav_24k(vtl_w02_raw)
    y_aft = load_wav_24k(vtl_after_raw)
    sf.write(os.path.join(args.out_dir, "noriko_step1_vtl_once_w02.wav"), y_w02 / (np.max(np.abs(y_w02)) + 1e-6) * 0.9, SR, subtype="PCM_16")
    sf.write(os.path.join(args.out_dir, "noriko_step1_vtl_sonra_noriko_w02.wav"), y_aft / (np.max(np.abs(y_aft)) + 1e-6) * 0.9, SR, subtype="PCM_16")

    # Grafik: Yakinsama + 100-Band Spektral Uyum
    hist = [t.value for t in study.trials if t.value is not None and t.value < 900]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(hist, color="#2563eb", alpha=0.25, label="Deneme Kaybi (8 klip)")
    if hist:
        axes[0].plot(np.minimum.accumulate(hist), color="#dc2626", lw=2.2, label=f"En Iyi ({min(hist):.3f})")
    axes[0].axhline(w02_fast_loss, color="#64748b", ls="--", label=f"W02 MRI Kadin ({w02_fast_loss:.3f})")
    axes[0].set_title(f"Noriko W02 + 17 Parametre: {len(hist)} Tur IPOP-CMA-ES")
    axes[0].set_xlabel("Deneme")
    axes[0].set_ylabel("Birlesik Mel100 + Sekil + MFCC + HiFreq")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    m_ref = np.mean(v0["ref_mel"], axis=1)
    m_w02 = np.mean(librosa.power_to_db(librosa.feature.melspectrogram(y=y_w02/(np.max(np.abs(y_w02))+1e-6)*0.92, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000)), axis=1)
    m_aft = np.mean(librosa.power_to_db(librosa.feature.melspectrogram(y=y_aft/(np.max(np.abs(y_aft))+1e-6)*0.92, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000)), axis=1)
    axes[1].plot(m_ref, color="#0f172a", lw=2.2, label="Gercek Noriko (Val)")
    axes[1].plot(m_w02, color="#94a3b8", ls="--", lw=1.6, label=f"W02 MRI Kadin (val4={w02_val_loss:.3f})")
    axes[1].plot(m_aft, color="#16a34a", lw=2.0, label=f"Noriko_W02_17p (val4={best_val:.3f})")
    axes[1].set_title("Gorulmemis Validasyonda 100-Band Spektral Uyum")
    axes[1].set_xlabel("Mel Bandi (0 -> 12 kHz)")
    axes[1].set_ylabel("Ortalama dB")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step1_noriko_w02_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "speaker_file": "noriko_w02_opt.speaker",
        "base_template": "W02_female_base.speaker (Official VTL 2.4 MRI Female)",
        "num_anatomy_params": len(PARAM_BOUNDS),
        "dataset": "dataset-20h-noriko",
        "trials_completed": len(hist),
        "noriko_median_f0_hz": round(med_f0_all, 1),
        "ref_jd3_full16": round(jd3_full_loss, 4),
        "ref_jd3_val4": round(jd3_val_loss, 4),
        "base_w02_fast8": round(w02_fast_loss, 4),
        "base_w02_full16": round(w02_full_loss, 4),
        "base_w02_val4": round(w02_val_loss, 4),
        "best_noriko_full16": round(best_full, 4),
        "best_noriko_val4": round(best_val, 4),
        "improvement_vs_jd3_full16": round(jd3_full_loss - best_full, 4),
        "improvement_vs_w02_full16": round(w02_full_loss - best_full, 4),
        "improvement_vs_w02_val4": round(w02_val_loss - best_val, 4),
        "best_params_physical": {k: round(float(v), 4) for k, v in best_p.items()},
        "top5_candidates": cand_results[:5],
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step1_noriko_w02_anatomy.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    gd.upload_file(opt_spk_path, args.drive_dst_folder)
    gd.upload_file(sum_p, args.drive_dst_folder)
    print(f"[DRIVE OK] {args.drive_dst_folder}/noriko_w02_opt.speaker", flush=True)
    print("\n=== ADIM 1 NORIKO W02-17P ANATOMI OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
