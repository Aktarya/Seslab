#!/usr/bin/env python3
"""
Seslab-VTL v0.3 — 2x Kesit (Yutak 16->32 + Agiz 24->48 = 80, Burun 19->38) Izole Testi
Ayni temiz v0.2 tabani (eps=0.0025, PF=1.45/0.75, 9k, THETA=0.502, transvelar=0) uzerinde
40/19 ile 80/38 kesit sayilarini hem innerLen=0 hem innerLen=1 icin kiyaslar:
  M0_stock_40_19  : Eski stok VTL (40/19, orijinal speaker)
  M1_40_19_off    : 40/19 + v0.2 taban, innerLen=0
  M2_40_19_on     : 40/19 + v0.2 taban, innerLen=1
  M3_80_38_off    : 80/38 (2x Yutak+Agiz+Burun) + v0.2 taban, innerLen=0
  M4_80_38_on     : 80/38 (2x Yutak+Agiz+Burun) + v0.2 taban, innerLen=1
"""

import io
import os
import re
import sys
import json
import time
import shutil
import tarfile
import argparse
import subprocess
import numpy as np
import torch
from scipy.signal import welch, resample_poly

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gdrive_sync import GDriveClient
from train_flow_bigvgan import SR, load_bigvgan_v2, write_wav_24k
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    compute_buzz93_db,
    char_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import align_rms

BANDS = [
    ("0-300Hz", 0.0, 300.0),
    ("0.3-1kHz", 300.0, 1000.0),
    ("1-4kHz", 1000.0, 4000.0),
    ("4-8kHz", 4000.0, 8000.0),
    ("8-12kHz", 8000.0, 12000.0),
]

BASE_ENV_OFF = {
    "SESLAB_MUCOSAL_EPS": "0.0025",
    "SESLAB_THETA": "0.502",
    "SESLAB_NOISE_CUTOFF": "1200.0",
    "SESLAB_INNER_LEN": "0",
    "SESLAB_TRANSVELAR": "0",
    "SESLAB_FRIC_CUTOFF": "9000.0",
    "SESLAB_FRIC_GAIN": "1.45e-6",
}
BASE_ENV_ON = dict(BASE_ENV_OFF, SESLAB_INNER_LEN="1")
STOCK_ENV = {
    "SESLAB_MUCOSAL_EPS": "0.0",
    "SESLAB_THETA": "0.505",
    "SESLAB_NOISE_CUTOFF": "500.0",
    "SESLAB_INNER_LEN": "0",
    "SESLAB_TRANSVELAR": "0",
    "SESLAB_FRIC_CUTOFF": "5000.0",
    "SESLAB_FRIC_GAIN": "1.0e-6",
}

CONFIGS_40 = [
    ("M0_stock_40_19", "v03_M0_stock_40_19.wav", "M0: Stok VTL (40/19)", False, STOCK_ENV),
    ("M1_40_19_off",   "v03_M1_40_19_off.wav",   "M1: 40/19 + v0.2 (inner=0)", True, BASE_ENV_OFF),
    ("M2_40_19_on",    "v03_M2_40_19_on.wav",    "M2: 40/19 + v0.2 (inner=1)", True, BASE_ENV_ON),
]
CONFIGS_80 = [
    ("M3_80_38_off",   "v03_M3_80_38_off.wav",   "M3: 80/38 (2x) + v0.2 (inner=0)", True, BASE_ENV_OFF),
    ("M4_80_38_on",    "v03_M4_80_38_on.wav",    "M4: 80/38 (2x) + v0.2 (inner=1)", True, BASE_ENV_ON),
]
ALL_CONFIGS = CONFIGS_40 + CONFIGS_80


def compute_ltas(wav: np.ndarray, sr: int = SR):
    freqs, psd = welch(wav.astype(np.float64), fs=sr, nperseg=2048, noverlap=1024)
    psd_db = 10.0 * np.log10(psd + 1e-12)
    band_db = {}
    for name, f0, f1 in BANDS:
        m = (freqs >= f0) & (freqs < f1)
        band_db[name] = round(float(10.0 * np.log10(np.mean(psd[m]) + 1e-12)), 2) if np.any(m) else -120.0
    return freqs, psd_db, band_db


def compute_aligned_mel_l1(wav_a: np.ndarray, wav_b: np.ndarray, get_mel_spec, h_bv, device):
    n = min(len(wav_a), len(wav_b))
    with torch.no_grad():
        ma = get_mel_spec(torch.from_numpy(wav_a[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        mb = get_mel_spec(torch.from_numpy(wav_b[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        t = min(ma.shape[1], mb.shape[1])
        return round(float(torch.mean(torch.abs(ma[:, :t] - mb[:, :t])).item()), 4)


def patch_vtl_runtime_configurable(backend_dir: str):
    """Tek derleme ile env degiskenleri uzerinden temel v0.2 fizik bayraklarini acar."""
    tdsh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "TdsModel.h")
    with open(tdsh_p, "r", encoding="utf-8") as f:
        tdsh = f.read()
    tdsh = tdsh.replace("static const double THETA;", "static double THETA;", 1)
    tdsh = tdsh.replace("static const double THETA1;", "static double THETA1;", 1)
    tdsh = tdsh.replace("static const double NOISE_CUTOFF_FREQ;", "static double NOISE_CUTOFF_FREQ;", 1)
    with open(tdsh_p, "w", encoding="utf-8") as f:
        f.write(tdsh)

    tdsc_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "TdsModel.cpp")
    with open(tdsc_p, "r", encoding="utf-8") as f:
        tdsc = f.read()
    tdsc = tdsc.replace("#include <random>", "#include <random>\n#include <cstdlib>", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA  = 0.505;", "double TdsModel::THETA  = 0.505;", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", "double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", 1)
    tdsc = tdsc.replace("const double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", "double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", 1)

    old_opts = (
        "  options.innerLengthCorrections = false;\n"
        "  options.transvelarCoupling = false;"
    )
    new_opts = (
        "  options.innerLengthCorrections = (std::getenv(\"SESLAB_INNER_LEN\") && std::atoi(std::getenv(\"SESLAB_INNER_LEN\")) != 0);\n"
        "  options.transvelarCoupling = (std::getenv(\"SESLAB_TRANSVELAR\") && std::atoi(std::getenv(\"SESLAB_TRANSVELAR\")) != 0);\n"
        "  if (const char* _th = std::getenv(\"SESLAB_THETA\")) { THETA = std::atof(_th); THETA1 = 1.0 - THETA; }\n"
        "  if (const char* _nc = std::getenv(\"SESLAB_NOISE_CUTOFF\")) { NOISE_CUTOFF_FREQ = std::atof(_nc); }"
    )
    assert old_opts in tdsc, "TdsModel.cpp options blogu bulunamadi!"
    tdsc = tdsc.replace(old_opts, new_opts, 1)

    old_fr = "        double gain_fricatives = 1.0e-6;\n        double cutoffFreq_fricatives = 5000.0;"
    new_fr = (
        "        static double _seslab_fg = std::getenv(\"SESLAB_FRIC_GAIN\") ? std::atof(std::getenv(\"SESLAB_FRIC_GAIN\")) : 1.0e-6;\n"
        "        static double _seslab_fc = std::getenv(\"SESLAB_FRIC_CUTOFF\") ? std::atof(std::getenv(\"SESLAB_FRIC_CUTOFF\")) : 5000.0;\n"
        "        double gain_fricatives = _seslab_fg;\n"
        "        double cutoffFreq_fricatives = _seslab_fc;"
    )
    assert old_fr in tdsc, "TdsModel.cpp fricative blogu bulunamadi!"
    tdsc = tdsc.replace(old_fr, new_fr, 1)
    with open(tdsc_p, "w", encoding="utf-8") as f:
        f.write(tdsc)

    gg_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "GeometricGlottis.cpp")
    with open(gg_p, "r", encoding="utf-8") as f:
        gg = f.read()
    gg = "#include <cstdlib>\n" + gg
    old_gg = "      if (x < 0.0) { x = 0.0; }"
    new_gg = (
        "      static double _seslab_eps = std::getenv(\"SESLAB_MUCOSAL_EPS\") ? std::atof(std::getenv(\"SESLAB_MUCOSAL_EPS\")) : 0.0;\n"
        "      if (_seslab_eps > 0.0) {\n"
        "        x = 0.5 * (x + sqrt(x * x + _seslab_eps * _seslab_eps)) - 0.5 * _seslab_eps;\n"
        "      }\n"
        "      if (x < 0.0) { x = 0.0; }"
    )
    assert old_gg in gg, "GeometricGlottis.cpp x<0 bulunamadi!"
    gg = gg.replace(old_gg, new_gg, 1)
    with open(gg_p, "w", encoding="utf-8") as f:
        f.write(gg)
    print("[YAMA OK] v0.2 runtime yamasi uygulandi.", flush=True)


def patch_vtl_2x_sections(src_dir: str):
    """Pharynx 16->32, Mouth 24->48 (toplam 80), Nose 19->38 (toplam 152 kesit) 2x yamasi."""
    backend_dir = os.path.join(src_dir, "VocalTractLabBackend-dev")

    # 1) Tube.h
    tubeh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "Tube.h")
    with open(tubeh_p, "r", encoding="utf-8") as f:
        th = f.read()
    repls_th = [
        ("static const int NUM_PHARYNX_SECTIONS  = 16;", "static const int NUM_PHARYNX_SECTIONS  = 32;"),
        ("static const int NUM_MOUTH_SECTIONS    = 24;", "static const int NUM_MOUTH_SECTIONS    = 48;"),
        ("static const int NUM_NOSE_SECTIONS     = 19;", "static const int NUM_NOSE_SECTIONS     = 38;"),
        ("static const int FOSSA_COUPLING_SECTION = 3;", "static const int FOSSA_COUPLING_SECTION = 7;"),
    ]
    for old, new in repls_th:
        assert old in th, f"Tube.h bulunamadi: {old}"
        th = th.replace(old, new, 1)
    with open(tubeh_p, "w", encoding="utf-8") as f:
        f.write(th)

    # 2) TdsModel.h: Cholesky zarf ve Gauss-Seidel dizi sinirlarini guvenli genislet
    tdsh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "TdsModel.h")
    with open(tdsh_p, "r", encoding="utf-8") as f:
        tdsh = f.read()
    repls_tdsh = [
        ("static const int MAX_CONCERNED_MATRIX_COLUMNS = 16;", "static const int MAX_CONCERNED_MATRIX_COLUMNS = 32;"),
        ("static const int MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE = 57;", "static const int MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE = NUM_BRANCH_CURRENTS;"),
        ("static const int MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE = 10;", "static const int MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE = NUM_BRANCH_CURRENTS;"),
    ]
    for old, new in repls_tdsh:
        assert old in tdsh, f"TdsModel.h bulunamadi: {old}"
        tdsh = tdsh.replace(old, new, 1)
    with open(tdsh_p, "w", encoding="utf-8") as f:
        f.write(tdsh)

    # 3) Tube.cpp: SINUS_COUPLING_SECTION, NOSE_LENGTH_CM (38), NOSE_AREA_CM2 (38), setVelumOpening N=8
    tubec_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "Tube.cpp")
    with open(tubec_p, "r", encoding="utf-8") as f:
        tc = f.read()

    old_sin = "  8, 9, 11, 12 "
    new_sin = "  17, 19, 23, 25 "
    assert old_sin in tc, "Tube.cpp SINUS_COUPLING_SECTION bulunamadi!"
    tc = tc.replace(old_sin, new_sin, 1)

    orig_areas = np.array([
        1.63, 2.07, 2.72, 3.59, 4.24, 3.26, 3.04, 3.04, 2.72, 2.5,
        2.39, 2.39, 1.85, 0.76, 1.41, 1.74, 1.30, 1.74, 0.76,
    ], dtype=np.float64)
    interp_areas = np.interp(np.linspace(0.0, 18.0, 38), np.arange(19, dtype=np.float64), orig_areas)
    len_str = ", ".join(["0.3"] * 38)
    area_str = ", ".join([f"{v:.4f}" for v in interp_areas])

    tc, n1 = re.subn(
        r"const double NOSE_LENGTH_CM\[NUM_NOSE_SECTIONS\]\s*=\s*\{[^}]+\};",
        f"const double NOSE_LENGTH_CM[NUM_NOSE_SECTIONS] = {{ {len_str} }};",
        tc, count=1,
    )
    assert n1 == 1, "Tube.cpp NOSE_LENGTH_CM bulunamadi!"
    tc, n2 = re.subn(
        r"const double NOSE_AREA_CM2\[NUM_NOSE_SECTIONS\]\s*=\s*\{[^}]+\};",
        f"const double NOSE_AREA_CM2[NUM_NOSE_SECTIONS] = {{ {area_str} }};",
        tc, count=1,
    )
    assert n2 == 1, "Tube.cpp NOSE_AREA_CM2 bulunamadi!"

    old_vel = "  const int N = 4;  // Only the first N-1 sections of the nose change their shape"
    new_vel = "  const int N = 8;  // Only the first N-1 sections of the nose change their shape"
    assert old_vel in tc, "Tube.cpp setVelumOpening N=4 bulunamadi!"
    tc = tc.replace(old_vel, new_vel, 1)
    with open(tubec_p, "w", encoding="utf-8") as f:
        f.write(tc)

    # 4) TdsModel.cpp: transvelar indeksleri hizali kalsin
    tdsc_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "TdsModel.cpp")
    with open(tdsc_p, "r", encoding="utf-8") as f:
        tdsc = f.read()
    tdsc = tdsc.replace("Tube::FIRST_MOUTH_SECTION + 2", "Tube::FIRST_MOUTH_SECTION + 4")
    tdsc = tdsc.replace("Tube::FIRST_NOSE_SECTION + 2", "Tube::FIRST_NOSE_SECTION + 4")
    with open(tdsc_p, "w", encoding="utf-8") as f:
        f.write(tdsc)

    # 5) VocalTractLabApi.pyx: NUM_SECTIONS 93 -> 152
    pyx_p = os.path.join(src_dir, "vocaltractlab_cython", "VocalTractLabApi.pyx")
    if os.path.isfile(pyx_p):
        with open(pyx_p, "r", encoding="utf-8") as f:
            pyx = f.read()
        pyx = pyx.replace("cdef int NUM_SECTIONS = 93", "cdef int NUM_SECTIONS = 152", 1)
        with open(pyx_p, "w", encoding="utf-8") as f:
            f.write(pyx)

    print("[YAMA OK] 2x Kesit (Pharynx 32 + Mouth 48 = 80, Nose 38, toplam 152) yamasi uygulandi.", flush=True)


def make_piriform_tuned_speaker(orig_spk: str, out_spk: str, pf_len: float = 1.45, pf_vol: float = 0.75):
    with open(orig_spk, "r", encoding="utf-8") as f:
        xml = f.read()
    xml_new, n = re.subn(
        r'<piriform_fossa\s+length="[^"]+"\s+volume="[^"]+"\s*/>',
        f'<piriform_fossa length="{pf_len:.4f}" volume="{pf_vol:.4f}" />',
        xml, count=1,
    )
    assert n == 1, "<piriform_fossa> bulunamadi!"
    with open(out_spk, "w", encoding="utf-8") as f:
        f.write(xml_new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_v03")
    parser.add_argument("--out-dir", default="/content/vtl_v03_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--mode", choices=["build_and_render_40", "build_and_render_80", "render_one", "eval_all"], required=True)
    parser.add_argument("--cfg-key", default="")
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    state_p = os.path.join(args.work_dir, "v03_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v03_clip_meta.json")
    pf_spk = os.path.join(args.work_dir, "noriko_pf_tuned.speaker")

    if args.mode == "build_and_render_40":
        print("=== ASAMA 1: VERI INDIR + 40/19 DERLE VE SENTEZLE ===", flush=True)
        gd = GDriveClient()
        val_tar = os.path.join(args.work_dir, "noriko_init_vtl_val.tar")
        ipa_json = os.path.join(args.work_dir, "noriko_20h_ipa_transcripts.json")
        gd.download_file(args.drive_ja, "noriko_init_vtl_val.tar", val_tar)
        gd.download_file(args.drive_ja, "noriko_20h_ipa_transcripts.json", ipa_json)
        with open(ipa_json, "r", encoding="utf-8") as f:
            ja_meta = json.load(f)
        ja_recs = ja_meta["records"] if isinstance(ja_meta, dict) and "records" in ja_meta else ja_meta

        picked = None
        with tarfile.open(val_tar, "r") as tf:
            for mem in tf.getmembers():
                if not mem.name.endswith(".npz"):
                    continue
                cid = os.path.splitext(os.path.basename(mem.name))[0]
                rec = ja_recs.get(cid)
                if not rec or not rec.get("ipa"):
                    continue
                d = np.load(io.BytesIO(tf.extractfile(mem).read()))
                mp = d["motor30"].astype(np.float32)
                wav24 = d["real_wav"].astype(np.float32) / 32768.0
                if 6.0 <= (mp.shape[0] / SR_VTL_DEFAULT) <= 15.0:
                    picked = (cid, rec.get("ja_text", "") or rec.get("text", ""), wav24, mp)
                    break
        assert picked is not None
        cid, ref_txt, real_wav, real_m400 = picked
        real_wav = align_rms(real_wav, 0.085)
        np.savez(state_p, real_wav=real_wav, real_m400=real_m400)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt, "dur_s": round(len(real_wav) / SR, 2)}, f, ensure_ascii=False, indent=2)
        write_wav_24k(os.path.join(args.out_dir, "v03_A_real_noriko.wav"), real_wav)
        make_piriform_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75)

        src40 = os.path.join(args.work_dir, "vtl_src_40")
        if os.path.exists(src40):
            shutil.rmtree(src40)
        subprocess.check_call(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src40}", shell=True)
        patch_vtl_runtime_configurable(os.path.join(src40, "VocalTractLabBackend-dev"))
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src40}", shell=True)

        for key, fn, label, use_pf, env_ov in CONFIGS_40:
            env = os.environ.copy()
            env.update(env_ov)
            subprocess.check_call([
                sys.executable, "-u", __file__,
                "--mode", "render_one", "--cfg-key", key,
                "--work-dir", args.work_dir, "--out-dir", args.out_dir,
                "--speaker", args.speaker,
            ], env=env)
        print("=== ASAMA 1 (40/19) TAMAMLANDI ===", flush=True)
        return

    if args.mode == "build_and_render_80":
        print("=== ASAMA 2: 80/38 (2x KESIT) DERLE VE SENTEZLE ===", flush=True)
        src40 = os.path.join(args.work_dir, "vtl_src_40")
        src80 = os.path.join(args.work_dir, "vtl_src_80")
        if os.path.exists(src80):
            shutil.rmtree(src80)
        shutil.copytree(src40, src80)
        # Eski build klasorlerini temizle
        for sub in ["build", "_skbuild", "vocaltractlab_cython.egg-info"]:
            p = os.path.join(src80, sub)
            if os.path.exists(p):
                shutil.rmtree(p)
        patch_vtl_2x_sections(src80)
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src80}", shell=True)

        for key, fn, label, use_pf, env_ov in CONFIGS_80:
            env = os.environ.copy()
            env.update(env_ov)
            subprocess.check_call([
                sys.executable, "-u", __file__,
                "--mode", "render_one", "--cfg-key", key,
                "--work-dir", args.work_dir, "--out-dir", args.out_dir,
                "--speaker", args.speaker,
            ], env=env)
        print("=== ASAMA 2 (80/38) TAMAMLANDI ===", flush=True)
        return

    if args.mode == "render_one":
        cfg = next(c for c in ALL_CONFIGS if c[0] == args.cfg_key)
        key, fn, label, use_pf, _ = cfg
        st = np.load(state_p)
        m400 = st["real_m400"]
        spk_p = pf_spk if use_pf else args.speaker
        ts0 = time.time()
        w = synth_vtl_400hz(m400, spk_p, args.work_dir, f"v03_{key}")
        synth_s = round(time.time() - ts0, 2)
        nan_ok = bool(np.all(np.isfinite(w)))
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = align_rms(w, 0.085)
        np.save(os.path.join(args.work_dir, f"{key}.npy"), w.astype(np.float32))
        with open(os.path.join(args.work_dir, f"{key}_time.json"), "w") as f:
            json.dump({"synth_s": synth_s, "finite": nan_ok}, f)
        write_wav_24k(os.path.join(args.out_dir, fn), w)
        print(f"[RENDER OK] {key} | synth={synth_s:.2f}s | finite={nan_ok} | peak={np.max(np.abs(w)):.3f}", flush=True)
        return

    # mode == "eval_all"
    print("=== ASAMA 3: OLCUM + GRAFIK + DRIVE ===", flush=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = np.load(state_p)
    real_wav = st["real_wav"]
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cid, ref_txt, dur_s = meta["cid"], meta["ref_txt"], meta["dur_s"]

    _, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    all_items = [("A_real_noriko", "v03_A_real_noriko.wav", "A: Gercek Noriko", real_wav, 0.0)]
    for key, fn, label, _, _ in ALL_CONFIGS:
        w = np.load(os.path.join(args.work_dir, f"{key}.npy"))
        with open(os.path.join(args.work_dir, f"{key}_time.json")) as tf:
            td = json.load(tf)
        all_items.append((key, fn, label, w, td["synth_s"]))

    results = {}
    ltas_curves = {}
    ref_bands = None
    for key, fn, label, w, synth_s in all_items:
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        hyp = (asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"}).get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        freqs, psd_db, band_db = compute_ltas(w, sr=SR)
        ltas_curves[key] = (freqs, psd_db, label)
        if ref_bands is None:
            ref_bands = band_db
        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = 0.0 if key == "A_real_noriko" else compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)
        results[key] = {
            "wav": fn, "label": label, "synth_s": synth_s, "rtf": round(synth_s / max(dur_s, 0.1), 2),
            "buzz93_db": buzz, "cer_pct": cer, "mel_l1_vs_real": mel_l1,
            "band_db": band_db, "delta_band_db_vs_real": delta_bands,
        }

    # 2x2 Grafik
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    palette = {
        "A_real_noriko":  "#111827",
        "M0_stock_40_19": "#dc2626",
        "M1_40_19_off":   "#2563eb",
        "M2_40_19_on":    "#0891b2",
        "M3_80_38_off":   "#f59e0b",
        "M4_80_38_on":    "#16a34a",
    }
    for key, _, _, _, _ in all_items:
        fr, pdb, lbl = ltas_curves[key]
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        lw = 2.2 if key in ("A_real_noriko", "M0_stock_40_19", "M3_80_38_off", "M4_80_38_on") else 1.5
        axes[0, 0].plot(fr / 1000.0, pdb_s, label=lbl, color=palette[key], lw=lw)
        axes[0, 1].plot(fr / 1000.0, pdb_s, label=lbl, color=palette[key], lw=lw)
    axes[0, 0].set_title("LTAS (0-12 kHz): 40/19 vs 80/38 (2x Kesit)")
    axes[0, 0].set_xlim(0, 12); axes[0, 0].set_xlabel("Frekans (kHz)"); axes[0, 0].set_ylabel("dB/Hz")
    axes[0, 0].grid(alpha=0.25); axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("Yakin Cekim (3-11 kHz): 2x Kesit + innerLen Etkisi")
    axes[0, 1].set_xlim(3, 11); axes[0, 1].set_xlabel("Frekans (kHz)"); axes[0, 1].set_ylabel("dB/Hz")
    axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=8)

    ks = [c[0] for c in ALL_CONFIGS]
    short_l = ["M0:Stok\n40/19", "M1:40/19\ninner=0", "M2:40/19\ninner=1", "M3:80/38\ninner=0", "M4:80/38\ninner=1"]
    x = np.arange(len(ks))
    axes[1, 0].bar(x - 0.25, [results[k]["delta_band_db_vs_real"]["1-4kHz"] for k in ks], 0.25, label="1-4 kHz", color="#f59e0b")
    axes[1, 0].bar(x, [results[k]["delta_band_db_vs_real"]["4-8kHz"] for k in ks], 0.25, label="4-8 kHz", color="#2563eb")
    axes[1, 0].bar(x + 0.25, [results[k]["delta_band_db_vs_real"]["8-12kHz"] for k in ks], 0.25, label="8-12 kHz", color="#16a34a")
    axes[1, 0].axhline(0.0, color="#111827", lw=1.0)
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(short_l, fontsize=8.5)
    axes[1, 0].set_title("Gercek Noriko'ya Gore Bant Farklari (Delta dB, 0=En Iyi)")
    axes[1, 0].set_ylabel("Delta dB"); axes[1, 0].grid(axis="y", alpha=0.25); axes[1, 0].legend(fontsize=8)

    ax4 = axes[1, 1]
    ax4.bar(x - 0.18, [results[k]["mel_l1_vs_real"] for k in ks], 0.35, label="Mel L1 (dusuk=iyi)", color="#2563eb")
    ax4.set_xticks(x); ax4.set_xticklabels(short_l, fontsize=8.5)
    ax4.set_ylabel("Mel L1 vs Gercek Noriko", color="#2563eb")
    ax4_r = ax4.twinx()
    ax4_r.plot(x + 0.18, [results[k]["synth_s"] for k in ks], "s-", color="#dc2626", lw=2.0, label="Sentez Suresi (sn)")
    ax4_r.set_ylabel("Sentez Suresi (sn)", color="#dc2626")
    ax4.set_title("Mel L1 ve Sentez Hizi Kiyasi (40/19 vs 80/38)")
    ax4.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_p = os.path.join(args.out_dir, "seslab_vtl_v03_sections_grafik.png")
    plt.savefig(fig_p, dpi=140)
    plt.close(fig)

    summary = {"cid": cid, "dur_s": dur_s, "ref_txt": ref_txt, "eval_elapsed_s": round(time.time() - t0, 1), "stages": results}
    with open(os.path.join(args.out_dir, "seslab_vtl_v03_sections_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v03_sections_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in ["v03_A_real_noriko.wav"] + [c[1] for c in ALL_CONFIGS] + ["seslab_vtl_v03_sections_grafik.png", "seslab_vtl_v03_sections_summary.json"]:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v03_sections_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v03_sections_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.3 2x KESIT TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
