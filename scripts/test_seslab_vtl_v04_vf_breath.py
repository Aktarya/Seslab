#!/usr/bin/env python3
"""
Seslab-VTL v0.4 — Kilitli 80/38 Tabani Uzerinde:
  1) Uzunluk Korumali Morgagni Ventrikulu + Yalanci Ses Telleri (Seviye 1 & Seviye 2)
  2) Cift Yonlu Nefes Alis-Verisi (PR < 0 + ters akis turbulans gurultusu)
Kontrollu Test Paketi:
  - Part A: Noriko gercek cumlesi uzerinde geriye uyumluluk (vf_gap=1.0) + gergin (L1) + hiriltili (L2)
  - Part B: Sabit /a/ unlusunde vf_gap = 1.0 -> 0.5 -> 0.2 -> 0.08 taramasi (Seviye 1 vs Seviye 2)
  - Part C: Cift yonlu nefes testi (+8000 dPa -> 0 -> -5000 dPa -> -9000 dPa -> +8000 dPa)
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

BASE_V04_ENV = {
    "SESLAB_MUCOSAL_EPS": "0.0025",
    "SESLAB_THETA": "0.502",
    "SESLAB_NOISE_CUTOFF": "1200.0",
    "SESLAB_INNER_LEN": "0",
    "SESLAB_TRANSVELAR": "0",
    "SESLAB_FRIC_CUTOFF": "9000.0",
    "SESLAB_FRIC_GAIN": "1.45e-6",
    "SESLAB_BIDIR_BREATH": "1",
    "SESLAB_VF_LEVEL": "0",
    "SESLAB_VF_GAP": "1.0",
    "SESLAB_VENT_AREA": "0.0",
    "SESLAB_VF_REST_AREA": "1.0",
    "SESLAB_VF_F0": "75.0",
    "SESLAB_VF_DAMP": "0.18",
}


def compute_ltas(wav: np.ndarray, sr: int = SR):
    freqs, psd = welch(wav.astype(np.float64), fs=sr, nperseg=2048, noverlap=1024)
    psd_db = 10.0 * np.log10(psd + 1e-12)
    band_db = {}
    for name, f0, f1 in BANDS:
        m = (freqs >= f0) & (freqs < f1)
        band_db[name] = round(float(10.0 * np.log10(np.mean(psd[m]) + 1e-12)), 2) if np.any(m) else -120.0
    return freqs, psd_db, band_db


def compute_rms_db(x: np.ndarray) -> float:
    return round(float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)), 2)


def compute_aligned_mel_l1(wav_a: np.ndarray, wav_b: np.ndarray, get_mel_spec, h_bv, device):
    n = min(len(wav_a), len(wav_b))
    with torch.no_grad():
        ma = get_mel_spec(torch.from_numpy(wav_a[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        mb = get_mel_spec(torch.from_numpy(wav_b[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        t = min(ma.shape[1], mb.shape[1])
        return round(float(torch.mean(torch.abs(ma[:, :t] - mb[:, :t])).item()), 4)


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


def patch_seslab_vtl_v04(src_dir: str):
    """Kilitli 80/38 + v0.2 runtime + Uzunluk Korumali Yalanci Ses Teli (L1 & L2) + Cift Yonlu PR<0 Nefes."""
    backend_dir = os.path.join(src_dir, "VocalTractLabBackend-dev")

    # 1) Tube.h: 80/38 kesit
    tubeh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "Tube.h")
    with open(tubeh_p, "r", encoding="utf-8") as f:
        th = f.read()
    for old, new in [
        ("static const int NUM_PHARYNX_SECTIONS  = 16;", "static const int NUM_PHARYNX_SECTIONS  = 32;"),
        ("static const int NUM_MOUTH_SECTIONS    = 24;", "static const int NUM_MOUTH_SECTIONS    = 48;"),
        ("static const int NUM_NOSE_SECTIONS     = 19;", "static const int NUM_NOSE_SECTIONS     = 38;"),
        ("static const int FOSSA_COUPLING_SECTION = 3;", "static const int FOSSA_COUPLING_SECTION = 7;"),
    ]:
        assert old in th, f"Tube.h eksik: {old}"
        th = th.replace(old, new, 1)
    with open(tubeh_p, "w", encoding="utf-8") as f:
        f.write(th)

    # 2) Tube.cpp: 38 burun kesiti + sinus indeksleri + velum N=8
    tubec_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "Tube.cpp")
    with open(tubec_p, "r", encoding="utf-8") as f:
        tc = f.read()
    assert "  8, 9, 11, 12 " in tc
    tc = tc.replace("  8, 9, 11, 12 ", "  17, 19, 23, 25 ", 1)
    orig_areas = np.array([
        1.63, 2.07, 2.72, 3.59, 4.24, 3.26, 3.04, 3.04, 2.72, 2.5,
        2.39, 2.39, 1.85, 0.76, 1.41, 1.74, 1.30, 1.74, 0.76,
    ], dtype=np.float64)
    interp_areas = np.interp(np.linspace(0.0, 18.0, 38), np.arange(19, dtype=np.float64), orig_areas)
    tc, n1 = re.subn(
        r"const double NOSE_LENGTH_CM\[NUM_NOSE_SECTIONS\]\s*=\s*\{[^}]+\};",
        f"const double NOSE_LENGTH_CM[NUM_NOSE_SECTIONS] = {{ {', '.join(['0.3']*38)} }};",
        tc, count=1,
    )
    tc, n2 = re.subn(
        r"const double NOSE_AREA_CM2\[NUM_NOSE_SECTIONS\]\s*=\s*\{[^}]+\};",
        f"const double NOSE_AREA_CM2[NUM_NOSE_SECTIONS] = {{ {', '.join([f'{v:.4f}' for v in interp_areas])} }};",
        tc, count=1,
    )
    assert n1 == 1 and n2 == 1
    tc = tc.replace("  const int N = 4;  // Only the first N-1 sections of the nose change their shape",
                    "  const int N = 8;  // Only the first N-1 sections of the nose change their shape", 1)
    with open(tubec_p, "w", encoding="utf-8") as f:
        f.write(tc)

    # 3) TdsModel.h: Cholesky sinirlari + MAX_CONSTRICTIONS=6 + runtime THETA + VF L2 osilator durumu
    tdsh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "TdsModel.h")
    with open(tdsh_p, "r", encoding="utf-8") as f:
        tdsh = f.read()
    for old, new in [
        ("static const int MAX_CONCERNED_MATRIX_COLUMNS = 16;", "static const int MAX_CONCERNED_MATRIX_COLUMNS = 32;"),
        ("static const int MAX_CONSTRICTIONS = 4;", "static const int MAX_CONSTRICTIONS = 6;"),
        ("static const int MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE = 57;", "static const int MAX_CONCERNED_MATRIX_COLUMNS_SYMMETRIC_ENVELOPE = NUM_BRANCH_CURRENTS;"),
        ("static const int MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE = 10;", "static const int MAX_CONCERNED_MATRIX_ROWS_SYMMETRIC_ENVELOPE = NUM_BRANCH_CURRENTS;"),
        ("static const double THETA;", "static double THETA;"),
        ("static const double THETA1;", "static double THETA1;"),
        ("static const double NOISE_CUTOFF_FREQ;", "static double NOISE_CUTOFF_FREQ;"),
    ]:
        assert old in tdsh, f"TdsModel.h eksik: {old}"
        tdsh = tdsh.replace(old, new, 1)

    old_member = "  Options options;"
    new_member = (
        "  Options options;\n"
        "  // Seslab v0.4: Yalanci ses teli (false vocal folds) Seviye 2 pasif osilator durumu\n"
        "  double seslabVfX;\n"
        "  double seslabVfV;\n"
        "  int seslabVfLevel;\n"
        "  double seslabVfGap;\n"
        "  double seslabVentArea;\n"
        "  double seslabVfRestArea;\n"
        "  double seslabVfF0;\n"
        "  double seslabVfDamp;\n"
        "  bool seslabBidirBreath;"
    )
    assert old_member in tdsh
    tdsh = tdsh.replace(old_member, new_member, 1)
    with open(tdsh_p, "w", encoding="utf-8") as f:
        f.write(tdsh)

    # 4) TdsModel.cpp
    tdsc_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "TdsModel.cpp")
    with open(tdsc_p, "r", encoding="utf-8") as f:
        tdsc = f.read()
    tdsc = tdsc.replace("#include <random>", "#include <random>\n#include <cstdlib>\n#include <cmath>", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA  = 0.505;", "double TdsModel::THETA  = 0.505;", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", "double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", 1)
    tdsc = tdsc.replace("const double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", "double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", 1)
    tdsc = tdsc.replace("Tube::FIRST_MOUTH_SECTION + 2", "Tube::FIRST_MOUTH_SECTION + 4")
    tdsc = tdsc.replace("Tube::FIRST_NOSE_SECTION + 2", "Tube::FIRST_NOSE_SECTION + 4")

    old_opts = (
        "  options.innerLengthCorrections = false;\n"
        "  options.transvelarCoupling = false;"
    )
    new_opts = (
        "  options.innerLengthCorrections = (std::getenv(\"SESLAB_INNER_LEN\") && std::atoi(std::getenv(\"SESLAB_INNER_LEN\")) != 0);\n"
        "  options.transvelarCoupling = (std::getenv(\"SESLAB_TRANSVELAR\") && std::atoi(std::getenv(\"SESLAB_TRANSVELAR\")) != 0);\n"
        "  if (const char* _th = std::getenv(\"SESLAB_THETA\")) { THETA = std::atof(_th); THETA1 = 1.0 - THETA; }\n"
        "  if (const char* _nc = std::getenv(\"SESLAB_NOISE_CUTOFF\")) { NOISE_CUTOFF_FREQ = std::atof(_nc); }\n"
        "  seslabVfLevel = std::getenv(\"SESLAB_VF_LEVEL\") ? std::atoi(std::getenv(\"SESLAB_VF_LEVEL\")) : 0;\n"
        "  seslabVfGap = std::getenv(\"SESLAB_VF_GAP\") ? std::atof(std::getenv(\"SESLAB_VF_GAP\")) : 1.0;\n"
        "  seslabVentArea = std::getenv(\"SESLAB_VENT_AREA\") ? std::atof(std::getenv(\"SESLAB_VENT_AREA\")) : 0.0;\n"
        "  seslabVfRestArea = std::getenv(\"SESLAB_VF_REST_AREA\") ? std::atof(std::getenv(\"SESLAB_VF_REST_AREA\")) : 1.0;\n"
        "  seslabVfF0 = std::getenv(\"SESLAB_VF_F0\") ? std::atof(std::getenv(\"SESLAB_VF_F0\")) : 75.0;\n"
        "  seslabVfDamp = std::getenv(\"SESLAB_VF_DAMP\") ? std::atof(std::getenv(\"SESLAB_VF_DAMP\")) : 0.18;\n"
        "  seslabBidirBreath = (std::getenv(\"SESLAB_BIDIR_BREATH\") && std::atoi(std::getenv(\"SESLAB_BIDIR_BREATH\")) != 0);\n"
        "  seslabVfX = seslabVfRestArea / 2.4;\n"
        "  seslabVfV = 0.0;"
    )
    assert old_opts in tdsc
    tdsc = tdsc.replace(old_opts, new_opts, 1)

    # resetMotion icinde osilatoru sifirla
    old_rm = "  glottalBernoulliFactor = 0.0;"
    new_rm = (
        "  glottalBernoulliFactor = 0.0;\n"
        "  double _vf_target_area = 0.03 + seslabVfGap * (seslabVfRestArea - 0.03);\n"
        "  seslabVfX = _vf_target_area / 2.4;\n"
        "  seslabVfV = 0.0;"
    )
    assert old_rm in tdsc
    tdsc = tdsc.replace(old_rm, new_rm, 1)

    # setTube icinde uzunluk korumali Morgagni ventrikulu (phx+0..1) ve Yalanci Ses Telleri (phx+2..3)
    old_st_end = "  // Update the glottis areas immediately."
    if old_st_end not in tdsc:
        old_st_end = "  teethPosition = tube->teethPosition_cm;"
    assert old_st_end in tdsc, "TdsModel::setTube hedefi bulunamadi!"
    vf_settube_patch = (
        "  // Seslab v0.4: Uzunluk korumali Morgagni Ventrikulu (phx+0..1) + Yalanci Ses Teli (phx+2..3)\n"
        "  if (seslabVfLevel >= 1)\n"
        "  {\n"
        "    int iv0 = Tube::FIRST_PHARYNX_SECTION;\n"
        "    int iv1 = Tube::FIRST_PHARYNX_SECTION + 1;\n"
        "    int iff0 = Tube::FIRST_PHARYNX_SECTION + 2;\n"
        "    int iff1 = Tube::FIRST_PHARYNX_SECTION + 3;\n"
        "    if (seslabVentArea > 0.01)\n"
        "    {\n"
        "      tubeSection[iv0].area = seslabVentArea;\n"
        "      tubeSection[iv1].area = seslabVentArea;\n"
        "      tubeSection[iv0].volume = tubeSection[iv0].area * tubeSection[iv0].length;\n"
        "      tubeSection[iv1].volume = tubeSection[iv1].area * tubeSection[iv1].length;\n"
        "    }\n"
        "    double _gap = seslabVfGap;\n"
        "    if (_gap < 0.0) _gap = 0.0;\n"
        "    if (_gap > 1.0) _gap = 1.0;\n"
        "    double _orig_ff0 = tubeSection[iff0].area;\n"
        "    double _orig_ff1 = tubeSection[iff1].area;\n"
        "    double _rest_a = (seslabVfRestArea > 0.05) ? seslabVfRestArea : _orig_ff0;\n"
        "    double _vf_area = 0.03 + _gap * (_rest_a - 0.03);\n"
        "    if (_gap >= 0.999) { _vf_area = _orig_ff0; }\n"
        "    if (seslabVfLevel == 2)\n"
        "    {\n"
        "      double _a_dyn = 2.4 * seslabVfX;\n"
        "      if (_a_dyn < 0.015) _a_dyn = 0.015;\n"
        "      if (_a_dyn > 2.5) _a_dyn = 2.5;\n"
        "      _vf_area = _a_dyn;\n"
        "    }\n"
        "    tubeSection[iff0].area = _vf_area;\n"
        "    tubeSection[iff1].area = 0.5 * (_vf_area + _orig_ff1);\n"
        "    tubeSection[iff0].volume = tubeSection[iff0].area * tubeSection[iff0].length;\n"
        "    tubeSection[iff1].volume = tubeSection[iff1].area * tubeSection[iff1].length;\n"
        "  }\n"
        + old_st_end
    )
    tdsc = tdsc.replace(old_st_end, vf_settube_patch, 1)

    # prepareTimeStep basinda: Seviye 2 pasif 1-kutle osilator adimi (44.1 kHz)
    old_prep_loop = "  for (i=0; i < Tube::NUM_SECTIONS; i++)"
    vf_osc_patch = (
        "  // Seslab v0.4: Seviye 2 pasif 1-kutle yalanci ses teli osilatoru (44.1 kHz)\n"
        "  if (seslabVfLevel == 2)\n"
        "  {\n"
        "    int iv1 = Tube::FIRST_PHARYNX_SECTION + 1;\n"
        "    int iff0 = Tube::FIRST_PHARYNX_SECTION + 2;\n"
        "    int iff1 = Tube::FIRST_PHARYNX_SECTION + 3;\n"
        "    double _gap = seslabVfGap;\n"
        "    if (_gap < 0.0) _gap = 0.0;\n"
        "    if (_gap > 1.0) _gap = 1.0;\n"
        "    double _target_a = 0.03 + _gap * (seslabVfRestArea - 0.03);\n"
        "    double _x_target = _target_a / 2.4;\n"
        "    double _p_vent = tubeSection[iv1].pressure;\n"
        "    double _p_above = tubeSection[iff1].pressure;\n"
        "    double _u_ff = getCurrentIn(iff0);\n"
        "    double _a_cur = 2.4 * seslabVfX;\n"
        "    if (_a_cur < 0.015) _a_cur = 0.015;\n"
        "    double _p_mean = 0.5 * (_p_vent + _p_above);\n"
        "    double _vel = _u_ff / _a_cur;\n"
        "    double _p_bern = -0.5 * AMBIENT_DENSITY_CGS * _vel * _vel;\n"
        "    double _f_aero = (_p_mean + _p_bern) * 0.42;\n"
        "    if (_f_aero > 25000.0) _f_aero = 25000.0;\n"
        "    if (_f_aero < -25000.0) _f_aero = -25000.0;\n"
        "    double _m = 0.15;\n"
        "    double _omega = 2.0 * 3.141592653589793 * seslabVfF0;\n"
        "    double _k = _m * _omega * _omega;\n"
        "    double _r = 2.0 * seslabVfDamp * _m * _omega;\n"
        "    double _f_rest = -_k * (seslabVfX - _x_target) - _r * seslabVfV;\n"
        "    double _f_coll = (seslabVfX < 0.015) ? (4.0 * _k * (0.015 - seslabVfX)) : 0.0;\n"
        "    seslabVfV += ((_f_aero + _f_rest + _f_coll) / _m) * timeStep;\n"
        "    seslabVfX += seslabVfV * timeStep;\n"
        "    if (seslabVfX < 0.006) { seslabVfX = 0.006; if (seslabVfV < 0.0) seslabVfV = 0.0; }\n"
        "    if (seslabVfX > 0.85) { seslabVfX = 0.85; if (seslabVfV > 0.0) seslabVfV = 0.0; }\n"
        "    double _a_new = 2.4 * seslabVfX;\n"
        "    if (_a_new < 0.015) _a_new = 0.015;\n"
        "    tubeSection[iff0].area = _a_new;\n"
        "    tubeSection[iff0].volume = _a_new * tubeSection[iff0].length;\n"
        "  }\n"
        + old_prep_loop
    )
    # Only replace inside prepareTimeStep (the loop right after radiation impedance, around L929)
    anchor_prep = "  // Calculate the values D and E and the components L, R, W, C for"
    if anchor_prep in tdsc:
        idx_a = tdsc.index(anchor_prep)
        idx_l = tdsc.index(old_prep_loop, idx_a)
        tdsc = tdsc[:idx_l] + vf_osc_patch + tdsc[idx_l + len(old_prep_loop):]
    else:
        raise RuntimeError("prepareTimeStep anchor bulunamadi!")

    # Cift yonlu nefes icin ters akis Bernoulli kaybi (u < 0 -> yutaktan ust glottise giris)
    old_g_exit = "  // At the glottal exit -> total loss of kinetic pressure."
    new_g_exit = (
        "  // Seslab v0.4: Ters yonlu nefes alma (u < 0) icin simetrik ust-glottis giris Bernoulli kaybi\n"
        "  if (seslabBidirBreath)\n"
        "  {\n"
        "    double _u_in = getCurrentOut(Tube::UPPER_GLOTTIS_SECTION);\n"
        "    double _a_phx = tubeSection[Tube::FIRST_PHARYNX_SECTION].area;\n"
        "    double _a_ug = tubeSection[Tube::UPPER_GLOTTIS_SECTION].area;\n"
        "    if ((_u_in < 0.0) && (_a_ug < _a_phx))\n"
        "    {\n"
        "      tubeSection[Tube::UPPER_GLOTTIS_SECTION].R[1] +=\n"
        "        k_ent * 0.5 * AMBIENT_DENSITY_CGS * fabs(_u_in) *\n"
        "        (1.0 / (_a_ug * _a_ug) - 1.0 / (_a_phx * _a_phx));\n"
        "    }\n"
        "  }\n"
        + old_g_exit
    )
    assert old_g_exit in tdsc
    tdsc = tdsc.replace(old_g_exit, new_g_exit, 1)

    # calcNoiseSources icinde yalanci ses teli daralma gurultusu kaydi
    old_cons0_end = "  cons->articulator = Tube::VOCAL_FOLDS;"
    new_cons0_end = (
        "  cons->articulator = Tube::VOCAL_FOLDS;\n"
        "  if ((seslabVfLevel >= 1) && (tubeSection[Tube::FIRST_PHARYNX_SECTION + 2].area < 0.45))\n"
        "  {\n"
        "    Constriction *vfCons = &constriction[numConstrictions++];\n"
        "    resetConstriction(vfCons);\n"
        "    vfCons->firstSection = Tube::FIRST_PHARYNX_SECTION + 2;\n"
        "    vfCons->lastSection = Tube::FIRST_PHARYNX_SECTION + 2;\n"
        "    vfCons->narrowestSection = Tube::FIRST_PHARYNX_SECTION + 2;\n"
        "    vfCons->obstaclePos = tubeSection[Tube::FIRST_PHARYNX_SECTION + 4].pos;\n"
        "    vfCons->articulator = Tube::VOCAL_FOLDS;\n"
        "  }"
    )
    assert old_cons0_end in tdsc
    tdsc = tdsc.replace(old_cons0_end, new_cons0_end, 1)

    # Cift yonlu nefes gurultusu: cons->flow < -15.0 iken fabs(cons->flow)
    old_flow_clip = (
        "    if (cons->flow < 0.0)\n"
        "    {\n"
        "      cons->flow = 0.0;\n"
        "    }"
    )
    new_flow_clip = (
        "    if (cons->flow < 0.0)\n"
        "    {\n"
        "      if (seslabBidirBreath && (cons->flow < -15.0))\n"
        "      {\n"
        "        cons->flow = fabs(cons->flow) - 15.0;\n"
        "      }\n"
        "      else\n"
        "      {\n"
        "        cons->flow = 0.0;\n"
        "      }\n"
        "    }"
    )
    assert old_flow_clip in tdsc, "TdsModel.cpp cons->flow < 0 bulunamadi!"
    tdsc = tdsc.replace(old_flow_clip, new_flow_clip, 1)

    # Fricative cutoff/gain runtime
    old_fr = "        double gain_fricatives = 1.0e-6;\n        double cutoffFreq_fricatives = 5000.0;"
    new_fr = (
        "        static double _seslab_fg = std::getenv(\"SESLAB_FRIC_GAIN\") ? std::atof(std::getenv(\"SESLAB_FRIC_GAIN\")) : 1.0e-6;\n"
        "        static double _seslab_fc = std::getenv(\"SESLAB_FRIC_CUTOFF\") ? std::atof(std::getenv(\"SESLAB_FRIC_CUTOFF\")) : 5000.0;\n"
        "        double gain_fricatives = _seslab_fg;\n"
        "        double cutoffFreq_fricatives = _seslab_fc;"
    )
    assert old_fr in tdsc
    tdsc = tdsc.replace(old_fr, new_fr, 1)
    with open(tdsc_p, "w", encoding="utf-8") as f:
        f.write(tdsc)

    # 5) GeometricGlottis.cpp: PR min 0.0 -> -15000.0 + mucosal softplus
    gg_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "GeometricGlottis.cpp")
    with open(gg_p, "r", encoding="utf-8") as f:
        gg = f.read()
    gg = "#include <cstdlib>\n" + gg
    old_pr = '{ "PR", "Lung pressure", "dPa", 1.0, "dPa", 0.0, 20000.0, 8000.0, 0.0 },'
    new_pr = '{ "PR", "Lung pressure", "dPa", 1.0, "dPa", -15000.0, 20000.0, 8000.0, 0.0 },'
    assert old_pr in gg, "GeometricGlottis PR satiri bulunamadi!"
    gg = gg.replace(old_pr, new_pr, 1)

    old_gg = "      if (x < 0.0) { x = 0.0; }"
    new_gg = (
        "      static double _seslab_eps = std::getenv(\"SESLAB_MUCOSAL_EPS\") ? std::atof(std::getenv(\"SESLAB_MUCOSAL_EPS\")) : 0.0;\n"
        "      if (_seslab_eps > 0.0) {\n"
        "        x = 0.5 * (x + sqrt(x * x + _seslab_eps * _seslab_eps)) - 0.5 * _seslab_eps;\n"
        "      }\n"
        "      if (x < 0.0) { x = 0.0; }"
    )
    assert old_gg in gg
    gg = gg.replace(old_gg, new_gg, 1)
    with open(gg_p, "w", encoding="utf-8") as f:
        f.write(gg)

    # 6) VocalTractLabApi.pyx: NUM_SECTIONS 93 -> 152
    pyx_p = os.path.join(src_dir, "vocaltractlab_cython", "VocalTractLabApi.pyx")
    if os.path.isfile(pyx_p):
        with open(pyx_p, "r", encoding="utf-8") as f:
            pyx = f.read()
        pyx = pyx.replace("cdef int NUM_SECTIONS = 93", "cdef int NUM_SECTIONS = 152", 1)
        with open(pyx_p, "w", encoding="utf-8") as f:
            f.write(pyx)

    print("[YAMA OK] Seslab-VTL v0.4 (80/38 + VF L1/L2 + PR<0 Bidir Breath) uygulandi.", flush=True)


def make_synthetic_tracks(ref_m400: np.ndarray):
    """Noriko motor izinden temiz bir unlu (/a/ benzeri acik kare) secip iki kontrollu senaryo uretir."""
    # En yuksek sesli (PR > 5000, F0 > 180) acik unlu karesini bul
    pr = ref_m400[:, 1]
    f0 = ref_m400[:, 0]
    voiced = np.where((pr > 5000.0) & (f0 > 170.0) & (f0 < 280.0))[0]
    idx = int(voiced[len(voiced) // 2]) if len(voiced) > 0 else len(ref_m400) // 2
    base_frame = ref_m400[idx].copy()
    base_frame[0] = 220.0   # sabit F0 = 220 Hz
    base_frame[1] = 8500.0  # sabit PR = 8500 dPa

    # 1) 1.0 saniyelik sabit /a/ parcasi (400 Hz -> 400 kare)
    vowel_1s = np.repeat(base_frame[None, :], 400, axis=0).astype(np.float32)
    # Bas ve son 40ms yumusak PR rampasi
    ramp = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    vowel_1s[:16, 1] *= ramp
    vowel_1s[-16:, 1] *= ramp[::-1]

    # 2) 4.0 saniyelik cift yonlu nefes senaryosu (1600 kare @ 400 Hz):
    # [0.0-0.8s] Konusma (+8000 dPa)
    # [0.8-1.1s] Duraklama (0 dPa, glottis aciliyor: XB=0.22, XT=0.22, CA=0.18, AS=-2 dB)
    # [1.1-2.1s] Sakin nefes alma (-5000 dPa, glottis acik)
    # [2.1-3.0s] Derin/hizli nefes alma (-9500 dPa, glottis yarim acik)
    # [3.0-3.2s] Gecis (0 dPa)
    # [3.2-4.0s] Tekrar konusma (+8000 dPa)
    breath = np.repeat(base_frame[None, :], 1600, axis=0).astype(np.float32)
    # Varsayilan konusma
    breath[:, 1] = 8000.0
    # Duraklama + nefes alma bolgesinde ses tellerini ac (abduction) ve aspirasyonu yuksek tut
    # GeometricGlottis: 0:F0, 1:PR, 2:XB, 3:XT, 4:CA, 5:PL, 6:RA, 7:DP, 8:PS, 9:FL, 10:AS
    for t in range(320, 1280):
        breath[t, 2] = 0.22   # XB acik
        breath[t, 3] = 0.22   # XT acik
        breath[t, 4] = 0.18   # CA acik
        breath[t, 10] = -2.0  # AS guclu nefes gurultusu
    # Basinc profili
    breath[320:440, 1] = 0.0
    # Sakin nefes alma: -5000 dPa (yumusak kosinus penceresi)
    n_calm = 400
    w_calm = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_calm) / n_calm))
    breath[440:840, 1] = -5500.0 * w_calm
    # Derin nefes alma: -9500 dPa
    n_deep = 360
    w_deep = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_deep) / n_deep))
    breath[840:1200, 1] = -9500.0 * w_deep
    breath[1200:1280, 1] = 0.0
    # Bas/son rampa
    breath[:16, 1] *= ramp
    breath[-16:, 1] *= ramp[::-1]
    return vowel_1s, breath


def run_render_job(work_dir, out_dir, speaker, m400_npy, tag, out_wav, env_ov, norm_rms=True):
    env = os.environ.copy()
    env.update(BASE_V04_ENV)
    env.update(env_ov)
    cmd = [
        sys.executable, "-u", __file__,
        "--mode", "render_track",
        "--work-dir", work_dir,
        "--out-dir", out_dir,
        "--speaker", speaker,
        "--track-npy", m400_npy,
        "--tag", tag,
        "--out-wav", out_wav,
    ]
    if not norm_rms:
        cmd.append("--no-rms-norm")
    subprocess.check_call(cmd, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_v04")
    parser.add_argument("--out-dir", default="/content/vtl_v04_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--mode", choices=["build", "render_track", "eval_all"], required=True)
    parser.add_argument("--track-npy", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--out-wav", default="")
    parser.add_argument("--no-rms-norm", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    state_p = os.path.join(args.work_dir, "v04_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v04_clip_meta.json")
    pf_spk = os.path.join(args.work_dir, "noriko_pf_tuned.speaker")

    if args.mode == "build":
        print("=== ASAMA 1: VERI INDIR + SESLAB-VTL v0.4 (80/38 + VF + PR<0) DERLE ===", flush=True)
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
        vowel_1s, breath_4s = make_synthetic_tracks(real_m400)
        np.savez(state_p, real_wav=real_wav, real_m400=real_m400)
        np.save(os.path.join(args.work_dir, "track_noriko.npy"), real_m400)
        np.save(os.path.join(args.work_dir, "track_vowel_1s.npy"), vowel_1s)
        np.save(os.path.join(args.work_dir, "track_breath_4s.npy"), breath_4s)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt}, f, ensure_ascii=False, indent=2)
        write_wav_24k(os.path.join(args.out_dir, "v04_A_real_noriko.wav"), real_wav)
        make_piriform_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75)

        src_dir = os.path.join(args.work_dir, "vtl_src_v04")
        if os.path.exists(src_dir):
            shutil.rmtree(src_dir)
        subprocess.check_call(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src_dir}", shell=True)
        patch_seslab_vtl_v04(src_dir)
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src_dir}", shell=True)
        print("=== DERLEME TAMAMLANDI ===", flush=True)
        return

    if args.mode == "render_track":
        m400 = np.load(args.track_npy)
        ts0 = time.time()
        w = synth_vtl_400hz(m400, args.speaker, args.work_dir, f"v04_{args.tag}")
        synth_s = round(time.time() - ts0, 2)
        nan_ok = bool(np.all(np.isfinite(w)))
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        if not args.no_rms_norm:
            w = align_rms(w, 0.085)
        np.save(os.path.join(args.work_dir, f"wav_{args.tag}.npy"), w.astype(np.float32))
        if args.out_wav:
            write_wav_24k(os.path.join(args.out_dir, args.out_wav), w)
        print(f"[RENDER OK] {args.tag} | synth={synth_s:.2f}s | finite={nan_ok} | rms_db={compute_rms_db(w)} | peak={np.max(np.abs(w)):.3f}", flush=True)
        return

    # mode == "eval_all"
    print("=== ASAMA 2: KONTROLLU TESTLER (A: NORIKO, B: VF L1/L2, C: PR<0 NEFES) ===", flush=True)
    t0 = time.time()
    t_noriko = os.path.join(args.work_dir, "track_noriko.npy")
    t_vowel = os.path.join(args.work_dir, "track_vowel_1s.npy")
    t_breath = os.path.join(args.work_dir, "track_breath_4s.npy")

    # Part A: Noriko cumlesi
    noriko_jobs = [
        ("N0_base_80",   "v04_N0_base_80.wav",   "N0: 80/38 Taban (VF Kapali)", {"SESLAB_VF_LEVEL": "0"}),
        ("N1_vf_open",   "v04_N1_vf_open.wav",   "N1: VF Acik (gap=1.0, L1)",   {"SESLAB_VF_LEVEL": "1", "SESLAB_VF_GAP": "1.0", "SESLAB_VENT_AREA": "1.1"}),
        ("N2_vf_tense",  "v04_N2_vf_tense.wav",  "N2: VF Gergin (gap=0.25, L1)",{"SESLAB_VF_LEVEL": "1", "SESLAB_VF_GAP": "0.25", "SESLAB_VENT_AREA": "1.1"}),
        ("N3_vf_growl",  "v04_N3_vf_growl.wav",  "N3: VF Hirilti (gap=0.10, L2)",{"SESLAB_VF_LEVEL": "2", "SESLAB_VF_GAP": "0.10", "SESLAB_VENT_AREA": "1.1", "SESLAB_VF_F0": "75.0", "SESLAB_VF_DAMP": "0.14"}),
    ]
    for tag, fn, _, env_ov in noriko_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, t_noriko, tag, fn, env_ov, norm_rms=True)

    # Part B: Sabit /a/ uzerinde vf_gap = 1.0 -> 0.5 -> 0.2 -> 0.08 taramasi (L1 ve L2)
    gaps = [1.0, 0.5, 0.2, 0.08]
    sweep_wavs = {1: [], 2: []}
    sweep_stats = {"L1": {}, "L2": {}}
    for lvl in (1, 2):
        for g in gaps:
            tag = f"V_L{lvl}_g{int(round(g*100)):03d}"
            env_ov = {
                "SESLAB_VF_LEVEL": str(lvl),
                "SESLAB_VF_GAP": f"{g:.3f}",
                "SESLAB_VENT_AREA": "1.1",
                "SESLAB_VF_F0": "75.0",
                "SESLAB_VF_DAMP": "0.14",
            }
            run_render_job(args.work_dir, args.out_dir, pf_spk, t_vowel, tag, "", env_ov, norm_rms=False)
            seg = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
            # Orta 0.6 saniyeyi analiz et (kararli bolge)
            mid = seg[int(0.2 * SR):int(0.8 * SR)]
            freqs, psd_db, band_db = compute_ltas(mid, sr=SR)
            # 50-130 Hz alt-harmonik (subharmonic) / dusuk frekans enerjisi (F0=220 Hz altinda)
            m_sub = (freqs >= 50.0) & (freqs <= 130.0)
            m_f0 = (freqs >= 190.0) & (freqs <= 250.0)
            sub_db = round(float(np.mean(psd_db[m_sub])), 2) if np.any(m_sub) else -120.0
            f0_db = round(float(np.mean(psd_db[m_f0])), 2) if np.any(m_f0) else -120.0
            sweep_stats[f"L{lvl}"][f"gap_{g:.2f}"] = {
                "rms_db": compute_rms_db(mid),
                "sub_50_130hz_db": sub_db,
                "f0_220hz_db": f0_db,
                "sub_minus_f0_db": round(sub_db - f0_db, 2),
                "band_db": band_db,
            }
            # Tek bir kesintisiz tarama WAV'i icin hafif 0.15s sessizlik araligi ile birlestir
            sweep_wavs[lvl].append(align_rms(seg, 0.085))
            sweep_wavs[lvl].append(np.zeros(int(0.15 * SR), dtype=np.float32))
        cat_w = np.concatenate(sweep_wavs[lvl])
        write_wav_24k(os.path.join(args.out_dir, f"v04_V{lvl}_sweep_L{lvl}.wav"), cat_w)

    # Part C: Cift yonlu nefes (PR < 0) — stok vs yeni cift yonlu (acik ve VF=0.45)
    breath_jobs = [
        ("B0_breath_stock", "v04_B0_breath_stock.wav", {"SESLAB_BIDIR_BREATH": "0", "SESLAB_VF_LEVEL": "0"}),
        ("B1_breath_bidir", "v04_B1_breath_bidir.wav", {"SESLAB_BIDIR_BREATH": "1", "SESLAB_VF_LEVEL": "1", "SESLAB_VF_GAP": "0.55", "SESLAB_VENT_AREA": "1.1"}),
    ]
    breath_stats = {}
    breath_wavs = {}
    for tag, fn, env_ov in breath_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, t_breath, tag, "", env_ov, norm_rms=False)
        w = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        # Konusma bolgesine (0.1-0.7s) gore ortak kazanc olcekle ki nefes seviyesi adil gorunsun
        sp_rms = float(np.sqrt(np.mean(w[int(0.1*SR):int(0.7*SR)]**2)) + 1e-12)
        w_scaled = np.clip(w * (0.085 / sp_rms), -0.98, 0.98).astype(np.float32)
        write_wav_24k(os.path.join(args.out_dir, fn), w_scaled)
        breath_wavs[tag] = w_scaled
        # Segment RMS olcumleri
        s_speech = w_scaled[int(0.1*SR):int(0.7*SR)]
        s_calm   = w_scaled[int(1.25*SR):int(1.95*SR)]
        s_deep   = w_scaled[int(2.25*SR):int(2.85*SR)]
        breath_stats[tag] = {
            "speech_rms_db": compute_rms_db(s_speech),
            "inhale_calm_rms_db": compute_rms_db(s_calm),
            "inhale_deep_rms_db": compute_rms_db(s_deep),
        }

    # Part A degerlendirme (Whisper CER + BigVGAN Mel L1 + Buzz93)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = np.load(state_p)
    real_wav = st["real_wav"]
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cid, ref_txt = meta["cid"], meta["ref_txt"]

    _, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    noriko_results = {}
    _, _, ref_bands = compute_ltas(real_wav, sr=SR)
    for tag, fn, label, _ in noriko_jobs:
        w = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        hyp = (asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"}).get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        _, _, band_db = compute_ltas(w, sr=SR)
        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)
        noriko_results[tag] = {
            "wav": fn, "label": label, "cer_pct": cer, "mel_l1_vs_real": mel_l1,
            "buzz93_db": buzz, "delta_band_db_vs_real": delta_bands,
        }

    # 2x2 Grafik
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    # 1) Part B: L1 vs L2 subharmonic (50-130 Hz) vs gap
    gx = np.arange(len(gaps))
    gl = [f"gap={g:.2f}" for g in gaps]
    l1_sub = [sweep_stats["L1"][f"gap_{g:.2f}"]["sub_minus_f0_db"] for g in gaps]
    l2_sub = [sweep_stats["L2"][f"gap_{g:.2f}"]["sub_minus_f0_db"] for g in gaps]
    axes[0, 0].plot(gx, l1_sub, "o-", color="#2563eb", lw=2.2, label="Seviye 1 (Aerodinamik)")
    axes[0, 0].plot(gx, l2_sub, "s-", color="#dc2626", lw=2.2, label="Seviye 2 (Pasif 75 Hz Osilator)")
    axes[0, 0].set_xticks(gx); axes[0, 0].set_xticklabels(gl)
    axes[0, 0].set_title("Yalanci Ses Teli: 50-130 Hz Alt-Harmonik / F0 Orani (dB)")
    axes[0, 0].set_ylabel("Subharmonic - F0 (dB)"); axes[0, 0].grid(alpha=0.25); axes[0, 0].legend()

    # 2) Part B: L1 vs L2 4-8 kHz turbulans enerjisi
    l1_hi = [sweep_stats["L1"][f"gap_{g:.2f}"]["band_db"]["4-8kHz"] for g in gaps]
    l2_hi = [sweep_stats["L2"][f"gap_{g:.2f}"]["band_db"]["4-8kHz"] for g in gaps]
    axes[0, 1].plot(gx, l1_hi, "o-", color="#2563eb", lw=2.2, label="Seviye 1 (4-8 kHz)")
    axes[0, 1].plot(gx, l2_hi, "s-", color="#dc2626", lw=2.2, label="Seviye 2 (4-8 kHz)")
    axes[0, 1].set_xticks(gx); axes[0, 1].set_xticklabels(gl)
    axes[0, 1].set_title("Yalanci Ses Teli: 4-8 kHz Turbulans / Epilarenks Enerjisi")
    axes[0, 1].set_ylabel("dB/Hz"); axes[0, 1].grid(alpha=0.25); axes[0, 1].legend()

    # 3) Part C: Nefes dalga formu zarfi (Stock vs Bidir)
    t_ax = np.arange(len(breath_wavs["B0_breath_stock"])) / float(SR)
    win = 480  # 20ms RMS zarfi
    env0 = np.sqrt(np.convolve(breath_wavs["B0_breath_stock"]**2, np.ones(win)/win, mode="same") + 1e-12)
    env1 = np.sqrt(np.convolve(breath_wavs["B1_breath_bidir"]**2, np.ones(win)/win, mode="same") + 1e-12)
    axes[1, 0].plot(t_ax, 20*np.log10(env0 + 1e-9), color="#6b7280", lw=1.4, label="B0: Stok (PR<0 gurultu kapali)")
    axes[1, 0].plot(t_ax, 20*np.log10(env1 + 1e-9), color="#16a34a", lw=1.8, label="B1: Cift Yonlu Nefes (PR<0 acik)")
    axes[1, 0].axvspan(1.1, 2.1, color="#dbeafe", alpha=0.35, label="Sakin Nefes (-5500 dPa)")
    axes[1, 0].axvspan(2.1, 3.0, color="#fee2e2", alpha=0.35, label="Derin Nefes (-9500 dPa)")
    axes[1, 0].set_ylim(-85, -5); axes[1, 0].set_xlim(0, 4.0)
    axes[1, 0].set_title("Cift Yonlu Nefes (PR < 0): 20ms RMS Zarfi (dB)")
    axes[1, 0].set_xlabel("Zaman (sn)"); axes[1, 0].set_ylabel("RMS (dB)")
    axes[1, 0].grid(alpha=0.25); axes[1, 0].legend(fontsize=7.5)

    # 4) Part A: Noriko Mel L1 ve CER ozeti
    nk = [j[0] for j in noriko_jobs]
    nl = ["N0:Taban\n80/38", "N1:VF Acik\ngap=1.0", "N2:Gergin\ngap=0.25", "N3:Hirilti\ngap=0.10 L2"]
    nx = np.arange(len(nk))
    axes[1, 1].bar(nx - 0.18, [noriko_results[k]["mel_l1_vs_real"] for k in nk], 0.35, color="#2563eb", label="Mel L1")
    axes[1, 1].set_xticks(nx); axes[1, 1].set_xticklabels(nl, fontsize=8.5)
    axes[1, 1].set_ylabel("Mel L1 vs Gercek Noriko", color="#2563eb")
    ax4r = axes[1, 1].twinx()
    ax4r.plot(nx + 0.18, [noriko_results[k]["cer_pct"] for k in nk], "o-", color="#dc2626", lw=2.0, label="CER (%)")
    ax4r.set_ylabel("Whisper CER (%)", color="#dc2626")
    axes[1, 1].set_title("Noriko Cumlesi: Geriye Uyumluluk ve VF Etkisi")
    axes[1, 1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_p = os.path.join(args.out_dir, "seslab_vtl_v04_vf_breath_grafik.png")
    plt.savefig(fig_p, dpi=140)
    plt.close(fig)

    summary = {
        "cid": cid, "ref_txt": ref_txt, "eval_elapsed_s": round(time.time() - t0, 1),
        "noriko": noriko_results, "vf_sweep": sweep_stats, "breath": breath_stats,
    }
    with open(os.path.join(args.out_dir, "seslab_vtl_v04_vf_breath_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v04_vf_breath_media.tar.gz")
    out_files = [
        "v04_A_real_noriko.wav",
        "v04_N0_base_80.wav", "v04_N1_vf_open.wav", "v04_N2_vf_tense.wav", "v04_N3_vf_growl.wav",
        "v04_V1_sweep_L1.wav", "v04_V2_sweep_L2.wav",
        "v04_B0_breath_stock.wav", "v04_B1_breath_bidir.wav",
        "seslab_vtl_v04_vf_breath_grafik.png", "seslab_vtl_v04_vf_breath_summary.json",
    ]
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in out_files:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v04_vf_breath_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v04_vf_breath_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.4 VF + BREATH TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
