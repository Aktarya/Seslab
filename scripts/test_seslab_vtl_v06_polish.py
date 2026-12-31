#!/usr/bin/env python3
"""
Faz 5.6 — Seslab-VTL v0.6 Cila Testi:
  1) VF Seviye 2 Yumusak Mukoza Carpismasi (G0 eski sert duvar vs G1 yumusak hirilti vs G2 hafif rasp)
  2) 4 Yonlu Agiz vs Burun Nefesi (Alis + Veris, gercek acik glottisli nefes verme + burun deligi turbulansi)
  3) Normal konusma regresyon kontrolu (N1: 80/38 + VF L2 soft open + transvelar v2 auto-scale + nasal turb)
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import resample_poly, welch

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

BASE_V06_ENV = {
    "SESLAB_MUCOSAL_EPS": "0.0025",
    "SESLAB_THETA": "0.502",
    "SESLAB_NOISE_CUTOFF": "1200.0",
    "SESLAB_INNER_LEN": "0",
    "SESLAB_TRANSVELAR": "2",
    "SESLAB_TV_AREA": "2.5",
    "SESLAB_TV_MASS": "0.8",
    "SESLAB_TV_F0": "75.0",
    "SESLAB_TV_DAMP": "0.75",
    "SESLAB_FRIC_CUTOFF": "9000.0",
    "SESLAB_FRIC_GAIN": "1.45e-6",
    "SESLAB_BIDIR_BREATH": "1",
    "SESLAB_NASAL_TURB": "1",
    "SESLAB_VF_LEVEL": "2",
    "SESLAB_VF_COLL_MODE": "1",
    "SESLAB_VF_GAP": "1.0",
    "SESLAB_VENT_AREA": "1.1",
    "SESLAB_VF_REST_AREA": "1.0",
    "SESLAB_VF_F0": "72.0",
    "SESLAB_VF_DAMP": "0.22",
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


def compute_band_db(wav: np.ndarray, f_lo: float, f_hi: float, sr: int = SR) -> float:
    f, pxx = welch(wav.astype(np.float64), fs=sr, nperseg=min(4096, len(wav)), noverlap=min(2048, len(wav) // 2))
    m = (f >= f_lo) & (f <= f_hi)
    return round(float(10.0 * np.log10(np.mean(pxx[m]) + 1e-15)), 2) if np.any(m) else -120.0


def compute_spectral_centroid(x: np.ndarray, sr: int = SR) -> float:
    freqs, psd = welch(x.astype(np.float64), fs=sr, nperseg=1024, noverlap=512)
    s = float(np.sum(psd))
    if s < 1e-18:
        return 0.0
    return round(float(np.sum(freqs * psd) / s), 1)


def compute_aligned_mel_l1(wav_a: np.ndarray, wav_b: np.ndarray, get_mel_spec, h_bv, device):
    n = min(len(wav_a), len(wav_b))
    with torch.no_grad():
        ma = get_mel_spec(torch.from_numpy(wav_a[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        mb = get_mel_spec(torch.from_numpy(wav_b[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        t = min(ma.shape[1], mb.shape[1])
        return round(float(torch.mean(torch.abs(ma[:, :t] - mb[:, :t])).item()), 4)


def make_tuned_speaker(orig_spk: str, out_spk: str, pf_len: float = 1.45, pf_vol: float = 0.75, allow_neg_pr: bool = True):
    with open(orig_spk, "r", encoding="utf-8") as f:
        xml = f.read()
    xml_new, n = re.subn(
        r'<piriform_fossa\s+length="[^"]+"\s+volume="[^"]+"\s*/>',
        f'<piriform_fossa length="{pf_len:.4f}" volume="{pf_vol:.4f}" />',
        xml, count=1,
    )
    assert n == 1, "<piriform_fossa> bulunamadi!"
    if allow_neg_pr:
        xml_new, n_pr = re.subn(
            r'(<param\s+index="1"\s+name="PR"[^>]*min=")0\.000000(")',
            r'\g<1>-15000.000000\g<2>',
            xml_new,
        )
        assert n_pr >= 1, "Speaker XML PR min bulunamadi!"
    with open(out_spk, "w", encoding="utf-8") as f:
        f.write(xml_new)


def patch_seslab_vtl_v06(src_dir: str):
    """Kilitli 80/38 + VF L2 + PR<0 XML/C++ + Enerji Korunumlu Fiziksel transvelarCoupling (v2)."""
    backend_dir = os.path.join(src_dir, "VocalTractLabBackend-dev")

    # 1) Tube.h: 80/38
    tubeh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "Tube.h")
    with open(tubeh_p, "r", encoding="utf-8") as f:
        th = f.read()
    for old, new in [
        ("static const int NUM_PHARYNX_SECTIONS  = 16;", "static const int NUM_PHARYNX_SECTIONS  = 32;"),
        ("static const int NUM_MOUTH_SECTIONS    = 24;", "static const int NUM_MOUTH_SECTIONS    = 48;"),
        ("static const int NUM_NOSE_SECTIONS     = 19;", "static const int NUM_NOSE_SECTIONS     = 38;"),
        ("static const int FOSSA_COUPLING_SECTION = 3;", "static const int FOSSA_COUPLING_SECTION = 7;"),
    ]:
        assert old in th
        th = th.replace(old, new, 1)
    with open(tubeh_p, "w", encoding="utf-8") as f:
        f.write(th)

    # 2) Tube.cpp: 38 burun kesiti
    tubec_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "Tube.cpp")
    with open(tubec_p, "r", encoding="utf-8") as f:
        tc = f.read()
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

    # 3) TdsModel.h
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
        assert old in tdsh
        tdsh = tdsh.replace(old, new, 1)

    old_member = "  Options options;"
    new_member = (
        "  Options options;\n"
        "  double seslabVfX, seslabVfV, seslabVfAeroFilt;\n"
        "  int seslabVfLevel, seslabVfCollMode;\n"
        "  double seslabVfGap, seslabVentArea, seslabVfRestArea, seslabVfF0, seslabVfDamp;\n"
        "  bool seslabBidirBreath, seslabNasalTurb;\n"
        "  int seslabTvMode;\n"
        "  double seslabTvArea, seslabTvMass, seslabTvF0, seslabTvDamp;\n"
        "  double seslabTvFlow, seslabTvVol;"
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
        "  seslabTvMode = std::getenv(\"SESLAB_TRANSVELAR\") ? std::atoi(std::getenv(\"SESLAB_TRANSVELAR\")) : 0;\n"
        "  options.transvelarCoupling = (seslabTvMode == 1);\n"
        "  seslabTvArea = std::getenv(\"SESLAB_TV_AREA\") ? std::atof(std::getenv(\"SESLAB_TV_AREA\")) : 2.5;\n"
        "  seslabTvMass = std::getenv(\"SESLAB_TV_MASS\") ? std::atof(std::getenv(\"SESLAB_TV_MASS\")) : 0.8;\n"
        "  seslabTvF0 = std::getenv(\"SESLAB_TV_F0\") ? std::atof(std::getenv(\"SESLAB_TV_F0\")) : 75.0;\n"
        "  seslabTvDamp = std::getenv(\"SESLAB_TV_DAMP\") ? std::atof(std::getenv(\"SESLAB_TV_DAMP\")) : 0.75;\n"
        "  seslabTvFlow = 0.0; seslabTvVol = 0.0;\n"
        "  if (const char* _th = std::getenv(\"SESLAB_THETA\")) { THETA = std::atof(_th); THETA1 = 1.0 - THETA; }\n"
        "  if (const char* _nc = std::getenv(\"SESLAB_NOISE_CUTOFF\")) { NOISE_CUTOFF_FREQ = std::atof(_nc); }\n"
        "  seslabVfLevel = std::getenv(\"SESLAB_VF_LEVEL\") ? std::atoi(std::getenv(\"SESLAB_VF_LEVEL\")) : 0;\n"
        "  seslabVfGap = std::getenv(\"SESLAB_VF_GAP\") ? std::atof(std::getenv(\"SESLAB_VF_GAP\")) : 1.0;\n"
        "  seslabVentArea = std::getenv(\"SESLAB_VENT_AREA\") ? std::atof(std::getenv(\"SESLAB_VENT_AREA\")) : 0.0;\n"
        "  seslabVfRestArea = std::getenv(\"SESLAB_VF_REST_AREA\") ? std::atof(std::getenv(\"SESLAB_VF_REST_AREA\")) : 1.0;\n"
        "  seslabVfF0 = std::getenv(\"SESLAB_VF_F0\") ? std::atof(std::getenv(\"SESLAB_VF_F0\")) : 75.0;\n"
        "  seslabVfDamp = std::getenv(\"SESLAB_VF_DAMP\") ? std::atof(std::getenv(\"SESLAB_VF_DAMP\")) : 0.18;\n"
        "  seslabVfCollMode = std::getenv(\"SESLAB_VF_COLL_MODE\") ? std::atoi(std::getenv(\"SESLAB_VF_COLL_MODE\")) : 1;\n"
        "  seslabBidirBreath = (std::getenv(\"SESLAB_BIDIR_BREATH\") && std::atoi(std::getenv(\"SESLAB_BIDIR_BREATH\")) != 0);\n"
        "  seslabNasalTurb = (std::getenv(\"SESLAB_NASAL_TURB\") && std::atoi(std::getenv(\"SESLAB_NASAL_TURB\")) != 0);\n"
        "  seslabVfX = seslabVfRestArea / 2.4; seslabVfV = 0.0; seslabVfAeroFilt = 0.0;"
    )
    assert old_opts in tdsc
    tdsc = tdsc.replace(old_opts, new_opts, 1)

    old_rm = "  glottalBernoulliFactor = 0.0;"
    new_rm = (
        "  glottalBernoulliFactor = 0.0;\n"
        "  seslabTvFlow = 0.0; seslabTvVol = 0.0;\n"
        "  double _vf_target_area = 0.03 + seslabVfGap * (seslabVfRestArea - 0.03);\n"
        "  seslabVfX = _vf_target_area / 2.4; seslabVfV = 0.0; seslabVfAeroFilt = 0.0;"
    )
    assert old_rm in tdsc
    tdsc = tdsc.replace(old_rm, new_rm, 1)

    # setTube VF
    old_st_end = "  teethPosition = tube->teethPosition_cm;"
    vf_settube_patch = (
        "  if (seslabVfLevel >= 1)\n"
        "  {\n"
        "    int iv0 = Tube::FIRST_PHARYNX_SECTION, iv1 = Tube::FIRST_PHARYNX_SECTION + 1;\n"
        "    int iff0 = Tube::FIRST_PHARYNX_SECTION + 2, iff1 = Tube::FIRST_PHARYNX_SECTION + 3;\n"
        "    if (seslabVentArea > 0.01)\n"
        "    {\n"
        "      tubeSection[iv0].area = seslabVentArea; tubeSection[iv1].area = seslabVentArea;\n"
        "      tubeSection[iv0].volume = tubeSection[iv0].area * tubeSection[iv0].length;\n"
        "      tubeSection[iv1].volume = tubeSection[iv1].area * tubeSection[iv1].length;\n"
        "    }\n"
        "    double _gap = (seslabVfGap < 0.0) ? 0.0 : ((seslabVfGap > 1.0) ? 1.0 : seslabVfGap);\n"
        "    double _orig_ff0 = tubeSection[iff0].area, _orig_ff1 = tubeSection[iff1].area;\n"
        "    double _rest_a = (seslabVfRestArea > 0.05) ? seslabVfRestArea : _orig_ff0;\n"
        "    double _vf_area = (_gap >= 0.999) ? _orig_ff0 : (0.03 + _gap * (_rest_a - 0.03));\n"
        "    if (seslabVfLevel == 2)\n"
        "    {\n"
        "      if (seslabVfCollMode == 1)\n"
        "      {\n"
        "        double _s_arg = (seslabVfX - 0.008) / 0.008;\n"
        "        double _x_eff = 0.008 + 0.008 * ((_s_arg > 20.0) ? _s_arg : log(1.0 + exp(_s_arg)));\n"
        "        _vf_area = 2.4 * _x_eff;\n"
        "      }\n"
        "      else { _vf_area = 2.4 * seslabVfX; }\n"
        "      if (_vf_area < 0.015) _vf_area = 0.015; if (_vf_area > 2.5) _vf_area = 2.5;\n"
        "    }\n"
        "    tubeSection[iff0].area = _vf_area;\n"
        "    tubeSection[iff1].area = 0.5 * (_vf_area + _orig_ff1);\n"
        "    tubeSection[iff0].volume = tubeSection[iff0].area * tubeSection[iff0].length;\n"
        "    tubeSection[iff1].volume = tubeSection[iff1].area * tubeSection[iff1].length;\n"
        "  }\n"
        + old_st_end
    )
    assert old_st_end in tdsc
    tdsc = tdsc.replace(old_st_end, vf_settube_patch, 1)

    # prepareTimeStep: VF L2 oscillator
    anchor_prep = "  // Calculate the values D and E and the components L, R, W, C for"
    old_prep_loop = "  for (i=0; i < Tube::NUM_SECTIONS; i++)"
    idx_a = tdsc.index(anchor_prep)
    idx_l = tdsc.index(old_prep_loop, idx_a)
    vf_osc_patch = (
        "  if (seslabVfLevel == 2)\n"
        "  {\n"
        "    int iv1 = Tube::FIRST_PHARYNX_SECTION + 1, iff0 = Tube::FIRST_PHARYNX_SECTION + 2, iff1 = Tube::FIRST_PHARYNX_SECTION + 3;\n"
        "    double _gap = (seslabVfGap < 0.0) ? 0.0 : ((seslabVfGap > 1.0) ? 1.0 : seslabVfGap);\n"
        "    double _x_target = (0.03 + _gap * (seslabVfRestArea - 0.03)) / 2.4;\n"
        "    if (seslabVfCollMode == 0)\n"
        "    {\n"
        "      double _a_cur = 2.4 * seslabVfX; if (_a_cur < 0.015) _a_cur = 0.015;\n"
        "      double _vel = getCurrentIn(iff0) / _a_cur;\n"
        "      double _f_aero = (0.5 * (tubeSection[iv1].pressure + tubeSection[iff1].pressure) - 0.5 * AMBIENT_DENSITY_CGS * _vel * _vel) * 0.42;\n"
        "      if (_f_aero > 25000.0) _f_aero = 25000.0; if (_f_aero < -25000.0) _f_aero = -25000.0;\n"
        "      double _m = 0.15, _omega = 2.0 * 3.141592653589793 * seslabVfF0;\n"
        "      double _k = _m * _omega * _omega, _r = 2.0 * seslabVfDamp * _m * _omega;\n"
        "      double _f_rest = -_k * (seslabVfX - _x_target) - _r * seslabVfV;\n"
        "      double _f_coll = (seslabVfX < 0.015) ? (4.0 * _k * (0.015 - seslabVfX)) : 0.0;\n"
        "      seslabVfV += ((_f_aero + _f_rest + _f_coll) / _m) * timeStep;\n"
        "      seslabVfX += seslabVfV * timeStep;\n"
        "      if (seslabVfX < 0.006) { seslabVfX = 0.006; if (seslabVfV < 0.0) seslabVfV = 0.0; }\n"
        "      if (seslabVfX > 0.85) { seslabVfX = 0.85; if (seslabVfV > 0.0) seslabVfV = 0.0; }\n"
        "      double _a_new = 2.4 * seslabVfX; if (_a_new < 0.015) _a_new = 0.015;\n"
        "      tubeSection[iff0].area = _a_new; tubeSection[iff0].volume = _a_new * tubeSection[iff0].length;\n"
        "    }\n"
        "    else\n"
        "    {\n"
        "      double _x_floor = 0.008;\n"
        "      double _s_cur = (seslabVfX - _x_floor) / 0.008;\n"
        "      double _x_eff_cur = _x_floor + 0.008 * ((_s_cur > 20.0) ? _s_cur : log(1.0 + exp(_s_cur)));\n"
        "      double _a_cur = 2.4 * _x_eff_cur; if (_a_cur < 0.018) _a_cur = 0.018;\n"
        "      double _vel = getCurrentIn(iff0) / _a_cur;\n"
        "      double _f_aero_raw = (0.5 * (tubeSection[iv1].pressure + tubeSection[iff1].pressure) - 0.5 * AMBIENT_DENSITY_CGS * _vel * _vel) * 0.42;\n"
        "      if (_f_aero_raw > 22000.0) _f_aero_raw = 22000.0; if (_f_aero_raw < -22000.0) _f_aero_raw = -22000.0;\n"
        "      seslabVfAeroFilt += 0.085 * (_f_aero_raw - seslabVfAeroFilt);\n"
        "      double _m = 0.17, _omega = 2.0 * 3.141592653589793 * seslabVfF0;\n"
        "      double _k = _m * _omega * _omega, _r = 2.0 * seslabVfDamp * _m * _omega;\n"
        "      double _f_rest = -_k * (seslabVfX - _x_target) - _r * seslabVfV;\n"
        "      double _pen = (0.025 > seslabVfX) ? (0.025 - seslabVfX) : 0.0;\n"
        "      double _f_coll = (_pen > 0.0) ? (2.6 * _k * _pen * (1.0 + 40.0 * _pen) - ((seslabVfV < 0.0) ? 2.8 : 1.2) * _r * seslabVfV) : 0.0;\n"
        "      seslabVfV += ((seslabVfAeroFilt + _f_rest + _f_coll) / _m) * timeStep;\n"
        "      seslabVfX += seslabVfV * timeStep;\n"
        "      if (seslabVfX < -0.06) { seslabVfX = -0.06; if (seslabVfV < 0.0) seslabVfV *= 0.2; }\n"
        "      if (seslabVfX > 0.85) { seslabVfX = 0.85; if (seslabVfV > 0.0) seslabVfV *= 0.2; }\n"
        "      double _s_new = (seslabVfX - _x_floor) / 0.008;\n"
        "      double _x_eff = _x_floor + 0.008 * ((_s_new > 20.0) ? _s_new : log(1.0 + exp(_s_new)));\n"
        "      double _a_new = 2.4 * _x_eff; if (_a_new < 0.018) _a_new = 0.018;\n"
        "      tubeSection[iff0].area = _a_new; tubeSection[iff0].volume = _a_new * tubeSection[iff0].length;\n"
        "    }\n"
        "  }\n"
        + old_prep_loop
    )
    tdsc = tdsc[:idx_l] + vf_osc_patch + tdsc[idx_l + len(old_prep_loop):]

    # Ters akis Bernoulli kaybi (u < 0)
    old_g_exit = "  // At the glottal exit -> total loss of kinetic pressure."
    new_g_exit = (
        "  if (seslabBidirBreath)\n"
        "  {\n"
        "    double _u_in = getCurrentOut(Tube::UPPER_GLOTTIS_SECTION);\n"
        "    double _a_phx = tubeSection[Tube::FIRST_PHARYNX_SECTION].area;\n"
        "    double _a_ug = tubeSection[Tube::UPPER_GLOTTIS_SECTION].area;\n"
        "    if ((_u_in < 0.0) && (_a_ug < _a_phx))\n"
        "    {\n"
        "      tubeSection[Tube::UPPER_GLOTTIS_SECTION].R[1] += k_ent * 0.5 * AMBIENT_DENSITY_CGS * fabs(_u_in) * (1.0 / (_a_ug * _a_ug) - 1.0 / (_a_phx * _a_phx));\n"
        "    }\n"
        "  }\n"
        + old_g_exit
    )
    assert old_g_exit in tdsc
    tdsc = tdsc.replace(old_g_exit, new_g_exit, 1)

    # Enerji korunumlu, cift yonlu, kapak-kapali duyarli fiziksel transvelarCoupling (seslabTvMode == 2)
    old_tv_block = (
        "  if (options.transvelarCoupling)\n"
        "  {\n"
        "    // The extra flow is calculated from the filtered pressures \n"
        "    // below and above the velum.\n"
        "    double p1 = tubeSection[Tube::FIRST_MOUTH_SECTION + 4].pressure;\n"
        "    double p2 = tubeSection[Tube::FIRST_NOSE_SECTION + 4].pressure;\n"
        "\n"
        "    transvelarCouplingFlow = transvelarCouplingFilter1.getOutputSample(p1) + transvelarCouplingFilter2.getOutputSample(p2);\n"
        "  }"
    )
    new_tv_block = (
        "  double seslabTvBidirFlow = 0.0;\n"
        "  if (options.transvelarCoupling)\n"
        "  {\n"
        "    double p1 = tubeSection[Tube::FIRST_MOUTH_SECTION + 4].pressure;\n"
        "    double p2 = tubeSection[Tube::FIRST_NOSE_SECTION + 4].pressure;\n"
        "    transvelarCouplingFlow = transvelarCouplingFilter1.getOutputSample(p1) + transvelarCouplingFilter2.getOutputSample(p2);\n"
        "  }\n"
        "  else if (seslabTvMode == 2)\n"
        "  {\n"
        "    TubeSection *mSec = &tubeSection[Tube::FIRST_MOUTH_SECTION + 4];\n"
        "    TubeSection *nSec = &tubeSection[Tube::FIRST_NOSE_SECTION + 4];\n"
        "    double p1 = mSec->pressure;\n"
        "    double p2 = nSec->pressure;\n"
        "    double velumPortArea = tubeSection[Tube::FIRST_NOSE_SECTION].area;\n"
        "    double closedFactor = exp(-velumPortArea / 0.15);\n"
        "    // Konusmacinin kendi velum geometrisi ve duvar empedansindan otomatik olcekleme\n"
        "    double geomArea = sqrt(fmax(0.25, mSec->area)) * 1.45;\n"
        "    double area_v = (seslabTvArea > 0.2) ? (seslabTvArea * (geomArea / 2.5)) : geomArea;\n"
        "    double massRatio = (mSec->Mw > 0.05) ? (mSec->Mw / Tube::STANDARD_WALL_MASS_CGS) : 1.0;\n"
        "    double stiffRatio = (mSec->Kw > 100.0) ? (mSec->Kw / Tube::STANDARD_WALL_STIFFNESS_CGS) : 1.0;\n"
        "    double resRatio = (mSec->Bw > 10.0) ? (mSec->Bw / Tube::STANDARD_WALL_RESISTANCE_CGS) : 1.0;\n"
        "    double L_v = (seslabTvMass * massRatio) / fmax(0.4, area_v);\n"
        "    double omega_v = 2.0 * 3.141592653589793 * seslabTvF0 * sqrt(fmax(0.2, stiffRatio / fmax(0.2, massRatio)));\n"
        "    double invC_v = omega_v * omega_v * L_v;\n"
        "    double R_v = 2.0 * (seslabTvDamp * resRatio) * omega_v * L_v;\n"
        "    double dt = timeStep;\n"
        "    double denom = L_v + R_v * dt + invC_v * dt * dt;\n"
        "    double u_new = (L_v * seslabTvFlow + dt * ((p1 - p2) * closedFactor - invC_v * seslabTvVol)) / denom;\n"
        "    seslabTvVol += u_new * dt;\n"
        "    seslabTvFlow = u_new;\n"
        "    seslabTvBidirFlow = u_new;\n"
        "  }"
    )
    assert old_tv_block in tdsc, "TdsModel transvelar blogu bulunamadi!"
    tdsc = tdsc.replace(old_tv_block, new_tv_block, 1)

    # Cift yonlu enerji korunumlu enjeksiyon (+burun, -agiz)
    old_tv_inj = (
        "    if (i == Tube::FIRST_NOSE_SECTION + 4) \n"
        "    { \n"
        "      sourceAmp += transvelarCouplingFlow; \n"
        "    }"
    )
    new_tv_inj = (
        "    if (i == Tube::FIRST_NOSE_SECTION + 4)\n"
        "    {\n"
        "      sourceAmp += transvelarCouplingFlow + seslabTvBidirFlow;\n"
        "    }\n"
        "    if (i == Tube::FIRST_MOUTH_SECTION + 4)\n"
        "    {\n"
        "      sourceAmp -= seslabTvBidirFlow;\n"
        "    }"
    )
    assert old_tv_inj in tdsc, "TdsModel transvelar enjeksiyon blogu bulunamadi!"
    tdsc = tdsc.replace(old_tv_inj, new_tv_inj, 1)

    # VF constriction noise + bidir breath noise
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

    old_flow_clip = "    if (cons->flow < 0.0)\n    {\n      cons->flow = 0.0;\n    }"
    new_flow_clip = (
        "    if (cons->flow < 0.0)\n"
        "    {\n"
        "      if (seslabBidirBreath && (cons->flow < -15.0)) { cons->flow = fabs(cons->flow) - 15.0; }\n"
        "      else { cons->flow = 0.0; }\n"
        "    }"
    )
    assert old_flow_clip in tdsc
    tdsc = tdsc.replace(old_flow_clip, new_flow_clip, 1)

    old_fr = "        double gain_fricatives = 1.0e-6;\n        double cutoffFreq_fricatives = 5000.0;"
    new_fr = (
        "        static double _seslab_fg = std::getenv(\"SESLAB_FRIC_GAIN\") ? std::atof(std::getenv(\"SESLAB_FRIC_GAIN\")) : 1.0e-6;\n"
        "        static double _seslab_fc = std::getenv(\"SESLAB_FRIC_CUTOFF\") ? std::atof(std::getenv(\"SESLAB_FRIC_CUTOFF\")) : 5000.0;\n"
        "        double gain_fricatives = _seslab_fg; double cutoffFreq_fricatives = _seslab_fc;"
    )
    assert old_fr in tdsc
    tdsc = tdsc.replace(old_fr, new_fr, 1)

    old_tol = "  const int TOLERANCE = 5;"
    new_tol = (
        "  if (seslabNasalTurb && (tubeSection[Tube::FIRST_NOSE_SECTION].area > 0.15))\n"
        "  {\n"
        "    int nsIdx = Tube::LAST_NOSE_SECTION - 1;\n"
        "    TubeSection *nSec = &tubeSection[nsIdx];\n"
        "    double nFlow = 0.0;\n"
        "    if (nSec->currentOut[0] != -1) { nFlow += branchCurrent[nSec->currentOut[0]].noiseMagnitude; }\n"
        "    if (nSec->currentOut[1] != -1) { nFlow += branchCurrent[nSec->currentOut[1]].noiseMagnitude; }\n"
        "    double absFlow = fabs(nFlow);\n"
        "    if (absFlow > 25.0)\n"
        "    {\n"
        "      double effFlow = absFlow - 25.0;\n"
        "      double nArea = fmax(0.25, nSec->area);\n"
        "      double nVel = effFlow / nArea;\n"
        "      double nAmp = 1.2e-6 * nVel * nVel * nVel * sqrt(nArea);\n"
        "      if (nAmp > 8000.0) nAmp = 8000.0;\n"
        "      tubeSection[nsIdx].dipoleSource.targetAmp1kHz = 0.5 * nAmp;\n"
        "      tubeSection[nsIdx].dipoleSource.isFirstOrder = false;\n"
        "      tubeSection[nsIdx].dipoleSource.cutoffFreq = 4200.0;\n"
        "      tubeSection[Tube::LAST_NOSE_SECTION].dipoleSource.targetAmp1kHz = 0.5 * nAmp;\n"
        "      tubeSection[Tube::LAST_NOSE_SECTION].dipoleSource.isFirstOrder = false;\n"
        "      tubeSection[Tube::LAST_NOSE_SECTION].dipoleSource.cutoffFreq = 4200.0;\n"
        "    }\n"
        "  }\n"
        + old_tol
    )
    assert old_tol in tdsc, "TOLERANCE blogu bulunamadi!"
    tdsc = tdsc.replace(old_tol, new_tol, 1)

    old_lns = "  calcNoiseSample(&lipsDipoleSource, MIN_DIPOLE_AMP);"
    new_lns = (
        "  calcNoiseSample(&lipsDipoleSource, MIN_DIPOLE_AMP);\n"
        "  if (seslabNasalTurb)\n"
        "  {\n"
        "    calcNoiseSample(&tubeSection[Tube::LAST_NOSE_SECTION - 1].dipoleSource, MIN_DIPOLE_AMP);\n"
        "    calcNoiseSample(&tubeSection[Tube::LAST_NOSE_SECTION].dipoleSource, MIN_DIPOLE_AMP);\n"
        "  }"
    )
    assert old_lns in tdsc, "lipsDipoleSource calcNoiseSample bulunamadi!"
    tdsc = tdsc.replace(old_lns, new_lns, 1)
    with open(tdsc_p, "w", encoding="utf-8") as f:
        f.write(tdsc)

    # 5) GeometricGlottis.cpp: PR min -15000 + mucosal softplus
    gg_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "GeometricGlottis.cpp")
    with open(gg_p, "r", encoding="utf-8") as f:
        gg = f.read()
    gg = "#include <cstdlib>\n" + gg
    gg = gg.replace('{ "PR", "Lung pressure", "dPa", 1.0, "dPa", 0.0, 20000.0, 8000.0, 0.0 },',
                    '{ "PR", "Lung pressure", "dPa", 1.0, "dPa", -15000.0, 20000.0, 8000.0, 0.0 },', 1)
    gg = gg.replace(
        "      if (x < 0.0) { x = 0.0; }",
        "      static double _seslab_eps = std::getenv(\"SESLAB_MUCOSAL_EPS\") ? std::atof(std::getenv(\"SESLAB_MUCOSAL_EPS\")) : 0.0;\n"
        "      if (_seslab_eps > 0.0) { x = 0.5 * (x + sqrt(x * x + _seslab_eps * _seslab_eps)) - 0.5 * _seslab_eps; }\n"
        "      if (x < 0.0) { x = 0.0; }",
        1,
    )
    with open(gg_p, "w", encoding="utf-8") as f:
        f.write(gg)

    # 6) Glottis.cpp: XML yuklendikten sonra bile PR.min <= -15000 korunsun!
    gl_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "Glottis.cpp")
    if os.path.isfile(gl_p):
        with open(gl_p, "r", encoding="utf-8") as f:
            gl = f.read()
        if "controlParam[PRESSURE].min" not in gl and "readFromXml" in gl:
            # readFromXml sonundaki 'return true;' oncesine ekle
            idx_r = gl.find("bool Glottis::readFromXml")
            if idx_r != -1:
                idx_ret = gl.find("return true;", idx_r)
                if idx_ret != -1:
                    gl = gl[:idx_ret] + "  if (controlParam.size() > PRESSURE && controlParam[PRESSURE].min > -15000.0) { controlParam[PRESSURE].min = -15000.0; }\n  " + gl[idx_ret:]
                    with open(gl_p, "w", encoding="utf-8") as f:
                        f.write(gl)

    # 7) VocalTractLabApi.pyx: NUM_SECTIONS 93 -> 152
    pyx_p = os.path.join(src_dir, "vocaltractlab_cython", "VocalTractLabApi.pyx")
    if os.path.isfile(pyx_p):
        with open(pyx_p, "r", encoding="utf-8") as f:
            pyx = f.read()
        pyx = pyx.replace("cdef int NUM_SECTIONS = 93", "cdef int NUM_SECTIONS = 152", 1)
        with open(pyx_p, "w", encoding="utf-8") as f:
            f.write(pyx)

    print("[YAMA OK] Seslab-VTL v0.6 (80/38 + VF L2 Yumusak Mukoza + PR<0 + Burun Deligi Turb + Auto-Scale Transvelar v2) uygulandi.", flush=True)


def parse_speaker_shape(speaker_path: str, shape_name: str) -> np.ndarray:
    tree = ET.parse(speaker_path)
    root = tree.getroot()
    for sh in root.findall(".//vocal_tract_model/shapes/shape"):
        if sh.attrib.get("name") == shape_name:
            vals = [float(p.attrib["value"]) for p in sh.findall("param")]
            if len(vals) == 19:
                return np.array(vals, dtype=np.float32)
    raise ValueError(f"Speaker shape bulunamadi: {shape_name}")


def make_growl_track(speaker_path: str) -> np.ndarray:
    tract_a = parse_speaker_shape(speaker_path, "a")
    n = 1200  # 3.0s @ 400 Hz
    t = np.arange(n, dtype=np.float32) / SR_VTL_DEFAULT
    trk = np.zeros((n, 30), dtype=np.float32)
    trk[:, 11:30] = tract_a[None, :]
    f0 = 195.0 + 20.0 * np.sin(np.pi * t / 3.0) - 10.0 * (t / 3.0) + 2.0 * np.sin(2.0 * np.pi * 5.2 * t)
    trk[:, 0] = f0
    pr = np.full(n, 8500.0, dtype=np.float32)
    pr[:40] *= np.linspace(0.0, 1.0, 40)
    pr[-60:] *= np.linspace(1.0, 0.0, 60)
    trk[:, 1] = pr
    trk[:, 2] = 0.010
    trk[:, 3] = 0.020
    trk[:, 4] = 0.045
    trk[:, 5] = 1.22
    trk[:, 6] = 1.0
    trk[:, 7] = 0.05
    trk[:, 8] = 0.0
    trk[:, 9] = 25.0
    trk[:, 10] = -10.0
    return trk


def make_4way_breath_track(speaker_path: str, mode: str) -> np.ndarray:
    n = 1920  # 4.8s @ 400 Hz
    trk = np.zeros((n, 30), dtype=np.float32)
    if mode == "oral":
        tract = parse_speaker_shape(speaker_path, "@")
        tract[3] = -4.30 # JA dogal acik
        tract[5] = 1.00  # LD dudaklar acik
        tract[7] = -0.10 # VO velum siki kapali
    elif mode == "nasal":
        tract = parse_speaker_shape(speaker_path, "@")
        tract[3] = -0.50 # JA cene kapali
        tract[5] = -1.50 # LD dudaklar tam muhurlu
        tract[7] = 0.90  # VO velum tam acik
    else:
        raise ValueError(mode)

    trk[:, 11:30] = tract[None, :]
    trk[:, 0] = 210.0
    trk[:, 2] = 0.13
    trk[:, 3] = 0.13
    trk[:, 4] = 0.08
    trk[:, 5] = 1.22
    trk[:, 6] = 0.0
    trk[:, 7] = 0.0
    trk[:, 8] = 0.0
    trk[:, 9] = 0.0
    trk[:, 10] = -1.0

    def pulse(s_sec, e_sec, peak_pr):
        i0, i1 = int(s_sec * SR_VTL_DEFAULT), int(e_sec * SR_VTL_DEFAULT)
        L = i1 - i0
        w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(L, dtype=np.float32) / L))
        trk[i0:i1, 1] = peak_pr * w

    pulse(0.2, 1.2, -6000.0)
    pulse(1.6, 2.6, +6000.0)
    pulse(3.0, 3.9, -9500.0)
    pulse(3.9, 4.7, +8500.0)
    return trk


def run_render_job(work_dir, out_dir, speaker, m400_npy, tag, out_wav, env_ov, norm_rms=True):
    env = os.environ.copy()
    env.update(BASE_V06_ENV)
    env.update(env_ov)
    cmd = [
        sys.executable, "-u", __file__,
        "--mode", "render_track",
        "--work-dir", work_dir, "--out-dir", out_dir,
        "--speaker", speaker, "--track-npy", m400_npy,
        "--tag", tag, "--out-wav", out_wav,
    ]
    if not norm_rms:
        cmd.append("--no-rms-norm")
    subprocess.check_call(cmd, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_v06")
    parser.add_argument("--out-dir", default="/content/vtl_v06_out")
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
    state_p = os.path.join(args.work_dir, "v06_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v06_clip_meta.json")
    pf_spk = os.path.join(args.work_dir, "noriko_v06_negpr.speaker")

    if args.mode == "build":
        print("=== ASAMA 1: VERI INDIR + SESLAB-VTL v0.6 DERLE ===", flush=True)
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
        make_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75, allow_neg_pr=True)

        growl_3s = make_growl_track(pf_spk)
        oral_48 = make_4way_breath_track(pf_spk, "oral")
        nasal_48 = make_4way_breath_track(pf_spk, "nasal")

        np.savez(state_p, real_wav=real_wav, real_m400=real_m400)
        np.save(os.path.join(args.work_dir, "track_noriko.npy"), real_m400)
        np.save(os.path.join(args.work_dir, "track_growl_3s.npy"), growl_3s)
        np.save(os.path.join(args.work_dir, "track_oral_breath.npy"), oral_48)
        np.save(os.path.join(args.work_dir, "track_nasal_breath.npy"), nasal_48)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt}, f, ensure_ascii=False, indent=2)

        src_dir = os.path.join(args.work_dir, "vtl_src_v06")
        if os.path.exists(src_dir):
            shutil.rmtree(src_dir)
        subprocess.check_call(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src_dir}", shell=True)
        patch_seslab_vtl_v06(src_dir)
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src_dir}", shell=True)
        print("=== DERLEME TAMAMLANDI ===", flush=True)
        return

    if args.mode == "render_track":
        m400 = np.load(args.track_npy)
        ts0 = time.time()
        w = synth_vtl_400hz(m400, args.speaker, args.work_dir, f"v06_{args.tag}")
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
    print("=== ASAMA 2: VF YUMUSAK MUKOZA + 4 YONLU AGIZ/BURUN NEFES TESTI ===", flush=True)
    t0 = time.time()
    t_noriko = os.path.join(args.work_dir, "track_noriko.npy")
    t_growl = os.path.join(args.work_dir, "track_growl_3s.npy")
    t_oral = os.path.join(args.work_dir, "track_oral_breath.npy")
    t_nasal = os.path.join(args.work_dir, "track_nasal_breath.npy")

    # 1) Normal konusma referansi
    run_render_job(args.work_dir, args.out_dir, pf_spk, t_noriko, "N1_speech_check", "", {"SESLAB_VF_GAP": "1.0"}, norm_rms=False)
    w_n1_raw = np.load(os.path.join(args.work_dir, "wav_N1_speech_check.npy"))
    speech_raw_rms = float(np.sqrt(np.mean(w_n1_raw.astype(np.float64) ** 2)) + 1e-12)
    w_n1 = align_rms(w_n1_raw, 0.085)
    write_wav_24k(os.path.join(args.out_dir, "v06_N1_speech_check.wav"), w_n1)

    # 2) VF Seviye 2 Growl (sadece G1 hizli kontrol, hiz icin)
    growl_jobs = [
        ("G1_vf_soft_growl", "v06_G1_vf_soft_growl.wav", {"SESLAB_VF_COLL_MODE": "1", "SESLAB_VF_GAP": "0.08", "SESLAB_VF_F0": "72.0", "SESLAB_VF_DAMP": "0.18"}),
    ]
    growl_stats = {}
    growl_wavs = {}
    for tag, fn, env_ov in growl_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, t_noriko, tag, fn, env_ov, norm_rms=True)
        w = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        growl_wavs[tag] = w
        mid = w[int(0.5 * SR):max(int(2.5 * SR), len(w) - int(0.5 * SR))]
        sub_db = compute_band_db(mid, 50.0, 140.0, SR)
        f0_db = compute_band_db(mid, 160.0, 240.0, SR)
        hi_db = compute_band_db(mid, 3000.0, 10000.0, SR)
        growl_stats[tag] = {
            "wav": fn,
            "sub_50_140hz_db": sub_db,
            "f0_160_240hz_db": f0_db,
            "sub_minus_f0_db": round(sub_db - f0_db, 2),
            "crackle_3_10khz_db": hi_db,
            "centroid_hz": compute_spectral_centroid(mid, SR),
        }

    # 3) 4 Yonlu Agiz vs Burun Nefes (Alis + Veris)
    breath_gain = (0.085 / speech_raw_rms) * 2.5
    breath_jobs = [
        ("B1_oral_in_out",         "v06_B1_oral_in_out.wav",         t_oral,  {"SESLAB_VF_GAP": "1.0", "SESLAB_NASAL_TURB": "1"}),
        ("B2_nasal_in_out_noturb", "v06_B2_nasal_in_out_noturb.wav", t_nasal, {"SESLAB_VF_GAP": "1.0", "SESLAB_NASAL_TURB": "0"}),
        ("B3_nasal_in_out_turb",   "v06_B3_nasal_in_out_turb.wav",   t_nasal, {"SESLAB_VF_GAP": "1.0", "SESLAB_NASAL_TURB": "1"}),
    ]
    breath_stats = {}
    breath_wavs = {}
    for tag, fn, trk_p, env_ov in breath_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, trk_p, tag, "", env_ov, norm_rms=False)
        w_raw = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        w = np.clip(w_raw * breath_gain, -0.98, 0.98).astype(np.float32)
        write_wav_24k(os.path.join(args.out_dir, fn), w)
        breath_wavs[tag] = w
        s_in_c = w[int(0.35 * SR):int(1.05 * SR)]
        s_ex_c = w[int(1.75 * SR):int(2.45 * SR)]
        s_in_d = w[int(3.15 * SR):int(3.75 * SR)]
        s_ex_d = w[int(4.05 * SR):int(4.60 * SR)]
        breath_stats[tag] = {
            "wav": fn,
            "calm_inhale_db": compute_rms_db(s_in_c),
            "calm_exhale_db": compute_rms_db(s_ex_c),
            "deep_inhale_db": compute_rms_db(s_in_d),
            "deep_exhale_db": compute_rms_db(s_ex_d),
            "inhale_centroid_hz": compute_spectral_centroid(s_in_d, SR),
            "exhale_centroid_hz": compute_spectral_centroid(s_ex_d, SR),
        }

    # 4) Normal konusma regresyon kontrolu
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
    w16 = resample_poly(w_n1.astype(np.float32), 2, 3)
    hyp = (asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"}).get("text") or "").strip()
    cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
    buzz = round(float(compute_buzz93_db(w_n1, sr=SR)), 2)
    _, _, ref_bands = compute_ltas(real_wav, sr=SR)
    _, _, n1_bands = compute_ltas(w_n1, sr=SR)
    mel_l1 = compute_aligned_mel_l1(real_wav, w_n1, get_mel_spec, h_bv, device)
    speech_check = {
        "wav": "v06_N1_speech_check.wav",
        "cer_pct": cer,
        "mel_l1_vs_real": mel_l1,
        "buzz93_db": buzz,
        "delta_band_db_vs_real": {b: round(n1_bands[b] - ref_bands[b], 2) for b in n1_bands},
    }

    # 2x2 Grafik
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)

    for tag, col, lbl in [
        ("G1_vf_soft_growl", "#2563eb", "G1: Yumusak Mukoza (gap=0.08)"),
    ]:
        mid = growl_wavs[tag][int(0.5 * SR):max(int(2.5 * SR), len(growl_wavs[tag]) - int(0.5 * SR))]
        fr, pdb, _ = compute_ltas(mid, sr=SR)
        pdb_s = np.convolve(pdb, np.ones(7) / 7.0, mode="same")
        axes[0, 0].plot(fr / 1000.0, pdb_s, color=col, lw=1.8, label=lbl)
    axes[0, 0].axvspan(3.0, 10.0, color="#fee2e2", alpha=0.25, label="3-10 kHz Cizirti Bandi")
    axes[0, 0].set_xlim(0, 10); axes[0, 0].set_title("VF Seviye 2: Sert Duvar vs Yumusak Mukoza (0-10 kHz)")
    axes[0, 0].set_xlabel("Frekans (kHz)"); axes[0, 0].set_ylabel("dB/Hz")
    axes[0, 0].grid(alpha=0.25); axes[0, 0].legend(fontsize=8)

    for tag, col, lbl in [
        ("B2_nasal_in_out_noturb", "#9ca3af", "B2: Burun (Turb. Kapali)"),
        ("B3_nasal_in_out_turb", "#16a34a", "B3: Burun (Burun Deligi Dipol)"),
    ]:
        seg = breath_wavs[tag][int(3.15 * SR):int(3.75 * SR)]
        fr, pdb, _ = compute_ltas(seg, sr=SR)
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        axes[0, 1].plot(fr / 1000.0, pdb_s, color=col, lw=1.8, label=lbl)
    axes[0, 1].set_xlim(0, 12); axes[0, 1].set_title("Burun Deligi Dipol Etkisi: B2 vs B3 (Derin Alis)")
    axes[0, 1].set_xlabel("Frekans (kHz)"); axes[0, 1].set_ylabel("dB/Hz")
    axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=8)

    t_ax = np.arange(len(breath_wavs["B1_oral_in_out"])) / float(SR)
    win = 480
    for tag, col, lbl in [
        ("B1_oral_in_out", "#2563eb", "B1: Agizdan Nefes (Alis + Veris)"),
        ("B2_nasal_in_out_noturb", "#9ca3af", "B2: Burundan (Turbulans Kapali)"),
        ("B3_nasal_in_out_turb", "#16a34a", "B3: Burundan (Burun Deligi Turb.)"),
    ]:
        env_w = np.sqrt(np.convolve(breath_wavs[tag] ** 2, np.ones(win) / win, mode="same") + 1e-12)
        axes[1, 0].plot(t_ax, 20.0 * np.log10(env_w + 1e-9), color=col, lw=1.7, label=lbl)
    for (s, e, c, name) in [
        (0.2, 1.2, "#dbeafe", "Sakin Alis"),
        (1.6, 2.6, "#dcfce7", "Sakin Veris"),
        (3.0, 3.9, "#bfdbfe", "Derin Alis"),
        (3.9, 4.7, "#bbf7d0", "Derin Veris"),
    ]:
        axes[1, 0].axvspan(s, e, color=c, alpha=0.28)
        axes[1, 0].text((s + e) * 0.5, -12, name, ha="center", fontsize=7.5)
    axes[1, 0].set_ylim(-80, -5); axes[1, 0].set_xlim(0, 4.8)
    axes[1, 0].set_title("Agiz vs Burun Nefesi (Alis + Veris): 20ms RMS Zarfi")
    axes[1, 0].set_xlabel("Zaman (sn)"); axes[1, 0].set_ylabel("RMS (dB)")
    axes[1, 0].grid(alpha=0.25); axes[1, 0].legend(fontsize=8, loc="lower right")

    for tag, col, ls, lbl in [
        ("B1_oral_in_out", "#2563eb", "-", "B1: Agiz Alis"),
        ("B1_oral_in_out", "#60a5fa", "--", "B1: Agiz Veris"),
        ("B3_nasal_in_out_turb", "#16a34a", "-", "B3: Burun Alis (Turb.)"),
        ("B3_nasal_in_out_turb", "#4ade80", "--", "B3: Burun Veris (Turb.)"),
    ]:
        seg = breath_wavs[tag][int(3.15 * SR):int(3.75 * SR)] if "Alis" in lbl else breath_wavs[tag][int(4.05 * SR):int(4.60 * SR)]
        fr, pdb, _ = compute_ltas(seg, sr=SR)
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        axes[1, 1].plot(fr / 1000.0, pdb_s, color=col, ls=ls, lw=1.7, label=lbl)
    axes[1, 1].set_xlim(0, 12); axes[1, 1].set_title("Agiz vs Burun Nefes Spektrumu (Alis & Veris)")
    axes[1, 1].set_xlabel("Frekans (kHz)"); axes[1, 1].set_ylabel("dB/Hz")
    axes[1, 1].grid(alpha=0.25); axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    fig_p = os.path.join(args.out_dir, "seslab_vtl_v06_polish_grafik.png")
    plt.savefig(fig_p, dpi=140)
    plt.close(fig)

    summary = {
        "cid": cid, "ref_txt": ref_txt, "eval_elapsed_s": round(time.time() - t0, 1),
        "speech_check": speech_check,
        "growl": growl_stats,
        "breath": breath_stats,
    }
    with open(os.path.join(args.out_dir, "seslab_vtl_v06_polish_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v06_polish_media.tar.gz")
    out_files = [
        "v06_G0_vf_old_hard.wav", "v06_G1_vf_soft_growl.wav", "v06_G2_vf_soft_rasp.wav",
        "v06_B1_oral_in_out.wav", "v06_B2_nasal_in_out_noturb.wav", "v06_B3_nasal_in_out_turb.wav",
        "v06_N1_speech_check.wav",
        "seslab_vtl_v06_polish_grafik.png", "seslab_vtl_v06_polish_summary.json",
    ]
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in out_files:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v06_polish_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v06_polish_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.6 CILA TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
