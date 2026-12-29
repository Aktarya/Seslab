#!/usr/bin/env python3
"""
Seslab-VTL v0.5 — Kilitli 80/38 + VF L2 Tabani Uzerinde:
  1) Cift Yonlu Nefes (PR < 0) XML + C++ sinir duzeltmesi dogrulamasi (B0, B1, B2)
  2) Enerji Korunumlu, Cift Yonlu, Ornekleme-Hizindan-Bagimsiz Fiziksel transvelarCoupling (v2)
     vs Eski Tek Yonlu IIR (v1) vs Kapali (T0) kiyasi (noriko_val_00001)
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

BASE_V05_ENV = {
    "SESLAB_MUCOSAL_EPS": "0.0025",
    "SESLAB_THETA": "0.502",
    "SESLAB_NOISE_CUTOFF": "1200.0",
    "SESLAB_INNER_LEN": "0",
    "SESLAB_TRANSVELAR": "0",
    "SESLAB_TV_AREA": "2.5",
    "SESLAB_TV_MASS": "0.8",
    "SESLAB_TV_F0": "75.0",
    "SESLAB_TV_DAMP": "0.75",
    "SESLAB_FRIC_CUTOFF": "9000.0",
    "SESLAB_FRIC_GAIN": "1.45e-6",
    "SESLAB_BIDIR_BREATH": "1",
    "SESLAB_VF_LEVEL": "2",
    "SESLAB_VF_GAP": "1.0",
    "SESLAB_VENT_AREA": "1.1",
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


def patch_seslab_vtl_v05(src_dir: str):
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
        "  double seslabVfX, seslabVfV;\n"
        "  int seslabVfLevel;\n"
        "  double seslabVfGap, seslabVentArea, seslabVfRestArea, seslabVfF0, seslabVfDamp;\n"
        "  bool seslabBidirBreath;\n"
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
        "  seslabBidirBreath = (std::getenv(\"SESLAB_BIDIR_BREATH\") && std::atoi(std::getenv(\"SESLAB_BIDIR_BREATH\")) != 0);\n"
        "  seslabVfX = seslabVfRestArea / 2.4; seslabVfV = 0.0;"
    )
    assert old_opts in tdsc
    tdsc = tdsc.replace(old_opts, new_opts, 1)

    old_rm = "  glottalBernoulliFactor = 0.0;"
    new_rm = (
        "  glottalBernoulliFactor = 0.0;\n"
        "  seslabTvFlow = 0.0; seslabTvVol = 0.0;\n"
        "  double _vf_target_area = 0.03 + seslabVfGap * (seslabVfRestArea - 0.03);\n"
        "  seslabVfX = _vf_target_area / 2.4; seslabVfV = 0.0;"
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
        "    if (seslabVfLevel == 2) { _vf_area = 2.4 * seslabVfX; if (_vf_area < 0.015) _vf_area = 0.015; if (_vf_area > 2.5) _vf_area = 2.5; }\n"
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
        "    double _a_cur = 2.4 * seslabVfX; if (_a_cur < 0.015) _a_cur = 0.015;\n"
        "    double _vel = getCurrentIn(iff0) / _a_cur;\n"
        "    double _f_aero = (0.5 * (tubeSection[iv1].pressure + tubeSection[iff1].pressure) - 0.5 * AMBIENT_DENSITY_CGS * _vel * _vel) * 0.42;\n"
        "    if (_f_aero > 25000.0) _f_aero = 25000.0; if (_f_aero < -25000.0) _f_aero = -25000.0;\n"
        "    double _m = 0.15, _omega = 2.0 * 3.141592653589793 * seslabVfF0;\n"
        "    double _k = _m * _omega * _omega, _r = 2.0 * seslabVfDamp * _m * _omega;\n"
        "    double _f_rest = -_k * (seslabVfX - _x_target) - _r * seslabVfV;\n"
        "    double _f_coll = (seslabVfX < 0.015) ? (4.0 * _k * (0.015 - seslabVfX)) : 0.0;\n"
        "    seslabVfV += ((_f_aero + _f_rest + _f_coll) / _m) * timeStep;\n"
        "    seslabVfX += seslabVfV * timeStep;\n"
        "    if (seslabVfX < 0.006) { seslabVfX = 0.006; if (seslabVfV < 0.0) seslabVfV = 0.0; }\n"
        "    if (seslabVfX > 0.85) { seslabVfX = 0.85; if (seslabVfV > 0.0) seslabVfV = 0.0; }\n"
        "    double _a_new = 2.4 * seslabVfX; if (_a_new < 0.015) _a_new = 0.015;\n"
        "    tubeSection[iff0].area = _a_new; tubeSection[iff0].volume = _a_new * tubeSection[iff0].length;\n"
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
        "    double massRatio = (mSec->wallMass > 0.05) ? (mSec->wallMass / Tube::STANDARD_WALL_MASS_CGS) : 1.0;\n"
        "    double stiffRatio = (mSec->wallStiffness > 100.0) ? (mSec->wallStiffness / Tube::STANDARD_WALL_STIFFNESS_CGS) : 1.0;\n"
        "    double resRatio = (mSec->wallResistance > 10.0) ? (mSec->wallResistance / Tube::STANDARD_WALL_RESISTANCE_CGS) : 1.0;\n"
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

    print("[YAMA OK] Seslab-VTL v0.5 (80/38 + VF L2 + PR<0 XML/C++ + Fiziksel Bidir Transvelar v2) uygulandi.", flush=True)


def make_breath_track(ref_m400: np.ndarray) -> np.ndarray:
    pr, f0 = ref_m400[:, 1], ref_m400[:, 0]
    voiced = np.where((pr > 5000.0) & (f0 > 170.0) & (f0 < 280.0))[0]
    idx = int(voiced[len(voiced) // 2]) if len(voiced) > 0 else len(ref_m400) // 2
    base_frame = ref_m400[idx].copy()
    base_frame[0] = 220.0
    base_frame[1] = 8000.0

    breath = np.repeat(base_frame[None, :], 1600, axis=0).astype(np.float32)
    for t in range(320, 1280):
        breath[t, 2] = 0.20   # XB acik
        breath[t, 3] = 0.20   # XT acik
        breath[t, 4] = 0.16   # CA acik
        breath[t, 10] = -1.0  # AS guclu nefes gurultusu
    breath[320:440, 1] = 0.0
    w_calm = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(400) / 400.0))
    breath[440:840, 1] = -5500.0 * w_calm
    w_deep = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(360) / 360.0))
    breath[840:1200, 1] = -9500.0 * w_deep
    breath[1200:1280, 1] = 0.0
    ramp = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    breath[:16, 1] *= ramp
    breath[-16:, 1] *= ramp[::-1]
    return breath


def run_render_job(work_dir, out_dir, speaker, m400_npy, tag, out_wav, env_ov, norm_rms=True):
    env = os.environ.copy()
    env.update(BASE_V05_ENV)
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
    parser.add_argument("--work-dir", default="/content/vtl_v05")
    parser.add_argument("--out-dir", default="/content/vtl_v05_out")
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
    state_p = os.path.join(args.work_dir, "v05_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v05_clip_meta.json")
    pf_spk = os.path.join(args.work_dir, "noriko_v05_negpr.speaker")

    if args.mode == "build":
        print("=== ASAMA 1: VERI INDIR + SESLAB-VTL v0.5 DERLE ===", flush=True)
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
        breath_4s = make_breath_track(real_m400)
        np.savez(state_p, real_wav=real_wav, real_m400=real_m400)
        np.save(os.path.join(args.work_dir, "track_noriko.npy"), real_m400)
        np.save(os.path.join(args.work_dir, "track_breath_4s.npy"), breath_4s)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt}, f, ensure_ascii=False, indent=2)
        make_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75, allow_neg_pr=True)

        src_dir = os.path.join(args.work_dir, "vtl_src_v05")
        if os.path.exists(src_dir):
            shutil.rmtree(src_dir)
        subprocess.check_call(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src_dir}", shell=True)
        patch_seslab_vtl_v05(src_dir)
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src_dir}", shell=True)
        print("=== DERLEME TAMAMLANDI ===", flush=True)
        return

    if args.mode == "render_track":
        m400 = np.load(args.track_npy)
        ts0 = time.time()
        w = synth_vtl_400hz(m400, args.speaker, args.work_dir, f"v05_{args.tag}")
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
    print("=== ASAMA 2: NEFES (PR<0) + FIZIKSEL TRANSVELAR v2 TESTI ===", flush=True)
    t0 = time.time()
    t_noriko = os.path.join(args.work_dir, "track_noriko.npy")
    t_breath = os.path.join(args.work_dir, "track_breath_4s.npy")

    # Part A: Cift yonlu nefes (B0 stok vs B1 acik VF vs B2 yarim dar VF)
    breath_jobs = [
        ("B0_breath_stock",  "v05_B0_breath_stock.wav",  {"SESLAB_BIDIR_BREATH": "0", "SESLAB_VF_LEVEL": "0"}),
        ("B1_breath_open",   "v05_B1_breath_open.wav",   {"SESLAB_BIDIR_BREATH": "1", "SESLAB_VF_LEVEL": "2", "SESLAB_VF_GAP": "1.0"}),
        ("B2_breath_narrow", "v05_B2_breath_narrow.wav", {"SESLAB_BIDIR_BREATH": "1", "SESLAB_VF_LEVEL": "1", "SESLAB_VF_GAP": "0.35"}),
    ]
    breath_stats = {}
    breath_wavs = {}
    for tag, fn, env_ov in breath_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, t_breath, tag, "", env_ov, norm_rms=False)
        w = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        sp_rms = float(np.sqrt(np.mean(w[int(0.1*SR):int(0.7*SR)]**2)) + 1e-12)
        w_scaled = np.clip(w * (0.085 / sp_rms), -0.98, 0.98).astype(np.float32)
        write_wav_24k(os.path.join(args.out_dir, fn), w_scaled)
        breath_wavs[tag] = w_scaled
        s_speech = w_scaled[int(0.1*SR):int(0.7*SR)]
        s_calm = w_scaled[int(1.25*SR):int(1.95*SR)]
        s_deep = w_scaled[int(2.25*SR):int(2.85*SR)]
        breath_stats[tag] = {
            "wav": fn,
            "speech_rms_db": compute_rms_db(s_speech),
            "inhale_calm_rms_db": compute_rms_db(s_calm),
            "inhale_deep_rms_db": compute_rms_db(s_deep),
            "inhale_deep_centroid_hz": compute_spectral_centroid(s_deep, sr=SR),
        }

    # Part B: Transvelar kiyasi (T0 kapali vs T1 eski IIR vs T2 yeni fiziksel bidir)
    tv_jobs = [
        ("T0_tv_off",      "v05_T0_tv_off.wav",      "T0: Transvelar Kapali",          {"SESLAB_TRANSVELAR": "0"}),
        ("T1_tv_old_iir",  "v05_T1_tv_old_iir.wav",  "T1: Eski Tek-Yonlu IIR (v1)",    {"SESLAB_TRANSVELAR": "1"}),
        ("T2_tv_new_phys", "v05_T2_tv_new_phys.wav", "T2: Yeni Fiziksel Bidir (v2)",   {"SESLAB_TRANSVELAR": "2"}),
    ]
    for tag, fn, _, env_ov in tv_jobs:
        run_render_job(args.work_dir, args.out_dir, pf_spk, t_noriko, tag, fn, env_ov, norm_rms=True)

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

    tv_results = {}
    ltas_tv = {}
    freqs_r, psd_r, ref_bands = compute_ltas(real_wav, sr=SR)
    ltas_tv["A_real"] = (freqs_r, psd_r, "A: Gercek Noriko")
    for tag, fn, label, _ in tv_jobs:
        w = np.load(os.path.join(args.work_dir, f"wav_{tag}.npy"))
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        hyp = (asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"}).get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        fr, pdb, band_db = compute_ltas(w, sr=SR)
        ltas_tv[tag] = (fr, pdb, label)
        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)
        tv_results[tag] = {
            "wav": fn, "label": label, "cer_pct": cer, "mel_l1_vs_real": mel_l1,
            "buzz93_db": buzz, "delta_band_db_vs_real": delta_bands,
        }

    # 2x2 Grafik
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)

    # 1) Cift yonlu nefes RMS zarfi
    t_ax = np.arange(len(breath_wavs["B0_breath_stock"])) / float(SR)
    win = 480
    for tag, col, lbl in [
        ("B0_breath_stock", "#6b7280", "B0: Stok (ters akis gurultusu kapali)"),
        ("B1_breath_open", "#2563eb", "B1: Cift Yonlu Nefes (VF Acik)"),
        ("B2_breath_narrow", "#16a34a", "B2: Cift Yonlu Nefes (VF=0.35 Bogaz)"),
    ]:
        env_w = np.sqrt(np.convolve(breath_wavs[tag]**2, np.ones(win)/win, mode="same") + 1e-12)
        axes[0, 0].plot(t_ax, 20*np.log10(env_w + 1e-9), color=col, lw=1.7, label=lbl)
    axes[0, 0].axvspan(1.1, 2.1, color="#dbeafe", alpha=0.30, label="Sakin (-5500 dPa)")
    axes[0, 0].axvspan(2.1, 3.0, color="#fee2e2", alpha=0.30, label="Derin (-9500 dPa)")
    axes[0, 0].set_ylim(-85, -5); axes[0, 0].set_xlim(0, 4.0)
    axes[0, 0].set_title("Cift Yonlu Nefes (PR < 0): 20ms RMS Zarfi (dB)")
    axes[0, 0].set_xlabel("Zaman (sn)"); axes[0, 0].set_ylabel("RMS (dB)")
    axes[0, 0].grid(alpha=0.25); axes[0, 0].legend(fontsize=7.5)

    # 2) Derin nefes spektrumu (B0 vs B1 vs B2)
    for tag, col, lbl in [
        ("B0_breath_stock", "#6b7280", "B0: Stok"),
        ("B1_breath_open", "#2563eb", "B1: Acik Nefes"),
        ("B2_breath_narrow", "#16a34a", "B2: VF=0.35 Bogaz Nefesi"),
    ]:
        s_deep = breath_wavs[tag][int(2.25*SR):int(2.85*SR)]
        fr, pdb, _ = compute_ltas(s_deep, sr=SR)
        pdb_s = np.convolve(pdb, np.ones(9)/9.0, mode="same")
        axes[0, 1].plot(fr/1000.0, pdb_s, color=col, lw=1.8, label=lbl)
    axes[0, 1].set_title("Derin Nefes Alma (-9500 dPa) Spektrumu (0-12 kHz)")
    axes[0, 1].set_xlim(0, 12); axes[0, 1].set_xlabel("Frekans (kHz)"); axes[0, 1].set_ylabel("dB/Hz")
    axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=8)

    # 3) Transvelar LTAS (0-2 kHz dusuk frekans yakin cekim!)
    for tag, col, lw in [
        ("A_real", "#111827", 2.2),
        ("T0_tv_off", "#2563eb", 1.7),
        ("T1_tv_old_iir", "#dc2626", 1.8),
        ("T2_tv_new_phys", "#16a34a", 2.0),
    ]:
        fr, pdb, lbl = ltas_tv[tag]
        pdb_s = np.convolve(pdb, np.ones(5)/5.0, mode="same")
        axes[1, 0].plot(fr, pdb_s, color=col, lw=lw, label=lbl)
    axes[1, 0].set_title("Transvelar Kiyasi (0-1500 Hz): Eski IIR vs Yeni Enerji-Korunumlu")
    axes[1, 0].set_xlim(0, 1500); axes[1, 0].set_xlabel("Frekans (Hz)"); axes[1, 0].set_ylabel("dB/Hz")
    axes[1, 0].grid(alpha=0.25); axes[1, 0].legend(fontsize=8)

    # 4) Transvelar bant farklari (0-300Hz, 0.3-1kHz, Mel L1)
    tk = [j[0] for j in tv_jobs]
    tl = ["T0: Kapali", "T1: Eski IIR\n(Tek-Yonlu)", "T2: Yeni Fiziksel\n(Cift-Yonlu)"]
    tx = np.arange(len(tk))
    axes[1, 1].bar(tx - 0.2, [tv_results[k]["delta_band_db_vs_real"]["0-300Hz"] for k in tk], 0.35, color="#dc2626", label="0-300 Hz Delta dB")
    axes[1, 1].bar(tx + 0.2, [tv_results[k]["delta_band_db_vs_real"]["0.3-1kHz"] for k in tk], 0.35, color="#2563eb", label="0.3-1 kHz Delta dB")
    axes[1, 1].axhline(0.0, color="#111827", lw=1.0)
    axes[1, 1].set_xticks(tx); axes[1, 1].set_xticklabels(tl, fontsize=8.5)
    axes[1, 1].set_title("Transvelar Alt-Bant Sismesi Kontrolu (0=En Iyi)")
    axes[1, 1].set_ylabel("Delta dB vs Gercek Noriko")
    axes[1, 1].grid(axis="y", alpha=0.25); axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    fig_p = os.path.join(args.out_dir, "seslab_vtl_v05_breath_tv_grafik.png")
    plt.savefig(fig_p, dpi=140)
    plt.close(fig)

    summary = {
        "cid": cid, "ref_txt": ref_txt, "eval_elapsed_s": round(time.time() - t0, 1),
        "breath": breath_stats, "transvelar": tv_results,
    }
    with open(os.path.join(args.out_dir, "seslab_vtl_v05_breath_tv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v05_breath_tv_media.tar.gz")
    out_files = [
        "v05_B0_breath_stock.wav", "v05_B1_breath_open.wav", "v05_B2_breath_narrow.wav",
        "v05_T0_tv_off.wav", "v05_T1_tv_old_iir.wav", "v05_T2_tv_new_phys.wav",
        "seslab_vtl_v05_breath_tv_grafik.png", "seslab_vtl_v05_breath_tv_summary.json",
    ]
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in out_files:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v05_breath_tv_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v05_breath_tv_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.5 NEFES + TRANSVELAR TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
