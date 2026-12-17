#!/usr/bin/env python3
"""
Faz 2 Adim 1 (Tur 2 Parcali Optimizasyon):
Mevcut noriko_w02_opt.speaker + Yeni 20h 400.909 Hz W3 Motorlari uzerinde
4-Asamali Fiziksel Blok Koordinat Inisi (A -> B1 -> B2 -> C) + WavLM-SV Konusmaci Kimligi:
  - Nefes/sessizlik kareleri tamamen maskelenmis saf otumlu unlu cekirdekleri uzerinde olcum.
  - Blok A  (4p: Glottis RT/RL/RF0/CL)         -> Kaynak spektral egim + harmoniklik/duzluk (200 tur)
  - Blok B1 (5p: Bogaz/Girtlak/Bosluk)         -> Unlu-maskeli LTAS (2-5 kHz F3-F4 boru imzasi) (250 tur)
  - Blok B2 (8p: Damak/Cene/Dis/Dil)           -> Unlu-maskeli MFCC 1-13 + spektral sekil + Mel100 (350 tur)
  - Blok C  (17p: Dar Ortak Cila, sigma0=0.07) -> Birlesik fiziksel skor + WavLM-SV konusmaci kimligi (200 tur)
Eski noriko_w02_opt.speaker ASLA ezilmez; sonuc noriko_w02_round2_opt.speaker olarak kaydedilir.
"""
import argparse
import datetime
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import wave
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

optuna.logging.set_verbosity(optuna.logging.WARNING)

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

# 17 parametrenin tamami 3 fiziksel blokta kapsanir (4 + 5 + 8 = 17)
BLOCK_A_KEYS = ["RT", "RL", "RF0", "CL"]
BLOCK_B1_KEYS = ["pharynx_depth", "pharynx_y", "larynx_scale", "epiglottis_scale", "cavity_scale"]
BLOCK_B2_KEYS = ["palate_x", "palate_z", "palate_h", "palate_angle", "jaw_x", "jaw_h", "teeth_h", "tongue_scale"]
ALL_17_KEYS = BLOCK_A_KEYS + BLOCK_B1_KEYS + BLOCK_B2_KEYS
assert len(ALL_17_KEYS) == 17

PARAM_BOUNDS_R2 = {
    "RT": (0.20, 0.55),
    "RL": (0.65, 1.35),
    "RF0": (150.0, 280.0),
    "CL": (0.10, 0.45),
    "pharynx_depth": (0.85, 1.15),
    "pharynx_y": (0.86, 1.14),
    "larynx_scale": (0.85, 1.15),
    "epiglottis_scale": (0.85, 1.15),
    "cavity_scale": (0.86, 1.14),
    "palate_x": (0.85, 1.15),
    "palate_z": (0.85, 1.15),
    "palate_h": (0.85, 1.15),
    "palate_angle": (0.88, 1.12),
    "jaw_x": (0.85, 1.15),
    "jaw_h": (0.85, 1.15),
    "teeth_h": (0.85, 1.15),
    "tongue_scale": (0.86, 1.14),
}


def denorm_keys(u_dict, keys):
    return {k: PARAM_BOUNDS_R2[k][0] + u_dict[k] * (PARAM_BOUNDS_R2[k][1] - PARAM_BOUNDS_R2[k][0]) for k in keys}


def norm01_keys(p_dict, keys):
    return {
        k: float(np.clip((p_dict[k] - PARAM_BOUNDS_R2[k][0]) / (PARAM_BOUNDS_R2[k][1] - PARAM_BOUNDS_R2[k][0]), 0.0, 1.0))
        for k in keys
    }


def _scale_attr(elem, key: str, factor: float):
    if elem is not None and key in elem.attrib:
        elem.attrib[key] = f"{float(elem.attrib[key]) * factor:.4f}"


def _scale_points_str(points_str: str, factor: float) -> str:
    vals = [float(tok) * factor for tok in points_str.strip().split()]
    return " ".join(f"{v:.4g}" for v in vals) + " "


def build_speaker_xml(base_spk_xml: str, out_xml_path: str, p: dict):
    root = ET.fromstring(base_spk_xml)
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            gm.attrib["selected"] = "1"
            for pm in gm.findall("./static_params/param"):
                nm = pm.attrib.get("name")
                if nm in p:
                    pm.attrib["neutral"] = f"{p[nm]:.6f}"
        else:
            gm.attrib["selected"] = "0"

    pal = root.find(".//palate")
    if pal is not None:
        for i, rib in enumerate(pal.findall("./rib")):
            pts = rib.attrib.get("points")
            if pts:
                vals = [float(tok) for tok in pts.strip().split()]
                if len(vals) >= 12:
                    vals[0] *= p["palate_x"]
                    vals[1] *= p["palate_h"]
                    vals[2] *= p["palate_z"]
                    vals[3] *= p["palate_x"]
                    vals[4] *= p["palate_h"]
                    vals[5] *= p["palate_z"]
                    vals[6] *= p["palate_x"]
                    vals[7] *= p["palate_h"]
                    vals[8] *= p["palate_z"]
                    vals[9] *= p["palate_x"]
                    vals[10] *= p["palate_h"]
                    vals[11] *= p["palate_z"]
                    rib.attrib["points"] = " ".join(f"{v:.4g}" for v in vals) + " "
            _scale_attr(rib, "angle", p["palate_angle"])

    jaw = root.find(".//jaw")
    if jaw is not None:
        for rib in jaw.findall("./rib"):
            pts = rib.attrib.get("points")
            if pts:
                vals = [float(tok) for tok in pts.strip().split()]
                for k in range(0, len(vals), 3):
                    vals[k] *= p["jaw_x"]
                    if k + 1 < len(vals):
                        vals[k + 1] *= p["jaw_h"]
                rib.attrib["points"] = " ".join(f"{v:.4g}" for v in vals) + " "
        teeth = jaw.find("./teeth")
        _scale_attr(teeth, "height", p["teeth_h"])

    phx = root.find(".//pharynx")
    if phx is not None:
        _scale_attr(phx, "upper_depth", p["pharynx_depth"])
        _scale_attr(phx, "lower_depth", p["pharynx_depth"])
        _scale_attr(phx, "top_rib_y", p["pharynx_y"])
        _scale_attr(phx, "bottom_rib_y", p["pharynx_y"])
        for rib in phx.findall("./rib"):
            pts = rib.attrib.get("points")
            if pts:
                rib.attrib["points"] = _scale_points_str(pts, p["pharynx_depth"])
    subg = root.find(".//subglottal_cavity")
    _scale_attr(subg, "length", p["pharynx_y"])

    lrx = root.find(".//larynx")
    if lrx is not None:
        _scale_attr(lrx, "upper_depth", p["larynx_scale"])
        _scale_attr(lrx, "lower_depth", p["larynx_scale"])
        for rib in lrx.findall("./rib"):
            pts = rib.attrib.get("points")
            if pts:
                rib.attrib["points"] = _scale_points_str(pts, p["larynx_scale"])
    epi = root.find(".//epiglottis")
    if epi is not None:
        _scale_attr(epi, "width", p["epiglottis_scale"])
        _scale_attr(epi, "height", p["epiglottis_scale"])
        _scale_attr(epi, "depth", p["epiglottis_scale"])

    tng = root.find(".//tongue")
    if tng is not None:
        _scale_attr(tng, "body_radius", p["tongue_scale"])
        _scale_attr(tng, "tip_radius", p["tongue_scale"])
    vel = root.find(".//velum")
    if vel is not None:
        _scale_attr(vel, "uvula_width", p["tongue_scale"])
    lips = root.find(".//lips")
    if lips is not None:
        _scale_attr(lips, "width", p["tongue_scale"])

    nas = root.find(".//nasal_cavity")
    if nas is not None:
        _scale_attr(nas, "length", p["cavity_scale"])
    pir = root.find(".//piriform_fossa")
    if pir is not None:
        _scale_attr(pir, "length", p["cavity_scale"])
        _scale_attr(pir, "volume", p["cavity_scale"])

    tree = ET.ElementTree(root)
    tree.write(out_xml_path, encoding="utf-8", xml_declaration=True)


def load_wav_24k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr_in = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_in == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    elif sr_in != SR:
        y = librosa.resample(y, orig_sr=sr_in, target_sr=SR).astype(np.float32)
    return y


def read_base_glottis_center(base_spk_xml: str) -> dict:
    center = {k: 1.0 for k in ALL_17_KEYS}
    center.update({"RT": 0.2917, "RL": 0.8302, "RF0": 182.97, "CL": 0.3378})
    root = ET.fromstring(base_spk_xml)
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            for pm in gm.findall("./static_params/param"):
                nm = pm.attrib.get("name")
                if nm in ("RT", "RL", "RF0", "CL") and "neutral" in pm.attrib:
                    center[nm] = float(pm.attrib["neutral"])
    return center


def download_calibration_clips(gd, drive_folder: str, work_dir: str, n_train: int = 16, n_val: int = 4):
    wav_dir = os.path.join(work_dir, "clips")
    os.makedirs(wav_dir, exist_ok=True)
    val_tar = os.path.join(work_dir, "noriko_24k_val.tar")
    gd.download_file(drive_folder, "noriko_24k_val.tar", val_tar)
    val_wavs = []
    with tarfile.open(val_tar, "r") as tf:
        members = sorted([m for m in tf.getmembers() if m.name.endswith(".wav")], key=lambda x: x.name)
        step = max(1, len(members) // max(1, n_val))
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
            members = sorted([m for m in tf.getmembers() if m.name.endswith(".wav")], key=lambda x: x.name)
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


# -------------------- FIZIKSEL OLCEKLI AKUSTIK ANALIZ (UNLU MASKELI) --------------------
MEL_BASIS_100 = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=100, fmin=0, fmax=12000)
FREQS_513 = np.linspace(0.0, SR / 2.0, 513)
IDX_LOW = (FREQS_513 >= 100.0) & (FREQS_513 < 800.0)
IDX_MID = (FREQS_513 >= 800.0) & (FREQS_513 < 2200.0)
IDX_F34 = (FREQS_513 >= 2000.0) & (FREQS_513 <= 5200.0)
IDX_HI = (FREQS_513 >= 2200.0) & (FREQS_513 <= 7500.0)
IDX_LTAS = (FREQS_513 >= 150.0) & (FREQS_513 <= 7500.0)


def extract_spectral_bundle(y: np.ndarray):
    """Tek bir 24 kHz dalgadan Mel100, MFCC, STFT gucu, spektral duzluk ve bant enerjilerini cikarir."""
    S_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=256, window="hann"))
    S_pow = (S_mag ** 2) + 1e-10
    S_db = 10.0 * np.log10(S_pow)
    mel_db = librosa.power_to_db(MEL_BASIS_100 @ S_pow, ref=1.0)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=14)[1:]  # (13, T)
    flat = librosa.feature.spectral_flatness(S=S_mag + 1e-8)[0]  # (T,)
    rms = librosa.feature.rms(S=S_mag, frame_length=1024)[0]  # (T,)

    # Bant ortalamalari (dB) -> Glottis spektral egim imzasi
    e_low = np.mean(S_db[IDX_LOW, :], axis=0)
    e_mid = np.mean(S_db[IDX_MID, :], axis=0)
    e_hi = np.mean(S_db[IDX_HI, :], axis=0)
    tilt_lm = e_low - e_mid   # H1-H2 / alt-orta egim vekili
    tilt_lh = e_low - e_hi    # H1-A3 / glottis kapanma keskinligi vekili
    return {
        "S_db": S_db,
        "mel_db": mel_db,
        "mfcc": mfcc,
        "flat": flat,
        "rms": rms,
        "tilt_lm": tilt_lm,
        "tilt_lh": tilt_lh,
    }


def compute_vowel_and_speech_masks(ref_bundle: dict, g_mat_400: np.ndarray):
    """
    Nefes alma, sessizlik ve sert surtunmeli unsuzleri disarida birakan maskeler:
    - speech_mask: Konusma kareleri (nefes/sessizlik haric)
    - vowel_mask : Kararli, yuksek enerjili, dusuk duzluklu (harmonik) otumlu unlu cekirdekleri
    """
    T = ref_bundle["mel_db"].shape[1]
    rms = ref_bundle["rms"]
    flat = ref_bundle["flat"]
    # W3 motorundan PR (basinc) bilgisini 93.75 Hz STFT karesine hizala
    pr_400 = g_mat_400[:, 1]
    pr_t = np.interp(np.linspace(0, 1, T), np.linspace(0, 1, len(pr_400)), pr_400)

    rms_p35 = float(np.percentile(rms, 35))
    rms_p55 = float(np.percentile(rms, 55))
    # Konusma maskesi: nefes/sessizlik haric
    speech_mask = (rms > max(0.018, rms_p35)) & (pr_t > 2200.0)
    # Unlu cekirdek maskesi: yuksek enerji + yuksek harmoniklik (dusuk spectral flatness) + aktif PR
    vowel_mask = (rms > max(0.030, rms_p55)) & (flat < 0.06) & (pr_t > 2800.0)
    if np.sum(vowel_mask) < 8:
        vowel_mask = (rms > max(0.020, rms_p35)) & (flat < 0.12)
    if np.sum(speech_mask) < 8:
        speech_mask = rms > np.percentile(rms, 30)
    return speech_mask, vowel_mask


def compute_block_losses(clip_info: dict, syn_y: np.ndarray) -> dict:
    """Her fiziksel blok icin ozel ayrik kayiplari dondurur."""
    L = min(len(clip_info["ref_y"]), len(syn_y))
    if L < 2048:
        return {"A_glottis": 999.0, "B1_ltas": 999.0, "B2_formant": 999.0, "phys_combined": 999.0}
    sy = syn_y[:L]
    mx = float(np.max(np.abs(sy)))
    if mx < 1e-5 or not np.isfinite(mx):
        return {"A_glottis": 999.0, "B1_ltas": 999.0, "B2_formant": 999.0, "phys_combined": 999.0}
    sy = sy / mx * 0.92

    sb = extract_spectral_bundle(sy)
    rb = clip_info["ref_bundle"]
    T = min(rb["mel_db"].shape[1], sb["mel_db"].shape[1])
    vm = clip_info["vowel_mask"][:T]
    sm = clip_info["speech_mask"][:T]
    if np.sum(vm) < 4:
        vm = np.ones(T, dtype=bool)
    if np.sum(sm) < 4:
        sm = np.ones(T, dtype=bool)

    # 1) BLOK A (Glottis / Kaynak): Spektral egim (alt-orta, alt-ust) + harmoniklik (log-flatness)
    d_tilt_lm = float(np.mean(np.abs(rb["tilt_lm"][:T][vm] - sb["tilt_lm"][:T][vm])))
    d_tilt_lh = float(np.mean(np.abs(rb["tilt_lh"][:T][vm] - sb["tilt_lh"][:T][vm])))
    r_lflat = np.log10(rb["flat"][:T][vm] + 1e-5)
    s_lflat = np.log10(sb["flat"][:T][vm] + 1e-5)
    d_flat = float(np.mean(np.abs(r_lflat - s_lflat))) * 4.0  # dB olcegine yaklastir
    loss_A = 0.40 * d_tilt_lh + 0.35 * d_tilt_lm + 0.25 * d_flat

    # 2) BLOK B1 (Arka Bosluk / Boru Uzunlugu): Unlu-maskeli LTAS (ozellikle 2-5 kHz F3-F4)
    r_ltas_all = np.mean(rb["S_db"][:, :T][:, vm], axis=1)
    s_ltas_all = np.mean(sb["S_db"][:, :T][:, vm], axis=1)
    # Ortalama merkezle (sadece sekil / rezonans tepeleri, ses siddeti degil)
    r_ltas_c = r_ltas_all[IDX_LTAS] - np.mean(r_ltas_all[IDX_LTAS])
    s_ltas_c = s_ltas_all[IDX_LTAS] - np.mean(s_ltas_all[IDX_LTAS])
    ltas_full_l1 = float(np.mean(np.abs(r_ltas_c - s_ltas_c)))

    r_f34 = r_ltas_all[IDX_F34] - np.mean(r_ltas_all[IDX_F34])
    s_f34 = s_ltas_all[IDX_F34] - np.mean(s_ltas_all[IDX_F34])
    ltas_f34_l1 = float(np.mean(np.abs(r_f34 - s_f34)))
    # Kare bazli F3-F4 spektral sekil tutarliligi
    rm_hi = rb["mel_db"][50:88, :T][:, vm]
    sm_hi = sb["mel_db"][50:88, :T][:, vm]
    rm_hi = rm_hi - np.mean(rm_hi, axis=0, keepdims=True)
    sm_hi = sm_hi - np.mean(sm_hi, axis=0, keepdims=True)
    frame_f34_l1 = float(np.mean(np.abs(rm_hi - sm_hi)))
    loss_B1 = 0.45 * ltas_f34_l1 + 0.30 * ltas_full_l1 + 0.25 * frame_f34_l1

    # 3) BLOK B2 (On Agiz / Damak / Dil): Unlu-maskeli MFCC 1-13 + spektral sekil + konusma Mel100
    mfcc_l1 = float(np.mean(np.abs(rb["mfcc"][:, :T][:, vm] - sb["mfcc"][:, :T][:, vm])))
    rm_v = rb["mel_db"][:, :T][:, vm]
    sm_v = sb["mel_db"][:, :T][:, vm]
    shape_l1 = float(np.mean(np.abs((rm_v - np.mean(rm_v, axis=0, keepdims=True)) - (sm_v - np.mean(sm_v, axis=0, keepdims=True)))))
    mel_sp_l1 = float(np.mean(np.abs(rb["mel_db"][:, :T][:, sm] - sb["mel_db"][:, :T][:, sm])))
    loss_B2 = 0.40 * mfcc_l1 + 0.35 * shape_l1 + 0.25 * mel_sp_l1

    # Birlesik fiziksel skor (Blok C icin)
    phys_combined = 0.22 * loss_A + 0.33 * loss_B1 + 0.45 * loss_B2
    return {
        "A_glottis": loss_A,
        "B1_ltas": loss_B1,
        "B2_formant": loss_B2,
        "phys_combined": phys_combined,
    }


class WavLMSpeakerVerifier:
    """microsoft/wavlm-base-plus-sv (VoxCeleb1 EER ~0.84%) ile GPU batch konusmaci kimligi olcumu."""
    def __init__(self, device):
        from transformers import AutoFeatureExtractor, AutoModelForAudioXVector
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.model = AutoModelForAudioXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def embed_batch_24k(self, wavs_24k: list) -> torch.Tensor:
        wavs_16k = [resample_poly(w, 2, 3).astype(np.float32) for w in wavs_24k]
        inp = self.fe(wavs_16k, sampling_rate=16000, padding=True, return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            emb = self.model(**inp).embeddings
        return F.normalize(emb.float(), dim=-1)


def prepare_w3_motor_clip(inv_net, ck, device, wav_path: str, out_mot_path: str, max_sec: float):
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

    sr_vtl = float(ck["sr_vtl"])
    n_vtl = max(20, int(round(len(y) * sr_vtl / SR)))
    mel_400, rms_400 = compute_400hz_audio_feats(y, n_vtl, sr_vtl)
    log_rms = ((np.log(rms_400.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
    feat81 = np.concatenate([mel_400.astype(np.float32), log_rms], axis=0)
    tf81 = torch.from_numpy(feat81).unsqueeze(0).to(device)

    m_mean = np.asarray(ck["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck["m_std"], dtype=np.float32)
    lo_30 = np.asarray(ck["lo_30"], dtype=np.float32)
    hi_30 = np.asarray(ck["hi_30"], dtype=np.float32)

    with torch.inference_mode():
        mn = inv_net(tf81).squeeze(0).cpu().numpy()
    mp = np.clip(mn * m_std[:, None] + m_mean[:, None], lo_30[:, None], hi_30[:, None]).T  # (T_400, 30)
    g_mat = mp[:, :11]
    t_mat = mp[:, 11:]

    with open(out_mot_path, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{mp.shape[0]}\n")
        for i in range(mp.shape[0]):
            f.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

    med_f0 = float(np.median(g_mat[:, 0][g_mat[:, 1] > 2000.0])) if np.any(g_mat[:, 1] > 2000.0) else float(np.median(g_mat[:, 0]))
    ref_bundle = extract_spectral_bundle(y)
    speech_mask, vowel_mask = compute_vowel_and_speech_masks(ref_bundle, g_mat)
    return {
        "mot_path": out_mot_path,
        "ref_wav": trim_wav,
        "ref_y": y,
        "ref_bundle": ref_bundle,
        "speech_mask": speech_mask,
        "vowel_mask": vowel_mask,
        "med_f0_hz": med_f0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-dataset-folder", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-w3-folder", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-dst-folder", default="Projeler/Seslab/models/step1-noriko-w02-round2-17p")
    parser.add_argument("--base-speaker", default="/content/Seslab/results/noriko_w02_opt.speaker")
    parser.add_argument("--trials-a", type=int, default=200)
    parser.add_argument("--trials-b1", type=int, default=250)
    parser.add_argument("--trials-b2", type=int, default=350)
    parser.add_argument("--trials-c", type=int, default=200)
    parser.add_argument("--fast-clips", type=int, default=8)
    parser.add_argument("--full-clips", type=int, default=16)
    parser.add_argument("--val-clips", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=2.5)
    parser.add_argument("--max-minutes", type=float, default=75.0)
    parser.add_argument("--work-dir", default="/content/work_step1_r2")
    parser.add_argument("--out-dir", default="/content/out_step1_noriko_r2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    import vocaltractlab_cython as vtl
    from gdrive_sync import GDriveClient

    n_cpu = os.cpu_count() or 4
    n_workers = min(8, max(2, n_cpu))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ADIM 1 TUR-2 PARCALI OPTIMIZASYON (A->B1->B2->C + WavLM-SV) | CPU={n_cpu}, workers={n_workers}, dev={device} ===", flush=True)

    if not os.path.isfile(args.base_speaker):
        raise FileNotFoundError(f"Taban speaker dosyasi bulunamadi: {args.base_speaker}")
    with open(args.base_speaker, "r", encoding="utf-8") as f:
        base_spk_xml = f.read()
    base_center_phys = read_base_glottis_center(base_spk_xml)
    print(
        f"Taban: {os.path.basename(args.base_speaker)} | RT={base_center_phys['RT']:.4f}, RL={base_center_phys['RL']:.4f}, "
        f"RF0={base_center_phys['RF0']:.2f}, CL={base_center_phys['CL']:.4f}",
        flush=True,
    )

    gd = GDriveClient()
    train_wavs, val_wavs = download_calibration_clips(gd, args.drive_dataset_folder, args.work_dir, args.full_clips, args.val_clips)

    w3_ckpt_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3_folder, "noriko_tensortract_v2_1_400hz.pt", w3_ckpt_p)
    ck = torch.load(w3_ckpt_p, map_location=device, weights_only=False)
    inv_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device)
    inv_net.load_state_dict(ck["state_dict"])
    inv_net.eval()
    sr_vtl = float(ck["sr_vtl"])

    mot_dir = os.path.join(args.work_dir, "motors_w3")
    os.makedirs(mot_dir, exist_ok=True)
    train_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"trn_{i:02d}.txt"), args.clip_sec) for i, wp in enumerate(train_wavs)]
    val_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"val_{i:02d}.txt"), 6.0 if i == 0 else args.clip_sec) for i, wp in enumerate(val_wavs)]
    del inv_net, ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    v_ratio = float(np.mean([np.mean(c["vowel_mask"]) for c in train_clips])) * 100.0
    print(f"W3 400.909Hz motorlari hazir ({len(train_clips)} trn + {len(val_clips)} val | unlu cekirdek orani: %{v_ratio:.1f})", flush=True)

    # WavLM-SV Konusmaci Kimligi Modeli
    sv_model = WavLMSpeakerVerifier(device)
    ref_trn_embs = sv_model.embed_batch_24k([c["ref_y"] for c in train_clips])
    ref_val_embs = sv_model.embed_batch_24k([c["ref_y"] for c in val_clips])
    for i, c in enumerate(train_clips):
        c["ref_sv_emb"] = ref_trn_embs[i]
    for i, c in enumerate(val_clips):
        c["ref_sv_emb"] = ref_val_embs[i]
    print("WavLM-SV (microsoft/wavlm-base-plus-sv) konusmaci kimligi referanslari hazir.", flush=True)

    # Izole VTL worker paketleri
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_dirs = []
    worker_locks = [threading.Lock() for _ in range(n_workers)]
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        worker_dirs.append((wroot, os.path.join(wdest, "resources", "JD3.speaker")))

    def synth_wavs_parallel(spk_xml_path: str, clips_list: list) -> list:
        indexed = list(enumerate(clips_list))
        chunks = [[] for _ in range(min(n_workers, len(clips_list)))]
        for idx_c, ci in indexed:
            chunks[idx_c % len(chunks)].append((idx_c, ci))

        def _run(tup):
            wid, sub = tup
            with worker_locks[wid]:
                wroot, wspk = worker_dirs[wid]
                shutil.copyfile(spk_xml_path, wspk)
                env = dict(os.environ)
                env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                pairs, tmp_wavs = [], []
                for idx_c, ci in sub:
                    wout = os.path.join(args.work_dir, f"w{wid}_c{idx_c}_{threading.get_ident()}.wav")
                    pairs.append((ci["mot_path"], wout))
                    tmp_wavs.append((idx_c, wout))
                py_code = "import vocaltractlab_cython as vtl\n" + "\n".join(
                    f"vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})" for m, w in pairs
                )
                try:
                    r_sub = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, timeout=240)
                    if r_sub.returncode != 0:
                        raise RuntimeError(f"VTL synth hata ({r_sub.returncode}): {(r_sub.stderr or r_sub.stdout)[-400:]}")
                    return [(idx_c, load_wav_24k(w)) for idx_c, w in tmp_wavs]
                finally:
                    for _, w in tmp_wavs:
                        if os.path.exists(w):
                            os.remove(w)

        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            nested = list(ex.map(_run, [(i, ch) for i, ch in enumerate(chunks)]))
        out = [None] * len(clips_list)
        for grp in nested:
            for idx_c, y24 in grp:
                out[idx_c] = y24
        return out

    def eval_speaker(spk_xml_path: str, clips_list: list, compute_sv: bool = True) -> dict:
        syn_wavs = synth_wavs_parallel(spk_xml_path, clips_list)
        per_clip = [compute_block_losses(ci, sy) for ci, sy in zip(clips_list, syn_wavs)]
        res = {k: float(np.mean([d[k] for d in per_clip])) for k in ("A_glottis", "B1_ltas", "B2_formant", "phys_combined")}
        if compute_sv:
            norm_wavs = []
            for ci, sy in zip(clips_list, syn_wavs):
                L = min(len(ci["ref_y"]), len(sy))
                s_cut = sy[:L] if L >= 2048 else np.zeros_like(ci["ref_y"])
                mx = float(np.max(np.abs(s_cut)) + 1e-6)
                norm_wavs.append((s_cut / mx * 0.92).astype(np.float32))
            syn_embs = sv_model.embed_batch_24k(norm_wavs)
            ref_embs = torch.stack([ci["ref_sv_emb"] for ci in clips_list], dim=0)
            cos_sim = float(F.cosine_similarity(syn_embs, ref_embs, dim=-1).mean().item())
            sv_dist = 1.0 - cos_sim
            res["sv_cos"] = cos_sim
            res["sv_dist"] = sv_dist
            # Blok C toplam hedefi: %70 birlesik fiziksel + %30 konusmaci kimligi (olcegi ~10 ile dengeleyerek)
            res["C_total"] = 0.70 * res["phys_combined"] + 0.30 * (sv_dist * 10.0)
        return res

    def synth_single_wav(spk_xml_path: str, mot_path: str, out_wav24_path: str):
        wroot, wspk = worker_dirs[0]
        with worker_locks[0]:
            shutil.copyfile(spk_xml_path, wspk)
            env = dict(os.environ)
            env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            tmp44 = out_wav24_path.replace(".wav", "_44k.wav")
            py_code = f"import vocaltractlab_cython as vtl\nvtl.motor_file_to_audio_file({json.dumps(mot_path)}, {json.dumps(tmp44)})\n"
            subprocess.run([sys.executable, "-c", py_code], env=env, check=True, timeout=180)
            y24 = load_wav_24k(tmp44)
            y24 = y24 / (np.max(np.abs(y24)) + 1e-6) * 0.92
            sf.write(out_wav24_path, y24, SR, subtype="PCM_16")
            if os.path.exists(tmp44):
                os.remove(tmp44)

    # Baslangic olcumu (noriko_w02_opt.speaker + yeni W3 400.909Hz motorlari)
    cur_phys = dict(base_center_phys)
    base_spk_p = os.path.join(args.work_dir, "base_noriko_w02_opt.speaker")
    build_speaker_xml(base_spk_xml, base_spk_p, cur_phys)
    base_full_m = eval_speaker(base_spk_p, train_clips, compute_sv=True)
    base_val_m = eval_speaker(base_spk_p, val_clips, compute_sv=True)
    print(
        f"[BASLANGIC full16] A={base_full_m['A_glottis']:.4f} | B1={base_full_m['B1_ltas']:.4f} | "
        f"B2={base_full_m['B2_formant']:.4f} | Phys={base_full_m['phys_combined']:.4f} | "
        f"WavLM-SV={base_full_m['sv_cos']:.4f} | C_tot={base_full_m['C_total']:.4f}",
        flush=True,
    )
    print(
        f"[BASLANGIC val4  ] Phys={base_val_m['phys_combined']:.4f} | WavLM-SV={base_val_m['sv_cos']:.4f} | C_tot={base_val_m['C_total']:.4f}",
        flush=True,
    )

    deadline = t0 + args.max_minutes * 60.0
    stage_reports = {}
    all_hist = []

    def run_block(stage_name: str, keys: list, metric_key: str, n_trials: int, sigma0: float, use_sv: bool, seed: int, block_max_min: float = 18.0):
        nonlocal cur_phys
        print(f"\n=== {stage_name} ({len(keys)}p: {', '.join(keys)} | hedef={metric_key} | {n_trials} tur) ===", flush=True)
        spk_init = os.path.join(args.work_dir, f"{stage_name}_init.speaker")
        build_speaker_xml(base_spk_xml, spk_init, cur_phys)
        init_fast = eval_speaker(spk_init, train_clips[:args.fast_clips], compute_sv=use_sv)[metric_key]
        init_full_d = eval_speaker(spk_init, train_clips, compute_sv=True)
        init_full = init_full_d[metric_key]
        os.remove(spk_init)

        best_fast = init_fast
        best_full = init_full
        best_stage_phys = dict(cur_phys)
        x0_u = norm01_keys(cur_phys, keys)
        sampler = optuna.samplers.CmaEsSampler(x0=x0_u, sigma0=sigma0, restart_strategy="ipop", inc_popsize=2, seed=seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.enqueue_trial(x0_u)
        stage_hist = []
        block_deadline = min(deadline, time.perf_counter() + block_max_min * 60.0)

        def objective(trial):
            nonlocal best_fast, best_full, best_stage_phys
            if time.perf_counter() > block_deadline:
                study.stop()
                return best_fast
            u = {k: trial.suggest_float(k, 0.0, 1.0) for k in keys}
            cand = dict(cur_phys)
            cand.update(denorm_keys(u, keys))
            spk_p = os.path.join(args.work_dir, f"{stage_name}_t{trial.number}.speaker")
            try:
                build_speaker_xml(base_spk_xml, spk_p, cand)
                m_fast = eval_speaker(spk_p, train_clips[:args.fast_clips], compute_sv=use_sv)
                lf = m_fast[metric_key]
                if lf < best_fast:
                    best_fast = lf
                    m_full = eval_speaker(spk_p, train_clips, compute_sv=use_sv)
                    lfull = m_full[metric_key]
                    if lfull < best_full:
                        best_full = lfull
                        best_stage_phys = dict(cand)
                        sv_str = f" | SV={m_full['sv_cos']:.4f}" if use_sv else ""
                        print(
                            f"  [{stage_name} EN IYI #{trial.number:3d}] fast8={lf:.4f} | full16={lfull:.4f} "
                            f"(fark={init_full - lfull:+.4f}){sv_str} | {(time.perf_counter()-t0)/60:.1f} dk",
                            flush=True,
                        )
                stage_hist.append((trial.number, lf, best_fast))
                if (trial.number + 1) % 50 == 0:
                    print(f"  {stage_name} {trial.number+1}/{n_trials} | best_fast={best_fast:.4f} | best_full={best_full:.4f} | {(time.perf_counter()-t0)/60:.1f} dk", flush=True)
                return lf
            finally:
                if os.path.exists(spk_p):
                    os.remove(spk_p)

        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        cur_phys = dict(best_stage_phys)

        # Blok sonu tam dogrulama (SV dahil)
        spk_end = os.path.join(args.work_dir, f"{stage_name}_end.speaker")
        build_speaker_xml(base_spk_xml, spk_end, cur_phys)
        end_full_d = eval_speaker(spk_end, train_clips, compute_sv=True)
        end_val_d = eval_speaker(spk_end, val_clips, compute_sv=True)
        os.remove(spk_end)

        stage_reports[stage_name] = {
            "keys": keys,
            "metric": metric_key,
            "trials": len(stage_hist),
            "before_full": round(init_full, 4),
            "after_full": round(end_full_d[metric_key], 4),
            "delta_full": round(init_full - end_full_d[metric_key], 4),
            "full_sv_cos": round(end_full_d["sv_cos"], 4),
            "val_sv_cos": round(end_val_d["sv_cos"], 4),
            "full_phys": round(end_full_d["phys_combined"], 4),
            "val_phys": round(end_val_d["phys_combined"], 4),
            "full_C_total": round(end_full_d["C_total"], 4),
            "val_C_total": round(end_val_d["C_total"], 4),
        }
        all_hist.append((stage_name, stage_hist))
        print(
            f"==> {stage_name} BITTI | {metric_key}: {init_full:.4f} -> {end_full_d[metric_key]:.4f} | "
            f"full_SV={end_full_d['sv_cos']:.4f} | val_SV={end_val_d['sv_cos']:.4f} | val_Phys={end_val_d['phys_combined']:.4f}",
            flush=True,
        )

    # 4-ASAMALI PARCALI OPTIMIZASYON (A -> B1 -> B2 -> C)
    run_block("Blok_A_Glottis", BLOCK_A_KEYS, "A_glottis", min(args.trials_a, 160), sigma0=0.16, use_sv=False, seed=101, block_max_min=15.0)
    run_block("Blok_B1_ArkaBoru_LTAS", BLOCK_B1_KEYS, "B1_ltas", min(args.trials_b1, 180), sigma0=0.15, use_sv=False, seed=202, block_max_min=18.0)
    run_block("Blok_B2_OnAgiz_Formant", BLOCK_B2_KEYS, "B2_formant", min(args.trials_b2, 220), sigma0=0.15, use_sv=False, seed=303, block_max_min=22.0)
    run_block("Blok_C_OrtakCila_WavLM", ALL_17_KEYS, "C_total", min(args.trials_c, 180), sigma0=0.07, use_sv=True, seed=404, block_max_min=20.0)

    final_spk_p = os.path.join(args.out_dir, "noriko_w02_round2_opt.speaker")
    build_speaker_xml(base_spk_xml, final_spk_p, cur_phys)
    final_full_m = eval_speaker(final_spk_p, train_clips, compute_sv=True)
    final_val_m = eval_speaker(final_spk_p, val_clips, compute_sv=True)
    elapsed_min = (time.perf_counter() - t0) / 60.0

    # Parametre degisim yuzdeleri
    param_deltas_pct = {}
    for k in ALL_17_KEYS:
        b, v = base_center_phys[k], cur_phys[k]
        param_deltas_pct[k] = round(((v - b) / (abs(b) + 1e-9)) * 100.0, 2)
    max_abs_delta_pct = max(abs(x) for x in param_deltas_pct.values())
    mean_abs_delta_pct = float(np.mean([abs(x) for x in param_deltas_pct.values()]))

    # Dogrulama sesleri
    val0 = val_clips[0]
    shutil.copyfile(val0["ref_wav"], os.path.join(args.out_dir, "noriko_r2_ref_val.wav"))
    synth_single_wav(base_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2_base_w02opt.wav"))
    synth_single_wav(final_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2_after_opt.wav"))

    # Grafik: Sol = Blok bazli ilerleme (Phys & WavLM-SV), Sag = 17 parametre % degisim
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    labels = ["Baslangic", "Blok A\n(Glottis)", "Blok B1\n(Arka LTAS)", "Blok B2\n(On Formant)", "Blok C\n(Ortak+SV)"]
    sv_vals = [base_val_m["sv_cos"]] + [stage_reports[s]["val_sv_cos"] for s in ("Blok_A_Glottis", "Blok_B1_ArkaBoru_LTAS", "Blok_B2_OnAgiz_Formant", "Blok_C_OrtakCila_WavLM")]
    ph_vals = [base_val_m["phys_combined"]] + [stage_reports[s]["val_phys"] for s in ("Blok_A_Glottis", "Blok_B1_ArkaBoru_LTAS", "Blok_B2_OnAgiz_Formant", "Blok_C_OrtakCila_WavLM")]
    x_pos = np.arange(len(labels))
    ax1 = axes[0]
    l1 = ax1.plot(x_pos, ph_vals, "o-", color="#2563eb", lw=2.3, ms=6, label="Val Fiziksel Kayip (dusuk iyi)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Val Fiziksel Kayip", color="#2563eb")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    l2 = ax2.plot(x_pos, sv_vals, "s--", color="#16a34a", lw=2.3, ms=6, label="Val WavLM-SV Benzerlik (yuksek iyi)")
    ax2.set_ylabel("WavLM-SV Kosinus Benzerligi", color="#16a34a")
    ax1.set_title("Asama Asama (A -> B1 -> B2 -> C) Val Ilerlemesi")
    lns = l1 + l2
    ax1.legend(lns, [l.get_label() for l in lns], loc="best", fontsize=8)

    vals = [param_deltas_pct[k] for k in ALL_17_KEYS]
    colors = ["#16a34a" if abs(v) < 3.0 else "#f59e0b" if abs(v) < 7.0 else "#dc2626" for v in vals]
    axes[1].barh(ALL_17_KEYS[::-1], vals[::-1], color=colors[::-1])
    axes[1].axvline(0, color="#334155", lw=1)
    axes[1].set_title(f"17 Parametre Degisimi (%) | Ort: {mean_abs_delta_pct:.1f}% | Maks: {max_abs_delta_pct:.1f}%")
    axes[1].set_xlabel("Degisim (%)")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    graf_p = os.path.join(args.out_dir, "step1_noriko_w02_round2_grafik.png")
    plt.savefig(graf_p, dpi=140)
    plt.close(fig)

    summary = {
        "base_speaker": os.path.basename(args.base_speaker),
        "motor_model": "noriko_tensortract_v2_1_400hz.pt",
        "sr_vtl": sr_vtl,
        "elapsed_min": round(elapsed_min, 1),
        "base_full16": {k: round(v, 4) for k, v in base_full_m.items()},
        "final_full16": {k: round(v, 4) for k, v in final_full_m.items()},
        "base_val4": {k: round(v, 4) for k, v in base_val_m.items()},
        "final_val4": {k: round(v, 4) for k, v in final_val_m.items()},
        "stage_reports": stage_reports,
        "mean_abs_param_delta_pct": round(mean_abs_delta_pct, 2),
        "max_abs_param_delta_pct": round(max_abs_delta_pct, 2),
        "param_deltas_pct": param_deltas_pct,
        "best_params": {k: round(v, 4) for k, v in cur_phys.items()},
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step1_noriko_w02_round2_anatomy.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    gd.upload_file(final_spk_p, args.drive_dst_folder)
    gd.upload_file(sum_p, args.drive_dst_folder)
    gd.upload_file(graf_p, args.drive_dst_folder)
    print("\n=== ADIM 1 TUR-2 PARCALI OPTIMIZASYON OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
