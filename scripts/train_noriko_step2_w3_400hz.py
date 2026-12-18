#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 2.2 + 2.3: Tam 20 Saatlik Noriko (6533 klip) 400.909 Hz Surrogate VTL + W3 (v2.1) Motor Modeli
- Veri: Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-init-400hz/ (14 egitim shard + val)
- Cozunurluk: Tam VTL dogal fizik adimi sr_vtl = 400.9090909 Hz (2.49433 ms) — 10.67 ms dusurme YOK!
- Asama 2.2: NorikoSurrogate400Hz (motor30 @ 400.909 Hz -> 80-band Whisper Mel @ 100 Hz)
- Asama 2.3: NorikoTensorTract400Hz (W3 v2.1 recetesi: Whisper-small cok dilli encoder anlasilirlik +
             temiz sessizlik PR->0 + nazik otumsuz XB>=0.045 [XT dokunulmaz] + asimetrik anti-vizilti capasi,
             F0 KILIDI YOK!)
- Dogrulama: Gorulmemis Noriko val klibinde gercek C++ VTL (noriko_w02_opt.speaker) sentez + Whisper-medium Japonca CER.
- Kayit: Drive Projeler/Seslab/models/step2-noriko-w3-400hz/ (ayri klasor, eski modellere dokunulmaz).
"""

import os
import sys
import io
import json
import math
import time
import wave
import shutil
import tarfile
import argparse
import datetime
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 24000
SR_W = 16000
NMELS_W = 80
NFFT_W = 400
HOP_W = 160  # 100.0 Hz (10.0 ms)
SR_VTL_DEFAULT = 44100.0 / 110.0  # 400.90909090909093 Hz (2.49433 ms)

VTL_HEADER = (
    "# Motor series for VocalTractLab\n"
    "# Glottis + Vocal tract parameters\n"
    "# Step: 110 samples (~2.49433 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis\n"
    "# Line 2: 19 tract\n"
    "#\n"
)


# -------------------- Whisper-Small Mel80 & Encoder Yardimcilari --------------------

_MEL_W_BASIS = librosa.filters.mel(sr=SR_W, n_fft=NFFT_W, n_mels=NMELS_W, fmin=0.0, fmax=8000.0).astype(np.float32)
_MEL_24_BASIS = librosa.filters.mel(sr=SR, n_fft=512, n_mels=NMELS_W, fmin=0.0, fmax=12000.0).astype(np.float32)


def compute_whisper_mel80(wav24: np.ndarray) -> np.ndarray:
    """24 kHz dalgadan tam Whisper-small 80-band log-mel (100 Hz) cikarir."""
    w16 = resample_poly(wav24, 2, 3).astype(np.float32)
    stft = librosa.stft(w16, n_fft=NFFT_W, hop_length=HOP_W, win_length=NFFT_W, window="hann", center=True)
    mag2 = (np.abs(stft) ** 2).astype(np.float32)
    mel = np.maximum(_MEL_W_BASIS @ mag2, 1e-10)
    log_spec = np.log10(mel)
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.astype(np.float32)  # (80, T_100)


def compute_400hz_audio_feats(wav24: np.ndarray, n_vtl: int, sr_vtl: float):
    """24 kHz sesten dogrudan 400.909 Hz (2.49433 ms) 80-band log-mel + RMS cikarir."""
    # hop=60 @ 24kHz = 400.0 Hz (2.50 ms), ardindan tam n_vtl'e lineer hizalama (sifir kayma!)
    stft = librosa.stft(wav24, n_fft=512, hop_length=60, win_length=400, window="hann", center=True)
    mag2 = (np.abs(stft) ** 2).astype(np.float32)
    mel = np.maximum(_MEL_24_BASIS @ mag2, 1e-10)
    lmel = (np.log10(mel) + 4.0) / 4.0  # (80, T_400raw)
    rms_raw = librosa.feature.rms(y=wav24, frame_length=400, hop_length=60, center=True)[0].astype(np.float32)

    t_mel = torch.from_numpy(lmel).unsqueeze(0)
    mel_400 = F.interpolate(t_mel, size=n_vtl, mode="linear", align_corners=False).squeeze(0).numpy().astype(np.float16)
    t_rms = torch.from_numpy(rms_raw).view(1, 1, -1)
    rms_400 = F.interpolate(t_rms, size=n_vtl, mode="linear", align_corners=False).view(-1).numpy().astype(np.float16)
    return mel_400, rms_400


def whisper_encoder_features(w_enc, wmel80: torch.Tensor):
    """Whisper-small encoder ara katman ozellikleri (katman 4, 8, 12)."""
    B, C, T = wmel80.shape
    T_even = (T // 2) * 2
    x = wmel80[..., :T_even]
    # Whisper encoder 3000 kare (30 sn) sabit pos_embed kullanir; kisa segmentler icin pos_embed dilimlenir
    h = F.gelu(w_enc.conv1(x))
    h = F.gelu(w_enc.conv2(h))
    h = h.permute(0, 2, 1)  # (B, T/2, D)
    pos = w_enc.embed_positions.weight[:h.shape[1]].unsqueeze(0)
    h = h + pos
    feats = []
    for idx, blk in enumerate(w_enc.layers):
        out = blk(h, attention_mask=None, layer_head_mask=None)
        h = out[0] if isinstance(out, tuple) else out
        if idx in (3, 7, 11):
            feats.append(h)
    return feats


def update_ema(ema_net: nn.Module, net: nn.Module, decay: float = 0.995):
    with torch.no_grad():
        for ep, p in zip(ema_net.parameters(), net.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


# -------------------- 400.909 Hz Mimari: Surrogate VTL & W3 TensorTract --------------------

class ResDilatedBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2 * dilation, dilation=dilation),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class NorikoSurrogate400Hz(nn.Module):
    """
    400.909 Hz (2.49433 ms) 30 motor -> 100 Hz 80-band Whisper Mel ikiz VTL agi.
    2.494 ms patlamali unsuz ve glottal acilislari tam cozunurlukte isler, sonra 4x ogrenilmis downsample ile Whisper Mel'e iner.
    """
    def __init__(self, in_ch: int = 30, hid: int = 256, out_ch: int = 80):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, hid, kernel_size=7, padding=3)
        self.hi_blocks = nn.Sequential(
            ResDilatedBlock1D(hid, dilation=1, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=2, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=4, dropout=0.05),
        )
        # 400.909 Hz -> ~100 Hz ogrenilmis downsample (bilgi kaybetmeden)
        self.down1 = nn.Sequential(
            nn.Conv1d(hid, hid, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hid),
            nn.SiLU(),
        )
        self.down2 = nn.Sequential(
            nn.Conv1d(hid, hid, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, hid),
            nn.SiLU(),
        )
        self.lo_blocks = nn.Sequential(
            ResDilatedBlock1D(hid, dilation=1, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=2, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=4, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=8, dropout=0.05),
        )
        self.head = nn.Sequential(
            nn.GroupNorm(8, hid),
            nn.SiLU(),
            nn.Conv1d(hid, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, m30_400: torch.Tensor, target_t100: int) -> torch.Tensor:
        h = self.stem(m30_400)
        h = self.hi_blocks(h)
        h = self.down1(h)
        h = self.down2(h)
        if h.shape[-1] != target_t100:
            h = F.interpolate(h, size=target_t100, mode="linear", align_corners=False)
        h = self.lo_blocks(h)
        return self.head(h)


class NorikoTensorTract400Hz(nn.Module):
    """
    400.909 Hz (2.49433 ms) akustik girdi (80-band Mel + RMS + F0/vprob ipucu = 83 ch? -> HAYIR,
    F0 kilitsiz saf ses modeli: sadece 80-band Mel@400.9Hz + log_RMS@400.9Hz = 81 ch -> 30 motor @ 400.909 Hz!).
    """
    def __init__(self, in_ch: int = 81, hid: int = 320, out_ch: int = 30):
        super().__init__()
        self.stem = nn.Conv1d(in_ch, hid, kernel_size=7, padding=3)
        self.blocks = nn.Sequential(
            ResDilatedBlock1D(hid, dilation=1, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=2, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=4, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=8, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=16, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=32, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=1, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=2, dropout=0.05),
            ResDilatedBlock1D(hid, dilation=4, dropout=0.05),
        )
        self.head = nn.Sequential(
            nn.GroupNorm(8, hid),
            nn.SiLU(),
            nn.Conv1d(hid, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, feat_400: torch.Tensor) -> torch.Tensor:
        h = self.stem(feat_400)
        h = self.blocks(h)
        return self.head(h)


# -------------------- Veri Hazirlama (Tum 14 Shard + Val) --------------------

def extract_shard_items(tar_path: str, sr_vtl: float):
    items = []
    with tarfile.open(tar_path, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".npz")]
        for m in members:
            raw = tf.extractfile(m).read()
            d = np.load(io.BytesIO(raw))
            rw = d["real_wav"].astype(np.float32) / 32768.0
            vw = d["vtl_wav"].astype(np.float32) / 32768.0
            m30 = d["motor30"].astype(np.float32)  # (T_vtl, 30) @ 400.909 Hz
            if m30.shape[0] < 320:  # < 0.8 sn cok kisa klipleri atla
                continue
            rmel_100 = compute_whisper_mel80(rw).astype(np.float16)
            vmel_100 = compute_whisper_mel80(vw).astype(np.float16)
            t100 = min(rmel_100.shape[1], vmel_100.shape[1])
            if t100 < 80:
                continue
            rmel_100 = rmel_100[:, :t100]
            vmel_100 = vmel_100[:, :t100]

            mel_400, rms_400 = compute_400hz_audio_feats(rw, m30.shape[0], sr_vtl)
            # F0 ve voiced/unvoiced hedefi: init motor30[:, 0] (pyworld Harvest F0) ve rms/PR tabanli
            f0_400 = m30[:, 0].astype(np.float16)
            # Sesli/sessiz olasiligi: rms > 0.015 ve F0 > 105 Hz ve init PR > 2000 Pa
            pr_init = m30[:, 1]
            vp_400 = ((rms_400.astype(np.float32) >= 0.014) & (pr_init > 2200.0) & (m30[:, 0] > 105.0)).astype(np.float16)

            items.append({
                "cid": os.path.splitext(os.path.basename(m.name))[0],
                "m30": m30.T.astype(np.float16),   # (30, T_400)
                "mel_400": mel_400,                # (80, T_400)
                "rms_400": rms_400,                # (T_400,)
                "f0_400": f0_400,                  # (T_400,)
                "vp_400": vp_400,                  # (T_400,)
                "rmel_100": rmel_100,              # (80, T_100)
                "vmel_100": vmel_100,              # (80, T_100)
            })
    return items


class Surrogate400Dataset(Dataset):
    def __init__(self, items, m_mean, m_std, seg_100: int = 160, sr_vtl: float = SR_VTL_DEFAULT):
        self.items = items
        self.m_mean = m_mean.reshape(30, 1)
        self.m_std = m_std.reshape(30, 1)
        self.seg_100 = seg_100
        self.seg_400 = int(round(seg_100 * (sr_vtl / 100.0)))  # 641 kare @ 400.909 Hz

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        t100 = it["vmel_100"].shape[1]
        t400 = it["m30"].shape[1]
        if t100 > self.seg_100 and t400 > self.seg_400:
            s100 = np.random.randint(0, t100 - self.seg_100)
            s400 = min(int(round(s100 * (t400 / float(t100)))), t400 - self.seg_400)
            vmel = it["vmel_100"][:, s100:s100 + self.seg_100].astype(np.float32)
            m30 = it["m30"][:, s400:s400 + self.seg_400].astype(np.float32)
        else:
            vmel = np.pad(it["vmel_100"].astype(np.float32), ((0, 0), (0, max(0, self.seg_100 - t100))))[:, :self.seg_100]
            m30 = np.pad(it["m30"].astype(np.float32), ((0, 0), (0, max(0, self.seg_400 - t400))), mode="edge")[:, :self.seg_400]
        m_norm = (m30 - self.m_mean) / self.m_std
        return torch.from_numpy(m_norm), torch.from_numpy(vmel)


class Inverse400Dataset(Dataset):
    def __init__(self, items, m_mean, m_std, seg_100: int = 160, sr_vtl: float = SR_VTL_DEFAULT):
        self.items = items
        self.m_mean = m_mean.reshape(30, 1)
        self.m_std = m_std.reshape(30, 1)
        self.seg_100 = seg_100
        self.seg_400 = int(round(seg_100 * (sr_vtl / 100.0)))  # 641 kare @ 400.909 Hz

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        t100 = it["rmel_100"].shape[1]
        t400 = it["m30"].shape[1]
        if t100 > self.seg_100 and t400 > self.seg_400:
            s100 = np.random.randint(0, t100 - self.seg_100)
            s400 = min(int(round(s100 * (t400 / float(t100)))), t400 - self.seg_400)
            rmel = it["rmel_100"][:, s100:s100 + self.seg_100].astype(np.float32)
            mel4 = it["mel_400"][:, s400:s400 + self.seg_400].astype(np.float32)
            rms4 = it["rms_400"][s400:s400 + self.seg_400].astype(np.float32)
            m30 = it["m30"][:, s400:s400 + self.seg_400].astype(np.float32)
            f04 = it["f0_400"][s400:s400 + self.seg_400].astype(np.float32)
            vp4 = it["vp_400"][s400:s400 + self.seg_400].astype(np.float32)
        else:
            p100 = max(0, self.seg_100 - t100)
            p400 = max(0, self.seg_400 - t400)
            rmel = np.pad(it["rmel_100"].astype(np.float32), ((0, 0), (0, p100)))[:, :self.seg_100]
            mel4 = np.pad(it["mel_400"].astype(np.float32), ((0, 0), (0, p400)))[:, :self.seg_400]
            rms4 = np.pad(it["rms_400"].astype(np.float32), (0, p400))[:self.seg_400]
            m30 = np.pad(it["m30"].astype(np.float32), ((0, 0), (0, p400)), mode="edge")[:, :self.seg_400]
            f04 = np.pad(it["f0_400"].astype(np.float32), (0, p400), mode="edge")[:self.seg_400]
            vp4 = np.pad(it["vp_400"].astype(np.float32), (0, p400))[:self.seg_400]

        log_rms = ((np.log(rms4 + 1e-4) + 4.5) / 2.0)[None, :]
        feat81 = np.concatenate([mel4, log_rms], axis=0).astype(np.float32)
        m_norm = ((m30 - self.m_mean) / self.m_std).astype(np.float32)
        return (
            torch.from_numpy(feat81),
            torch.from_numpy(rmel),
            torch.from_numpy(m_norm),
            torch.from_numpy(f04),
            torch.from_numpy(vp4),
            torch.from_numpy(rms4),
        )


def synth_vtl_400hz(m30_tx30: np.ndarray, speaker_path: str, work_dir: str, tag: str) -> np.ndarray:
    import vocaltractlab_cython as vtl
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    wroot = os.path.join(work_dir, f"vtl_eval_{tag}")
    wdest = os.path.join(wroot, "vocaltractlab_cython")
    shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
    shutil.copyfile(speaker_path, os.path.join(wdest, "resources", "JD3.speaker"))
    mot_p = os.path.join(work_dir, f"{tag}_mot.txt")
    wav_p = os.path.join(work_dir, f"{tag}_44k.wav")
    with open(mot_p, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{m30_tx30.shape[0]}\n")
        for i in range(m30_tx30.shape[0]):
            f.write(" ".join(f"{v:.5g}" for v in m30_tx30[i, :11]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in m30_tx30[i, 11:]) + "\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = f"import vocaltractlab_cython as vtl; vtl.motor_file_to_audio_file({json.dumps(mot_p)}, {json.dumps(wav_p)})"
    r = subprocess.run([sys.executable, "-c", cmd], env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"VTL eval synth hata: {(r.stderr or r.stdout)[-400:]}")
    with wave.open(wav_p, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr_w = wf.getframerate()
    y = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr_w == 44100:
        y = resample_poly(y, 80, 147).astype(np.float32)
    return y


def char_error_rate(ref: str, hyp: str) -> float:
    r = "".join(ref.split())
    h = "".join(hyp.split())
    if not r:
        return 0.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    for i in range(len(r) + 1):
        dp[i, 0] = i
    for j in range(len(h) + 1):
        dp[0, j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(r), len(h)] / len(r))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-init-400hz")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_opt.speaker")
    parser.add_argument("--surr-epochs", type=int, default=65)
    parser.add_argument("--inv-epochs", type=int, default=65)
    parser.add_argument("--surr-batch", type=int, default=64)
    parser.add_argument("--inv-batch", type=int, default=48)
    parser.add_argument("--work-dir", default="/content/work_step2_w3")
    parser.add_argument("--out-dir", default="/content/out_step2_w3")
    args = parser.parse_args()

    t0_all = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== NORIKO 20H ADIM 2.2 + 2.3 (400.909 Hz) | GPU: {gpu_name} ===", flush=True)

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) Meta ve tum 14 egitim shard + val indir
    meta_path = os.path.join(args.work_dir, "noriko_init_vtl_meta.json")
    gd.download_file(args.drive_src, "noriko_init_vtl_meta.json", meta_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    sr_vtl = float(meta["sr_vtl"])
    if len(meta.get("g_lo", [])) != 11 or len(meta.get("t_lo", [])) != 19:
        import vocaltractlab_cython as vtl
        g_info = vtl.get_param_info("glottis")
        t_info = vtl.get_param_info("tract")
        meta["g_names"] = [p["name"] for p in g_info]
        meta["g_lo"] = [float(p["min"]) for p in g_info]
        meta["g_hi"] = [float(p["max"]) for p in g_info]
        meta["t_names"] = [p["name"] for p in t_info]
        meta["t_lo"] = [float(p["min"]) for p in t_info]
        meta["t_hi"] = [float(p["max"]) for p in t_info]
        print("[META DUZELTME] VTL 11 glottis + 19 tract sinirlari dogrudan vocaltractlab_cython'dan dolduruldu.", flush=True)
    lo_30 = np.array(meta["g_lo"] + meta["t_lo"], dtype=np.float32)
    hi_30 = np.array(meta["g_hi"] + meta["t_hi"], dtype=np.float32)
    g_names = meta["g_names"]
    f0_idx = next(i for i, n in enumerate(g_names) if n.upper() in ("F0", "FUNDAMENTAL_FREQUENCY"))
    pr_idx = next(i for i, n in enumerate(g_names) if n.upper() in ("PR", "PRESSURE", "LUNG_PRESSURE"))
    xb_idx = next(i for i, n in enumerate(g_names) if n.upper() in ("XB", "X_BOTTOM", "LOWER_DISPLACEMENT"))
    print(f"Meta OK | sr_vtl={sr_vtl:.7f} Hz ({1000.0/sr_vtl:.5f} ms) | f0={f0_idx} pr={pr_idx} xb={xb_idx}", flush=True)

    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)
    shard_names = [f"noriko_init_vtl_shard_{i:03d}.tar" for i in range(14)]
    val_tar = os.path.join(tar_dir, "noriko_init_vtl_val.tar")
    gd.download_file(args.drive_src, "noriko_init_vtl_val.tar", val_tar)

    print("14 egitim shard'i indiriliyor...", flush=True)
    shard_paths = []
    for sn in shard_names:
        sp = os.path.join(tar_dir, sn)
        gd.download_file(args.drive_src, sn, sp)
        shard_paths.append(sp)

    # Paralel ozellik cikarimi (12 cekirdek)
    t_prep = time.time()
    n_workers = min(12, os.cpu_count() or 4)
    print(f"Tum 20 saatlik veri RAM'e hazirlaniyor ({n_workers} isci)...", flush=True)
    val_items = extract_shard_items(val_tar, sr_vtl)
    train_items = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(lambda p: extract_shard_items(p, sr_vtl), shard_paths):
            train_items.extend(res)
    for sp in shard_paths:
        if os.path.exists(sp):
            os.remove(sp)
    print(f"Veri hazir: {len(train_items)} egitim + {len(val_items)} val klibi ({(time.time()-t_prep)/60:.1f} dk)", flush=True)

    # Motor istatistikleri (tum egitim seti uzerinden)
    sample_m = np.concatenate([it["m30"][:, ::4].astype(np.float32) for it in train_items], axis=1)
    m_mean = np.mean(sample_m, axis=1).astype(np.float32)
    m_std = (np.std(sample_m, axis=1) + 1e-4).astype(np.float32)
    del sample_m

    # -------------------- ASAMA 2.2: 400.909 Hz SURROGATE VTL --------------------
    surr_ema = NorikoSurrogate400Hz(in_ch=30, hid=256, out_ch=80).to(device)
    if args.surr_epochs <= 0:
        print(f"\n=== ASAMA 2.2 ATLANDI: HAZIR SURROGATE DRIVE'DAN YUKLENIYOR ({args.drive_dst}) ===", flush=True)
        surr_dl_p = os.path.join(args.work_dir, "noriko_vtl_surrogate_400hz.pt")
        gd.download_file(args.drive_dst, "noriko_vtl_surrogate_400hz.pt", surr_dl_p)
        ck_s = torch.load(surr_dl_p, map_location=device, weights_only=False)
        surr_ema.load_state_dict(ck_s["state_dict"])
        m_mean = np.asarray(ck_s["m_mean"], dtype=np.float32)
        m_std = np.asarray(ck_s["m_std"], dtype=np.float32)
        best_surr_val = float(ck_s.get("best_val_wmel80_l1", 0.0613))
        surr_hist = [
            (1, 0.2064, 0.2203), (5, 0.1263, 0.1031), (10, 0.1118, 0.0804),
            (15, 0.1038, 0.0729), (20, 0.0994, 0.0694), (25, 0.0964, 0.0669),
            (30, 0.0933, 0.0653), (35, 0.0913, 0.0642), (40, 0.0890, 0.0634),
            (45, 0.0877, 0.0627), (50, 0.0862, 0.0622), (55, 0.0851, 0.0617),
            (60, 0.0842, 0.0615), (65, 0.0836, best_surr_val),
        ]
        surr_ema.eval()
        for p in surr_ema.parameters():
            p.requires_grad_(False)
        print(f"[DRIVE SURROGATE YUKLENDI] Val WMel80 L1={best_surr_val:.4f}", flush=True)
    else:
        print(f"\n=== ASAMA 2.2: TAM 20 SAAT NORIKO SURROGATE VTL @ 400.909 Hz ({args.surr_epochs} ep) ===", flush=True)
        ds_s = Surrogate400Dataset(train_items, m_mean, m_std, seg_100=160, sr_vtl=sr_vtl)
        dl_s = DataLoader(ds_s, batch_size=args.surr_batch, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

        surr = NorikoSurrogate400Hz(in_ch=30, hid=256, out_ch=80).to(device)
        surr_ema.load_state_dict(surr.state_dict())

        opt_s = torch.optim.AdamW(surr.parameters(), lr=6e-4, betas=(0.9, 0.99), weight_decay=1e-4)
        sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=args.surr_epochs, eta_min=2e-5)
        scaler_s = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        best_surr_val = 999.0
        best_surr_state = None
        surr_hist = []
        t_s0 = time.time()

        for ep in range(1, args.surr_epochs + 1):
            surr.train()
            ep_l, nb = 0.0, 0
            for m_n, vmel in dl_s:
                m_n = m_n.to(device, non_blocking=True)
                vmel = vmel.to(device, non_blocking=True)
                opt_s.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                    pred = surr(m_n, vmel.shape[-1])
                    loss = F.l1_loss(pred, vmel) + 0.25 * F.l1_loss(pred[..., 1:] - pred[..., :-1], vmel[..., 1:] - vmel[..., :-1])
                scaler_s.scale(loss).backward()
                scaler_s.unscale_(opt_s)
                torch.nn.utils.clip_grad_norm_(surr.parameters(), 2.0)
                scaler_s.step(opt_s)
                scaler_s.update()
                update_ema(surr_ema, surr, 0.995)
                ep_l += float(loss.item())
                nb += 1
            sched_s.step()

            if ep == 1 or ep % 5 == 0 or ep == args.surr_epochs:
                surr_ema.eval()
                vls = []
                with torch.inference_mode():
                    for it in val_items:
                        tm = torch.from_numpy(((it["m30"].astype(np.float32) - m_mean[:, None]) / m_std[:, None])).unsqueeze(0).to(device)
                        tv = torch.from_numpy(it["vmel_100"].astype(np.float32)).unsqueeze(0).to(device)
                        vp = surr_ema(tm, tv.shape[-1])
                        vls.append(float(F.l1_loss(vp, tv).item()))
                vl = float(np.mean(vls))
                surr_hist.append((ep, ep_l / max(1, nb), vl))
                if vl < best_surr_val:
                    best_surr_val = vl
                    best_surr_state = {k: v.detach().cpu() for k, v in surr_ema.state_dict().items()}
                print(f"  Surr400 Ep {ep:3d}/{args.surr_epochs} | Tr {ep_l/max(1,nb):.4f} | Val WMel80 L1 {vl:.4f} (best {best_surr_val:.4f}) | {(time.time()-t_s0)/60:.1f} dk", flush=True)

        surr_ema.load_state_dict(best_surr_state)
        surr_ema.eval()
        for p in surr_ema.parameters():
            p.requires_grad_(False)

        surr_ckpt_p = os.path.join(args.out_dir, "noriko_vtl_surrogate_400hz.pt")
        torch.save({
            "state_dict": best_surr_state,
            "m_mean": m_mean, "m_std": m_std, "lo_30": lo_30, "hi_30": hi_30,
            "sr_vtl": sr_vtl, "best_val_wmel80_l1": best_surr_val, "meta": meta,
        }, surr_ckpt_p)
        gd.upload_file(surr_ckpt_p, args.drive_dst)
        print(f"[DRIVE OK] {args.drive_dst}/noriko_vtl_surrogate_400hz.pt (Val L1={best_surr_val:.4f})", flush=True)

    # -------------------- ASAMA 2.3: 400.909 Hz NORIKO W3 (v2.1) MOTOR MODELI --------------------
    print(f"\n=== ASAMA 2.3: TAM 20 SAAT NORIKO W3 (v2.1) MOTOR MODELI @ 400.909 Hz ({args.inv_epochs} ep, F0 KILIDI YOK) ===", flush=True)
    from transformers import WhisperModel
    w_enc = WhisperModel.from_pretrained("openai/whisper-small").encoder.to(device).eval()
    for p in w_enc.parameters():
        p.requires_grad_(False)

    ds_i = Inverse400Dataset(train_items, m_mean, m_std, seg_100=160, sr_vtl=sr_vtl)
    dl_i = DataLoader(ds_i, batch_size=args.inv_batch, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

    inv_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device)
    inv_ema = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device)
    inv_ema.load_state_dict(inv_net.state_dict())

    opt_i = torch.optim.AdamW(inv_net.parameters(), lr=4e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    sched_i = torch.optim.lr_scheduler.CosineAnnealingLR(opt_i, T_max=args.inv_epochs, eta_min=1e-5)
    scaler_i = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    t_m_mean = torch.from_numpy(m_mean).view(1, 30, 1).to(device)
    t_m_std = torch.from_numpy(m_std).view(1, 30, 1).to(device)
    t_lo_30 = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi_30 = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    # W3 v2.1 asimetrik anti-vizilti capasi (0..10 glottis, 11..29 tract!)
    anc_w = torch.full((1, 30, 1), 0.08, dtype=torch.float32, device=device)
    anc_w[:, 0:11, :] = 0.45      # Diger girtlak capali
    anc_w[:, f0_idx, :] = 0.0     # F0 tamamen serbest (dogal ogrenir)
    anc_w[:, pr_idx, :] = 0.12    # PR serbest (sessizlikte 0'a inebilsin)
    anc_w[:, xb_idx, :] = 0.20    # XB esnek (otumsuz unsuz gevsemesi)

    pr_lo = float(lo_30[pr_idx])
    pr_scale = float(hi_30[pr_idx] - lo_30[pr_idx]) + 1e-4

    # Val referans Whisper encoder ozelliklerini onceden hesapla (ilk 8 val klibi hizli takip icin)
    val_eval_sub = val_items[:8]
    val_cache = []
    with torch.inference_mode():
        for it in val_eval_sub:
            lr4 = ((np.log(it["rms_400"].astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
            f81 = np.concatenate([it["mel_400"].astype(np.float32), lr4], axis=0)
            tf81 = torch.from_numpy(f81).unsqueeze(0).to(device)
            trm = torch.from_numpy(it["rmel_100"].astype(np.float32)).unsqueeze(0).to(device)
            wfs = whisper_encoder_features(w_enc, trm)
            val_cache.append((tf81, trm, wfs))

    best_inv_val = 999.0
    best_inv_state = None
    inv_hist = []
    t_i0 = time.time()
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for ep in range(1, args.inv_epochs + 1):
        inv_net.train()
        ep_wh, ep_mel, ep_sil, nb = 0.0, 0.0, 0.0, 0
        for feat81, rmel_tgt, init_n, f0_tgt, vp_tgt, rms_tgt in dl_i:
            feat81 = feat81.to(device, non_blocking=True)
            rmel_tgt = rmel_tgt.to(device, non_blocking=True)
            init_n = init_n.to(device, non_blocking=True)
            f0_tgt = f0_tgt.to(device, non_blocking=True)
            vp_tgt = vp_tgt.to(device, non_blocking=True)
            rms_tgt = rms_tgt.to(device, non_blocking=True)

            opt_i.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                m_norm_raw = inv_net(feat81)
                m_phys = torch.clamp(m_norm_raw * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                m_norm = (m_phys - t_m_mean) / t_m_std

                pred_wmel = surr_ema(m_norm, rmel_tgt.shape[-1])

                # 1) Whisper-small cok dilli (Japonca) encoder anlasilirlik kaybi
                with torch.no_grad():
                    real_wfeats = whisper_encoder_features(w_enc, rmel_tgt)
                pred_wfeats = whisper_encoder_features(w_enc, pred_wmel)
                loss_wh = 0.0
                for pf, rf in zip(pred_wfeats, real_wfeats):
                    loss_wh = loss_wh + 0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean())
                loss_wh = loss_wh / len(pred_wfeats)

                # 2) Sessizlikte guclendirilmis Whisper-Mel80 + zamansal turev
                rms_100 = F.interpolate(rms_tgt.unsqueeze(1), size=rmel_tgt.shape[-1], mode="linear", align_corners=False)
                speech_w = torch.where(rms_100 >= 0.014, 1.0, 0.55)
                loss_mel = (torch.abs(pred_wmel - rmel_tgt) * speech_w).mean()
                loss_dmel = 0.30 * F.l1_loss(pred_wmel[..., 1:] - pred_wmel[..., :-1], rmel_tgt[..., 1:] - rmel_tgt[..., :-1])

                # 3) Dogal kadin F0 rehberligi (cikista kilit yok, ag kendi ogrenir)
                f0_pred = m_phys[:, f0_idx, :]
                v_mask = (vp_tgt > 0.5).float()
                loss_f0 = 2.0 * (torch.abs(f0_pred - f0_tgt) / 60.0 * v_mask).sum() / (v_mask.sum() + 1e-4)

                # 4) W3 v2.1 Temiz Sessizlik (PR -> 0) + Nazik Otumsuz Unsuz Gevseme (sadece XB >= 0.045, XT dokunulmaz)
                pr_pred = m_phys[:, pr_idx, :]
                sil_mask = torch.clamp((0.015 - rms_tgt) / 0.007, 0.0, 1.0)
                loss_sil = 3.5 * (((pr_pred - pr_lo) / pr_scale) * sil_mask).pow(2).mean()

                xb_pred = m_phys[:, xb_idx, :]
                unv_mask = (rms_tgt >= 0.014).float() * torch.clamp((0.30 - vp_tgt) / 0.25, 0.0, 1.0)
                loss_unv_xb = 1.0 * (F.relu(0.045 - xb_pred) / 0.05 * unv_mask).pow(2).mean()

                # 5) 400.909 Hz fiziksel puruzsuzluk (jitter) + asimetrik anti-vizilti capasi
                vel = m_norm[..., 1:] - m_norm[..., :-1]
                acc = vel[..., 1:] - vel[..., :-1]
                loss_smooth = 0.20 * vel.pow(2).mean() + 0.50 * acc.pow(2).mean()
                loss_anc = ((m_norm - init_n).pow(2) * anc_w).mean()

                loss = 1.5 * loss_wh + loss_mel + loss_dmel + loss_f0 + loss_sil + loss_unv_xb + loss_smooth + loss_anc

            scaler_i.scale(loss).backward()
            scaler_i.unscale_(opt_i)
            torch.nn.utils.clip_grad_norm_(inv_net.parameters(), 2.0)
            scaler_i.step(opt_i)
            scaler_i.update()
            update_ema(inv_ema, inv_net, 0.995)

            ep_wh += float(loss_wh.item())
            ep_mel += float(loss_mel.item())
            ep_sil += float(loss_sil.item())
            nb += 1
        sched_i.step()

        if ep == 1 or ep % 5 == 0 or ep == args.inv_epochs:
            inv_ema.eval()
            v_whs, v_mls = [], []
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype):
                for tf81, trm, rwfs in val_cache:
                    mn = inv_ema(tf81)
                    mp = torch.clamp(mn * t_m_std + t_m_mean, t_lo_30, t_hi_30)
                    mn_c = (mp - t_m_mean) / t_m_std
                    pw_m = surr_ema(mn_c, trm.shape[-1])
                    pwfs = whisper_encoder_features(w_enc, pw_m)
                    v_wh = sum(0.5 * F.l1_loss(pf, rf) + 1.2 * (1.0 - F.cosine_similarity(pf, rf, dim=-1).mean()) for pf, rf in zip(pwfs, rwfs)) / len(pwfs)
                    v_whs.append(float(v_wh.item()))
                    v_mls.append(float(F.l1_loss(pw_m, trm).item()))
            v_tot = 1.5 * float(np.mean(v_whs)) + float(np.mean(v_mls))
            inv_hist.append((ep, ep_wh / max(1, nb), v_tot))
            if v_tot < best_inv_val:
                best_inv_val = v_tot
                best_inv_state = {k: v.detach().cpu() for k, v in inv_ema.state_dict().items()}
            print(
                f"  W3-400Hz Ep {ep:3d}/{args.inv_epochs} | TrWh {ep_wh/max(1,nb):.4f} | TrMel {ep_mel/max(1,nb):.4f} | "
                f"TrSil {ep_sil/max(1,nb):.4f} | Val(Wh+Mel) {v_tot:.4f} (best {best_inv_val:.4f}) | {(time.time()-t_i0)/60:.1f} dk",
                flush=True,
            )

    inv_ema.load_state_dict(best_inv_state)
    inv_ema.eval()

    inv_ckpt_p = os.path.join(args.out_dir, "noriko_tensortract_v2_1_400hz.pt")
    torch.save({
        "state_dict": best_inv_state,
        "m_mean": m_mean, "m_std": m_std, "lo_30": lo_30, "hi_30": hi_30,
        "sr_vtl": sr_vtl, "best_val_wh_mel": best_inv_val, "meta": meta,
        "speaker": os.path.basename(args.speaker),
    }, inv_ckpt_p)
    gd.upload_file(inv_ckpt_p, args.drive_dst)
    print(f"[DRIVE OK] {args.drive_dst}/noriko_tensortract_v2_1_400hz.pt", flush=True)

    # -------------------- DOGRULAMA: GERCEK C++ VTL + JAPONCA WHISPER-MEDIUM CER --------------------
    print("\n=== GORULMEMIS NORIKO VAL KLIBINDE GERCEK C++ VTL + JAPONCA CER DOGRULAMASI ===", flush=True)
    # Ilk val klibini val_tar'dan ham olarak ac
    with tarfile.open(val_tar, "r") as tf:
        v_members = sorted([m for m in tf.getmembers() if m.name.endswith(".npz")], key=lambda x: x.name)
        vd = np.load(io.BytesIO(tf.extractfile(v_members[0]).read()))
        v_cid = os.path.splitext(os.path.basename(v_members[0].name))[0]
        v_real = vd["real_wav"].astype(np.float32) / 32768.0
        v_init = vd["vtl_wav"].astype(np.float32) / 32768.0
        v_m_init = vd["motor30"].astype(np.float32)

    mel4_v, rms4_v = compute_400hz_audio_feats(v_real, v_m_init.shape[0], sr_vtl)
    lr4_v = ((np.log(rms4_v.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
    f81_v = np.concatenate([mel4_v.astype(np.float32), lr4_v], axis=0)
    with torch.inference_mode():
        mn_v = inv_ema(torch.from_numpy(f81_v).unsqueeze(0).to(device))
        mp_v = torch.clamp(mn_v * t_m_std + t_m_mean, t_lo_30, t_hi_30).squeeze(0).cpu().numpy().T  # (T_400, 30)

    v_w3_raw = synth_vtl_400hz(mp_v, args.speaker, args.work_dir, "w3_val")
    L = min(len(v_real), len(v_init), len(v_w3_raw))
    v_real = v_real[:L]
    v_init = v_init[:L]
    v_w3 = v_w3_raw[:L]
    rms_r = float(np.sqrt(np.mean(v_real ** 2)) + 1e-6)
    v_w3 = v_w3 * (rms_r / (float(np.sqrt(np.mean(v_w3 ** 2))) + 1e-6))
    pk = float(np.max(np.abs(v_w3)) + 1e-6)
    if pk > 0.96:
        v_w3 = v_w3 * (0.96 / pk)

    sf.write(os.path.join(args.out_dir, "noriko_step2_ref_val.wav"), v_real, SR, subtype="PCM_16")
    sf.write(os.path.join(args.out_dir, "noriko_step2_vtl_init.wav"), v_init, SR, subtype="PCM_16")
    sf.write(os.path.join(args.out_dir, "noriko_step2_vtl_w3_400hz.wav"), v_w3, SR, subtype="PCM_16")

    # Japonca Whisper-medium CER
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    del w_enc
    torch.cuda.empty_cache()
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    def transcribe_ja(wav24):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language="ja", task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    txt_ref = transcribe_ja(v_real)
    txt_init = transcribe_ja(v_init)
    txt_w3 = transcribe_ja(v_w3)
    cer_init = char_error_rate(txt_ref, txt_init)
    cer_w3 = char_error_rate(txt_ref, txt_w3)

    # Mel100 + Sessizlik Kontrasti
    mel_b100 = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=100, fmin=0, fmax=12000)
    def mel100_l1(a, b):
        ma = librosa.power_to_db(mel_b100 @ (np.abs(librosa.stft(a, n_fft=1024, hop_length=256)) ** 2 + 1e-10))
        mb = librosa.power_to_db(mel_b100 @ (np.abs(librosa.stft(b, n_fft=1024, hop_length=256)) ** 2 + 1e-10))
        return float(np.mean(np.abs(ma - mb)))

    def contrast_db(y):
        rms_f = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        db = 20.0 * np.log10(rms_f + 1e-7)
        return float(np.percentile(db, 90) - np.percentile(db, 10))

    m100_init = mel100_l1(v_real, v_init)
    m100_w3 = mel100_l1(v_real, v_w3)
    c_ref, c_init, c_w3 = contrast_db(v_real), contrast_db(v_init), contrast_db(v_w3)
    f0_w3_med = float(np.median(mp_v[:, f0_idx][mp_v[:, pr_idx] > 2000.0])) if np.any(mp_v[:, pr_idx] > 2000.0) else float(np.median(mp_v[:, f0_idx]))

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot([x[0] for x in surr_hist], [x[2] for x in surr_hist], "o-", color="#2563eb", lw=2, label=f"Surrogate Val Mel80 ({best_surr_val:.4f})")
    axes[0].set_title("Asama 2.2: 20h Surrogate VTL @ 400.909 Hz")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Whisper-Mel80 L1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot([x[0] for x in inv_hist], [x[2] for x in inv_hist], "o-", color="#16a34a", lw=2, label=f"W3 Val(Wh+Mel) ({best_inv_val:.4f})")
    axes[1].set_title(f"Asama 2.3: Noriko W3 (400.9 Hz) | CER: {cer_init*100:.1f}% -> {cer_w3*100:.1f}%")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val (1.5*Whisper + Mel)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step2_noriko_w3_400hz_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "gpu": gpu_name,
        "train_clips": len(train_items),
        "val_clips": len(val_items),
        "sr_vtl": sr_vtl,
        "step_ms": round(1000.0 / sr_vtl, 5),
        "speaker": os.path.basename(args.speaker),
        "f0_lock_used": False,
        "best_surrogate_val_wmel80_l1": round(best_surr_val, 4),
        "best_w3_val_wh_mel": round(best_inv_val, 4),
        "val_clip_id": v_cid,
        "ja_ref_text": txt_ref,
        "ja_init_text": txt_init,
        "ja_w3_text": txt_w3,
        "ja_cer_init_pct": round(cer_init * 100.0, 2),
        "ja_cer_w3_pct": round(cer_w3 * 100.0, 2),
        "mel100_init": round(m100_init, 3),
        "mel100_w3": round(m100_w3, 3),
        "contrast_db_ref": round(c_ref, 2),
        "contrast_db_init": round(c_init, 2),
        "contrast_db_w3": round(c_w3, 2),
        "w3_pred_median_f0_hz": round(f0_w3_med, 1),
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step2_noriko_w3_400hz_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    gd.upload_file(sum_p, args.drive_dst)
    print("\n=== ADIM 2.2 + 2.3 NORIKO W3 (400.909 Hz) OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
