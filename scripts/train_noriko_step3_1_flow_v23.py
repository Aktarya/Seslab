#!/usr/bin/env python3
"""
Seslab Faz 2 - Adim 3.1: 20 Saatlik Noriko FlowMelNet (v2.3 math_only + 2-20 Hz + no_time_grad)
- Veri Seti: Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz/
             (6.533 egitim + 20 val klip, Tur-1 W3 motorlari + noriko_w02_r2_classic_opt.speaker @ 400.909 Hz)
- Mimari: FlowMelNet (100-band BigVGAN Mel + 30 motor + 3 VTL prosody = 133 kosul kanali, dim=512, 12 katman)
- Kayip (Saf, degistirilmemis Faz 1 Kazanan Recete):
    CFM (MSE + 0.25*L1) + Mel-Freq-Gradient (0.06, no_time_grad) + 2-20 Hz DualScaleModulation (0.08)
- Resume Destegi: --resume-drive-file ile Ep 150 -> 500 devam eder, yeni --out-ckpt-name ile eski checkpoint'i ezmez.
- Zorunlu Cift Dogrulama:
    1) Gorulmemis Noriko Japonca val klibi (noriko_val_00001) -> Japonca whisper-medium CER + Mel100 + Buzz93
    2) Diller-arasi Sifir-Atis Turkce (clip_c4_1064.npz):
       - Test A (Uctan-uca Noriko W3): Turkce ses -> Japonca egitimli Noriko W3 -> Noriko VTL -> Flow -> BigVGAN
       - Test B (Motor transfer + z-clamp): clip_c4_1064 motorlari (+1 oktav F0, cikarimda [-3, +3] z-clamp) -> VTL -> Flow
"""

import os
import sys
import io
import math
import time
import json
import wave
import random
import shutil
import tarfile
import argparse
import datetime
import subprocess
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR, HOP_LENGTH, N_MELS, SIGMA_MIN,
    write_wav_24k, load_bigvgan_v2, FlowMelNet,
    sample_ode_midpoint, update_ema,
)
from train_flow_bigvgan_v23_ablation import DualScaleModulationLoss
from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
)

SR_VTL_DEFAULT = 44100.0 / 110.0  # 400.90909090909093 Hz
VTL_HEADER = (
    "# Motor series for VocalTractLab\n"
    "# Glottis + Vocal tract parameters\n"
    "# Step: 110 samples (~2.49433 ms at 44100 Hz)\n"
    "# Line 1: 11 glottis\n"
    "# Line 2: 19 tract\n"
    "#\n"
)


def extract_f0_voicing_energy_female(wav_f32: np.ndarray, n_frames: int, sr: int = SR, hop: int = HOP_LENGTH, win: int = 960):
    """Kadin sesi araligina (70-520 Hz) genisletilmis otokorelasyon F0 + voicing + log_rms."""
    pad = win // 2
    xp = np.pad(wav_f32, (pad, pad + win), mode="reflect")
    idx = np.arange(n_frames)[:, None] * hop + np.arange(win)[None, :]
    frames = xp[idx]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10).astype(np.float32)
    log_rms = np.log(rms + 1e-5).astype(np.float32)

    f0_in = frames - np.mean(frames, axis=1, keepdims=True)
    spec = np.fft.rfft(f0_in, n=2048, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=2048, axis=1)[:, :win]
    ac_norm = ac / (ac[:, 0:1] + 1e-8)

    min_lag, max_lag = int(sr / 520), int(sr / 70)
    sub = ac_norm[:, min_lag:max_lag]
    best_rel = np.argmax(sub, axis=1)
    best_val = sub[np.arange(n_frames), best_rel]
    best_lag = best_rel + min_lag

    voiced = ((best_val > 0.42) & (rms > 0.015)).astype(np.float32)
    f0_hz = np.where(voiced > 0.5, sr / np.maximum(best_lag, 1), 0.0).astype(np.float32)
    log_f0 = np.where(voiced > 0.5, np.log(np.maximum(f0_hz, 50.0)), 0.0).astype(np.float32)
    return np.stack([f0_hz, log_f0, voiced, log_rms, rms], axis=1)


def compute_buzz93_db(wav24: np.ndarray, sr: int = SR) -> float:
    """93.75 Hz (hop=256) zarf tarak/vizilti tepe orani (dB; dusuk = daha temiz)."""
    env = np.abs(wav24.astype(np.float64))
    env = env - np.mean(env)
    n_fft = 4096
    hop = 1024
    if len(env) < n_fft:
        env = np.pad(env, (0, n_fft - len(env)))
    win = np.hanning(n_fft)
    n_fr = max(1, (len(env) - n_fft) // hop + 1)
    mag_acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(n_fr):
        seg = env[i * hop:i * hop + n_fft] * win
        mag_acc += np.abs(np.fft.rfft(seg))
    mag = mag_acc / n_fr + 1e-12
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    peak_mask = (freqs >= 90.0) & (freqs <= 97.5)
    bg_mask = ((freqs >= 75.0) & (freqs <= 87.0)) | ((freqs >= 100.0) & (freqs <= 115.0))
    peak_db = 20.0 * np.log10(np.max(mag[peak_mask]) + 1e-12)
    bg_db = 20.0 * np.log10(np.median(mag[bg_mask]) + 1e-12)
    return float(peak_db - bg_db)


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


def word_error_rate(ref: str, hyp: str) -> float:
    import re
    r = re.sub(r"[^\w\s]", "", ref.lower()).split()
    h = re.sub(r"[^\w\s]", "", hyp.lower()).split()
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


def synth_vtl_400hz(m30_glottis_first: np.ndarray, speaker_path: str, work_dir: str, tag: str) -> np.ndarray:
    """m30_glottis_first: [T_400, 30] ([0..10]=glottis, [11..29]=tract) -> 24 kHz float32 wav."""
    import vocaltractlab_cython as vtl
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    wroot = os.path.join(work_dir, f"vtl_eval_{tag}")
    wdest = os.path.join(wroot, "vocaltractlab_cython")
    shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
    shutil.copyfile(speaker_path, os.path.join(wdest, "resources", "JD3.speaker"))

    mot_p = os.path.join(wroot, f"{tag}.txt")
    wav_p = os.path.join(wroot, f"{tag}_44k.wav")
    g_mat = m30_glottis_first[:, :11]
    t_mat = m30_glottis_first[:, 11:]
    with open(mot_p, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{m30_glottis_first.shape[0]}\n")
        for i in range(m30_glottis_first.shape[0]):
            f.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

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


def download_tr_clip(repo: str, tag: str, clip_name: str, dst_dir: str) -> str:
    """GitHub release dataset-5h-v21 icinden yalnizca clip_c4_1064.npz dosyasini bulup indirir."""
    os.makedirs(dst_dir, exist_ok=True)
    cached = os.path.join(dst_dir, clip_name)
    if os.path.isfile(cached):
        return cached
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    rel = json.loads(urllib.request.urlopen(
        urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Seslab-Noriko-Step3"}),
        timeout=60,
    ).read().decode())
    assets = sorted([x for x in rel.get("assets", []) if x["name"].endswith(".tar.gz")], key=lambda x: x["name"])
    for a in reversed(assets):
        tar_p = os.path.join(dst_dir, a["name"])
        if not os.path.isfile(tar_p):
            with urllib.request.urlopen(
                urllib.request.Request(a["browser_download_url"], headers={"User-Agent": "Seslab-Noriko-Step3"}), timeout=300
            ) as resp, open(tar_p, "wb") as f:
                shutil.copyfileobj(resp, f)
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if os.path.basename(m.name) == clip_name:
                    with open(cached, "wb") as out_f:
                        out_f.write(tf.extractfile(m).read())
                    os.remove(tar_p)
                    return cached
        os.remove(tar_p)
    raise FileNotFoundError(f"{clip_name} release {tag} icinde bulunamadi!")


class NorikoFlowDataset(Dataset):
    def __init__(self, items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=256):
        self.items = items
        self.real_mean, self.real_std = real_mean, real_std
        self.vtl_mean, self.vtl_std = vtl_mean, vtl_std
        self.c33_mean, self.c33_std = c33_mean, c33_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rm, vm, c33 = self.items[idx]
        rm = rm.astype(np.float32)
        vm = vm.astype(np.float32)
        c33 = c33.astype(np.float32)
        T = rm.shape[1]
        if T <= self.seg_frames:
            p = self.seg_frames - T
            rm = np.pad(rm, ((0, 0), (0, p)), mode="edge")
            vm = np.pad(vm, ((0, 0), (0, p)), mode="edge")
            c33 = np.pad(c33, ((0, 0), (0, p)), mode="edge")
        else:
            st = random.randint(0, T - self.seg_frames)
            rm = rm[:, st:st + self.seg_frames]
            vm = vm[:, st:st + self.seg_frames]
            c33 = c33[:, st:st + self.seg_frames]

        x1 = (rm - self.real_mean) / self.real_std
        cond = np.concatenate([(vm - self.vtl_mean) / self.vtl_std, (c33 - self.c33_mean) / self.c33_std], axis=0)
        return torch.from_numpy(x1), torch.from_numpy(cond)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--resume-drive-file", default="", help="Drive --drive-dst icinde devam edilecek .pt dosya adi")
    parser.add_argument("--out-ckpt-name", default="noriko_flow_v23_ep500.pt")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--tr-dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--tr-val-clip", default="clip_c4_1064.npz")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.2e-4)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--w-grad", type=float, default=0.06)
    parser.add_argument("--w-mod", type=float, default=0.08)
    parser.add_argument("--mod-max-hz", type=float, default=20.0)
    parser.add_argument("--aux-start-ep", type=int, default=12)
    parser.add_argument("--aux-ramp-ep", type=int, default=18)
    parser.add_argument("--max-minutes", type=float, default=115.0)
    parser.add_argument("--backup-every-ep", type=int, default=70)
    parser.add_argument("--work-dir", default="/content/work_step3_noriko")
    parser.add_argument("--out-dir", default="/content/out_step3_noriko")
    args = parser.parse_args()

    t0_all = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"=== FAZ 2 ADIM 3.1: NORIKO 20H FLOWMELNET (v2.3 math_only, 2-20 Hz, no_time_grad) | GPU: {gpu_name} ===", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) BigVGAN v2 yukle
    bigvgan_model, h_bv, get_mel_spectrogram = load_bigvgan_v2(args.bigvgan_dir, device)

    # 2) Drive'dan 14 egitim shard + val indir
    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)
    val_tar = os.path.join(tar_dir, "noriko_init_vtl_val.tar")
    gd.download_file(args.drive_src, "noriko_init_vtl_val.tar", val_tar)

    t_prep = time.time()
    train_items = []
    val_items = []
    val0_raw = None

    sum_rm = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_rm2 = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_vm = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_vm2 = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_c = np.zeros((33, 1), dtype=np.float64)
    sum_c2 = np.zeros((33, 1), dtype=np.float64)
    total_fr = 0

    def process_tar(tar_path: str, is_val: bool):
        nonlocal total_fr, val0_raw, sum_rm, sum_rm2, sum_vm, sum_vm2, sum_c, sum_c2
        cnt = 0
        with tarfile.open(tar_path, "r") as tf:
            members = sorted([m for m in tf.getmembers() if m.name.endswith(".npz")], key=lambda x: x.name)
            with torch.no_grad():
                for m in members:
                    d = np.load(io.BytesIO(tf.extractfile(m).read()))
                    r = d["real_wav"].astype(np.float32) / 32768.0
                    v = d["vtl_wav"].astype(np.float32) / 32768.0
                    m30_400 = d["motor30"].astype(np.float32)
                    L = min(len(r), len(v))
                    if L < 4800:
                        continue
                    r, v = r[:L], v[:L]

                    rm = get_mel_spectrogram(torch.from_numpy(r).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
                    vm = get_mel_spectrogram(torch.from_numpy(v).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
                    n_fr = min(rm.shape[1], vm.shape[1])
                    if n_fr < 40:
                        continue
                    rm, vm = rm[:, :n_fr], vm[:, :n_fr]

                    m30_t = F.interpolate(
                        torch.from_numpy(m30_400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
                    ).squeeze(0).numpy()

                    pros = extract_f0_voicing_energy_female(v, n_fr)
                    c33 = np.concatenate([m30_t, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)

                    item = (rm.astype(np.float16), vm.astype(np.float16), c33.astype(np.float16))
                    if is_val:
                        val_items.append(item)
                        if val0_raw is None:
                            val0_raw = (os.path.splitext(os.path.basename(m.name))[0], r, v, item)
                    else:
                        train_items.append(item)
                        rm_t, vm_t = rm.astype(np.float64), vm.astype(np.float64)
                        sum_rm += rm_t.sum(axis=1, keepdims=True)
                        sum_rm2 += (rm_t ** 2).sum(axis=1, keepdims=True)
                        sum_vm += vm_t.sum(axis=1, keepdims=True)
                        sum_vm2 += (vm_t ** 2).sum(axis=1, keepdims=True)
                        sum_c += c33.sum(axis=1, keepdims=True)
                        sum_c2 += (c33 ** 2).sum(axis=1, keepdims=True)
                        total_fr += n_fr
                    cnt += 1
        return cnt

    n_v = process_tar(val_tar, is_val=True)
    os.remove(val_tar)
    print(f"  Val hazir: {n_v} klip (ilk klip: {val0_raw[0]})", flush=True)

    for si in range(14):
        sn = f"noriko_init_vtl_shard_{si:03d}.tar"
        sp = os.path.join(tar_dir, sn)
        gd.download_file(args.drive_src, sn, sp)
        process_tar(sp, is_val=False)
        os.remove(sp)
        if (si + 1) % 3 == 0 or si == 13:
            print(f"  Shard {si+1:2d}/14 islendi | toplam egitim={len(train_items)} klip | {(time.time()-t_prep)/60:.1f} dk", flush=True)

    bigvgan_model = bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    real_mean = (sum_rm / total_fr).astype(np.float32)
    real_std = np.maximum(np.sqrt(np.maximum(sum_rm2 / total_fr - real_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    vtl_mean = (sum_vm / total_fr).astype(np.float32)
    vtl_std = np.maximum(np.sqrt(np.maximum(sum_vm2 / total_fr - vtl_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    c33_mean = (sum_c / total_fr).astype(np.float32)
    c33_std = np.maximum(np.sqrt(np.maximum(sum_c2 / total_fr - c33_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    print(f"Veri on-hazirlik tamam: {len(train_items)} egitim + {len(val_items)} val ({(time.time()-t_prep)/60:.1f} dk)", flush=True)

    # 3) FlowMelNet (Resume veya Sifirdan)
    mod_loss_fn = DualScaleModulationLoss(max_mod_hz=args.mod_max_hz).to(device)
    net_raw = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device)
    net_ema = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()

    start_ep = 0
    best_val_mel = 999.0
    best_state = None
    if args.resume_drive_file:
        res_p = os.path.join(args.work_dir, args.resume_drive_file)
        gd.download_file(args.drive_dst, args.resume_drive_file, res_p)
        ck = torch.load(res_p, map_location=device, weights_only=False)
        net_raw.load_state_dict(ck["model"])
        net_ema.load_state_dict(ck["model"])
        real_mean = np.asarray(ck["real_mean"], dtype=np.float32)
        real_std = np.asarray(ck["real_std"], dtype=np.float32)
        vtl_mean = np.asarray(ck["vtl_mean"], dtype=np.float32)
        vtl_std = np.asarray(ck["vtl_std"], dtype=np.float32)
        c33_mean = np.asarray(ck["c33_mean"], dtype=np.float32)
        c33_std = np.asarray(ck["c33_std"], dtype=np.float32)
        start_ep = int(ck.get("epochs_completed", 0))
        best_val_mel = float(ck.get("best_val_mel100_l1", 999.0))
        best_state = {k: v.detach().cpu() for k, v in net_ema.state_dict().items()}
        print(f"[RESUME OK] {args.resume_drive_file} yuklendi | Ep {start_ep} -> {args.epochs} (mevcut best Val4 Mel100={best_val_mel:.4f})", flush=True)
    else:
        net_ema.load_state_dict(net_raw.state_dict())

    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)

    ds = NorikoFlowDataset(train_items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    rem_epochs = max(1, args.epochs - start_ep)
    warmup_ep = 5 if start_ep > 0 else 8

    def lr_lambda(step_ep):
        if step_ep < warmup_ep:
            return float(step_ep + 1) / float(max(1, warmup_ep))
        prog = float(step_ep - warmup_ep) / float(max(1, rem_epochs - warmup_ep))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    val_track = []
    for rm_v, vm_v, c33_v in val_items[:4]:
        cn = np.concatenate([(vm_v.astype(np.float32) - vtl_mean) / vtl_std, (c33_v.astype(np.float32) - c33_mean) / c33_std], axis=0)
        val_track.append((torch.from_numpy(cn).unsqueeze(0).to(device), torch.from_numpy(rm_v.astype(np.float32)).unsqueeze(0).to(device)))
    val_vtl_l1 = float(np.mean([float(F.l1_loss(torch.from_numpy(vm_v.astype(np.float32)), torch.from_numpy(rm_v.astype(np.float32))).item()) for rm_v, vm_v, _ in val_items[:4]]))

    ckpt_path = os.path.join(args.out_dir, args.out_ckpt_name)
    train_epochs, train_hist, val_epochs, val_mel_hist = [], [], [], []
    completed_ep = start_ep

    t_flow0 = time.time()
    print(f"\n=== FLOWMELNET EGITIM BASLIYOR (Ep {start_ep+1}..{args.epochs}, {len(loader)} adim/ep, max {args.max_minutes:.0f} dk) ===", flush=True)
    for ep in range(start_ep + 1, args.epochs + 1):
        net_raw.train()
        ep_cfm, ep_grad, ep_mod, steps = 0.0, 0.0, 0.0, 0
        aux_ramp = min(1.0, max(0.0, float(ep - args.aux_start_ep) / float(max(1, args.aux_ramp_ep))))

        for x1, cond in loader:
            x1 = x1.to(device, non_blocking=True)
            cond = cond.to(device, non_blocking=True)
            B = x1.shape[0]

            drop_mask = (torch.rand(B, 1, 1, device=device) < args.p_uncond).to(cond.dtype)
            cond_in = cond * (1.0 - drop_mask)
            cond_ok = (1.0 - drop_mask.view(B))

            t = torch.sigmoid(torch.randn(B, device=device) * 0.8)
            t_view = t.view(B, 1, 1)
            x0 = torch.randn_like(x1)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_view) * x0 + t_view * x1
            u_t = x1 - (1.0 - SIGMA_MIN) * x0

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                v_pred = net_raw(x_t, t, cond_in)
                loss_cfm = F.mse_loss(v_pred, u_t) + 0.25 * F.l1_loss(v_pred, u_t)
                loss = loss_cfm
                lg_v, lm_v = 0.0, 0.0

                if aux_ramp > 0.0:
                    w_t = torch.clamp((t - 0.35) / 0.65, 0.0, 1.0).pow(2) * cond_ok
                    w_sum = w_t.sum()
                    if w_sum > 1e-4:
                        x1_hat_norm = x_t + (1.0 - t_view) * v_pred
                        x1_hat_mel = x1_hat_norm * t_real_std + t_real_mean
                        x1_real_mel = x1 * t_real_std + t_real_mean

                        df_h = x1_hat_mel[:, 1:, :] - x1_hat_mel[:, :-1, :]
                        df_r = x1_real_mel[:, 1:, :] - x1_real_mel[:, :-1, :]
                        pb_g = (df_h - df_r).abs().mean(dim=(1, 2))
                        l_g = (pb_g * w_t).sum() / w_sum
                        loss = loss + (aux_ramp * args.w_grad) * l_g
                        lg_v = float(l_g.item())

                        pb_m = mod_loss_fn(x1_hat_mel, x1_real_mel)
                        l_m = (pb_m * w_t).sum() / w_sum
                        loss = loss + (aux_ramp * args.w_mod) * l_m
                        lm_v = float(l_m.item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf tespit edildi! Epoch {ep}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 2.0)
                opt.step()

            update_ema(net_ema, net_raw, 0.9985 if ep > 25 else 0.995)
            ep_cfm += float(loss_cfm.item())
            ep_grad += lg_v
            ep_mod += lm_v
            steps += 1

        sched.step()
        completed_ep = ep
        train_epochs.append(ep)
        train_hist.append(ep_cfm / max(1, steps))

        elapsed_m = (time.time() - t_flow0) / 60.0
        do_val = (ep == start_ep + 1 or ep % 20 == 0 or ep == args.epochs or elapsed_m >= args.max_minutes)
        if do_val:
            net_ema.eval()
            v_l1s = []
            with torch.inference_mode():
                for tc, trm in val_track:
                    pred_n = sample_ode_midpoint(net_ema, tc, steps=16, cfg_scale=1.0, seed=42)
                    pred_m = pred_n * t_real_std + t_real_mean
                    v_l1s.append(float(F.l1_loss(pred_m, trm).item()))
            vmel_l1 = float(np.mean(v_l1s))
            val_epochs.append(ep)
            val_mel_hist.append(vmel_l1)
            if vmel_l1 < best_val_mel:
                best_val_mel = vmel_l1
                best_state = {k: v.detach().cpu() for k, v in net_ema.state_dict().items()}
            print(
                f"  Flow Ep {ep:3d}/{args.epochs} | CFM {ep_cfm/steps:.4f} | Grad {ep_grad/steps:.4f} | "
                f"Mod20 {ep_mod/steps:.4f} | Val4 Mel100 L1 {vmel_l1:.4f} (best {best_val_mel:.4f}, VTL {val_vtl_l1:.4f}) | {elapsed_m:.1f} dk",
                flush=True,
            )

        if args.backup_every_ep > 0 and (ep - start_ep) % args.backup_every_ep == 0 and ep < args.epochs and best_state is not None:
            torch.save({
                "model": best_state,
                "real_mean": real_mean, "real_std": real_std,
                "vtl_mean": vtl_mean, "vtl_std": vtl_std,
                "c33_mean": c33_mean, "c33_std": c33_std,
                "epochs_completed": completed_ep, "best_val_mel100_l1": best_val_mel,
                "speaker": os.path.basename(args.speaker), "sr_vtl": SR_VTL_DEFAULT,
                "mode": "v23_math_only_2_20hz_no_time_grad_vtl_prosody",
            }, ckpt_path)
            gd.upload_file(ckpt_path, args.drive_dst)
            print(f"  [DRIVE YEDEK OK] Ep {ep} -> {args.drive_dst}/{args.out_ckpt_name}", flush=True)

        if elapsed_m >= args.max_minutes:
            print(f"  [SURE SINIRI] {elapsed_m:.1f} dk doldu, Ep {ep}'de guvenle sonlandiriliyor.", flush=True)
            break

    if best_state is not None:
        net_ema.load_state_dict(best_state)
    net_ema.eval()
    torch.save({
        "model": {k: v.detach().cpu() for k, v in net_ema.state_dict().items()},
        "real_mean": real_mean, "real_std": real_std,
        "vtl_mean": vtl_mean, "vtl_std": vtl_std,
        "c33_mean": c33_mean, "c33_std": c33_std,
        "epochs_completed": completed_ep, "best_val_mel100_l1": best_val_mel,
        "speaker": os.path.basename(args.speaker), "sr_vtl": SR_VTL_DEFAULT,
        "mode": "v23_math_only_2_20hz_no_time_grad_vtl_prosody",
    }, ckpt_path)
    gd.upload_file(ckpt_path, args.drive_dst)
    print(f"[DRIVE MODEL OK] {args.drive_dst}/{args.out_ckpt_name} (Ep {completed_ep}, Val4 Mel100={best_val_mel:.4f})", flush=True)

    # ==================== ZORUNLU CIFT DOGRULAMA ====================
    bigvgan_model = bigvgan_model.to(device).eval()

    def infer_flow_wav(vm_np, c33_np, cfg_scale: float, z_clamp: float = 0.0):
        c33_n = (c33_np - c33_mean) / c33_std
        if z_clamp > 0.0:
            c33_n = np.clip(c33_n, -z_clamp, z_clamp)
        cn = np.concatenate([(vm_np - vtl_mean) / vtl_std, c33_n], axis=0)
        tc = torch.from_numpy(cn).unsqueeze(0).to(device)
        with torch.inference_mode():
            pred_n = sample_ode_midpoint(net_ema, tc, steps=16, cfg_scale=cfg_scale, seed=42)
            pred_m = pred_n * t_real_std + t_real_mean
            wav = bigvgan_model(pred_m).squeeze().cpu().numpy().astype(np.float32)
        return wav, pred_m.squeeze(0).cpu().numpy()

    # 1) Gorulmemis Noriko Japonca Val Klibi
    ja_cid, ja_ref, ja_vtl, (ja_rm16, ja_vm16, ja_c33_16) = val0_raw
    ja_rm = ja_rm16.astype(np.float32)
    ja_vm = ja_vm16.astype(np.float32)
    ja_c33 = ja_c33_16.astype(np.float32)

    ja_flow10, ja_m10 = infer_flow_wav(ja_vm, ja_c33, cfg_scale=1.0)
    ja_flow125, ja_m125 = infer_flow_wav(ja_vm, ja_c33, cfg_scale=1.25)

    L_ja = min(len(ja_ref), len(ja_vtl), len(ja_flow10), len(ja_flow125))
    ja_ref, ja_vtl, ja_flow10, ja_flow125 = ja_ref[:L_ja], ja_vtl[:L_ja], ja_flow10[:L_ja], ja_flow125[:L_ja]
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_ja_ref.wav"), ja_ref)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_ja_flow_cfg10.wav"), ja_flow10)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_ja_flow_cfg125.wav"), ja_flow125)

    ja_mel_vtl = float(np.mean(np.abs(ja_vm - ja_rm)))
    ja_mel_10 = float(np.mean(np.abs(ja_m10 - ja_rm)))
    ja_mel_125 = float(np.mean(np.abs(ja_m125 - ja_rm)))

    # 2) Diller-arasi Sifir-Atis Turkce Testi (clip_c4_1064.npz)
    print("\n=== DILLER-ARASI SIFIR-ATIS TURKCE TESTI (A: NORIKO W3 | B: Z-CLAMP +1 OKTAV) ===", flush=True)
    tr_npz_p = download_tr_clip(args.repo, args.tr_dataset_tag, args.tr_val_clip, os.path.join(args.work_dir, "tr_val"))
    td = np.load(tr_npz_p)
    tr_ref_male = td["real_int16"].astype(np.float32) / 32768.0
    m30_tr_93 = (td["motor30_f16"] if "motor30_f16" in td else td["motor30"]).astype(np.float32)
    rms_ref_tr = float(np.sqrt(np.mean(tr_ref_male ** 2)) + 1e-6)

    def align_rms(yv, target_rms):
        yv = yv * (target_rms / (float(np.sqrt(np.mean(yv ** 2))) + 1e-6))
        pk = float(np.max(np.abs(yv)) + 1e-6)
        return yv * (0.96 / pk) if pk > 0.96 else yv

    # --- Test A: Uctan-uca Noriko W3 (Turkce ses -> Japonca egitimli Noriko W3 -> Noriko VTL -> Flow) ---
    w3_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    ck_w3 = torch.load(w3_p, map_location=device, weights_only=False)
    w3_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device).eval()
    w3_net.load_state_dict(ck_w3["state_dict"])
    w3_mean = np.asarray(ck_w3["m_mean"], dtype=np.float32)
    w3_std = np.asarray(ck_w3["m_std"], dtype=np.float32)
    w3_lo = np.asarray(ck_w3["lo_30"], dtype=np.float32)
    w3_hi = np.asarray(ck_w3["hi_30"], dtype=np.float32)
    sr_vtl_w3 = float(ck_w3.get("sr_vtl", SR_VTL_DEFAULT))

    n_vtl_tr = max(10, int(round(len(tr_ref_male) * (sr_vtl_w3 / float(SR)))))
    mel4_tr, rms4_tr = compute_400hz_audio_feats(tr_ref_male, n_vtl_tr, sr_vtl_w3)
    lr4_tr = ((np.log(rms4_tr.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
    f81_tr = np.concatenate([mel4_tr.astype(np.float32), lr4_tr], axis=0)
    with torch.inference_mode():
        mn_w3 = w3_net(torch.from_numpy(f81_tr).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
    mp_w3_400 = np.clip(mn_w3 * w3_std[:, None] + w3_mean[:, None], w3_lo[:, None], w3_hi[:, None]).T  # [T_400, 30]
    del w3_net, ck_w3

    tr_w3_vtl = align_rms(synth_vtl_400hz(mp_w3_400, args.speaker, args.work_dir, "tr_w3_noriko"), rms_ref_tr)
    with torch.no_grad():
        tr_w3_vm = get_mel_spectrogram(torch.from_numpy(tr_w3_vtl).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
    n_fr_a = tr_w3_vm.shape[1]
    mp_w3_93 = F.interpolate(
        torch.from_numpy(mp_w3_400.T).unsqueeze(0), size=n_fr_a, mode="linear", align_corners=False
    ).squeeze(0).numpy()
    tr_w3_pros = extract_f0_voicing_energy_female(tr_w3_vtl, n_fr_a)
    tr_w3_c33 = np.concatenate([mp_w3_93, tr_w3_pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
    tr_w3_flow125, _ = infer_flow_wav(tr_w3_vm, tr_w3_c33, cfg_scale=1.25, z_clamp=0.0)

    # --- Test B: Faz-1 Turkce motor (+1 oktav F0) + cikarimda z-clamp [-3, +3] ---
    import vocaltractlab_cython as vtl
    g_info = vtl.get_param_info("glottis")
    t_info = vtl.get_param_info("tract")
    g_lo = np.array([float(p["min"]) for p in g_info], dtype=np.float32)
    g_hi = np.array([float(p["max"]) for p in g_info], dtype=np.float32)
    t_lo = np.array([float(p["min"]) for p in t_info], dtype=np.float32)
    t_hi = np.array([float(p["max"]) for p in t_info], dtype=np.float32)

    t_tr = np.clip(m30_tr_93[:, :19], t_lo[None, :], t_hi[None, :])
    g_tr = np.clip(m30_tr_93[:, 19:].copy(), g_lo[None, :], g_hi[None, :])
    g_tr[:, 0] = np.clip(g_tr[:, 0] * 2.0, g_lo[0], g_hi[0])
    m30_tr_gfirst_93 = np.concatenate([g_tr, t_tr], axis=1)
    m30_tr_400 = F.interpolate(
        torch.from_numpy(m30_tr_gfirst_93.T).unsqueeze(0), size=n_vtl_tr, mode="linear", align_corners=False
    ).squeeze(0).numpy().T
    tr_b_vtl = align_rms(synth_vtl_400hz(m30_tr_400, args.speaker, args.work_dir, "tr_b_noriko"), rms_ref_tr)
    with torch.no_grad():
        tr_b_vm = get_mel_spectrogram(torch.from_numpy(tr_b_vtl).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
    n_fr_b = tr_b_vm.shape[1]
    m30_b_93 = F.interpolate(
        torch.from_numpy(m30_tr_gfirst_93.T).unsqueeze(0), size=n_fr_b, mode="linear", align_corners=False
    ).squeeze(0).numpy()
    tr_b_pros = extract_f0_voicing_energy_female(tr_b_vtl, n_fr_b)
    tr_b_c33 = np.concatenate([m30_b_93, tr_b_pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
    tr_zclamp_flow125, _ = infer_flow_wav(tr_b_vm, tr_b_c33, cfg_scale=1.25, z_clamp=3.0)

    L_tr = min(len(tr_ref_male), len(tr_w3_vtl), len(tr_w3_flow125), len(tr_zclamp_flow125))
    tr_ref_male = tr_ref_male[:L_tr]
    tr_w3_vtl = tr_w3_vtl[:L_tr]
    tr_w3_flow125 = tr_w3_flow125[:L_tr]
    tr_zclamp_flow125 = tr_zclamp_flow125[:L_tr]

    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_tr_w3_vtl.wav"), tr_w3_vtl)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_tr_w3_flow_cfg125.wav"), tr_w3_flow125)
    write_wav_24k(os.path.join(args.out_dir, "noriko_s3_ep500_tr_zclamp_flow_cfg125.wav"), tr_zclamp_flow125)

    # 3) Whisper-medium ASR
    bigvgan_model = bigvgan_model.cpu()
    net_ema = net_ema.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    def transcribe(wav24, lang: str):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ja_txt_ref = transcribe(ja_ref, "ja")
    ja_txt_10 = transcribe(ja_flow10, "ja")
    ja_txt_125 = transcribe(ja_flow125, "ja")

    tr_txt_ref = transcribe(tr_ref_male, "tr")
    tr_txt_w3_vtl = transcribe(tr_w3_vtl, "tr")
    tr_txt_w3_flow = transcribe(tr_w3_flow125, "tr")
    tr_txt_zc_flow = transcribe(tr_zclamp_flow125, "tr")

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(train_epochs, train_hist, color="#2563eb", lw=1.8, label="Train CFM Loss")
    axes[0].set_title(f"Noriko 20h FlowMelNet v2.3 (Ep {start_ep} -> {completed_ep})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CFM Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_epochs, val_mel_hist, "o-", color="#16a34a", lw=2, label=f"Val4 Mel100 L1 (best {best_val_mel:.4f})")
    axes[1].axhline(val_vtl_l1, color="#64748b", ls="--", label=f"VTL Giris ({val_vtl_l1:.4f})")
    axes[1].set_title(
        f"JA CER: {char_error_rate(ja_txt_ref, ja_txt_125)*100:.1f}% | "
        f"TR W3-Flow CER: {char_error_rate(tr_txt_ref, tr_txt_w3_flow)*100:.1f}%"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mel100 L1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_1_noriko_flow_ep500_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "gpu": gpu_name,
        "train_clips": len(train_items),
        "val_clips": len(val_items),
        "start_epoch": start_ep,
        "epochs_completed": completed_ep,
        "best_val4_mel100_l1": round(best_val_mel, 4),
        "val4_vtl_mel100_l1": round(val_vtl_l1, 4),
        "ckpt_name": args.out_ckpt_name,
        "speaker": os.path.basename(args.speaker),
        "ja_val_clip": ja_cid,
        "ja_mel100_vtl": round(ja_mel_vtl, 4),
        "ja_mel100_flow_cfg10": round(ja_mel_10, 4),
        "ja_mel100_flow_cfg125": round(ja_mel_125, 4),
        "ja_cer_flow_cfg10_pct": round(char_error_rate(ja_txt_ref, ja_txt_10) * 100.0, 2),
        "ja_cer_flow_cfg125_pct": round(char_error_rate(ja_txt_ref, ja_txt_125) * 100.0, 2),
        "ja_buzz93_ref_db": round(compute_buzz93_db(ja_ref), 2),
        "ja_buzz93_flow_cfg10_db": round(compute_buzz93_db(ja_flow10), 2),
        "ja_buzz93_flow_cfg125_db": round(compute_buzz93_db(ja_flow125), 2),
        "ja_ref_text": ja_txt_ref,
        "ja_flow125_text": ja_txt_125,
        "tr_zeroshot_clip": args.tr_val_clip,
        "tr_w3_vtl_cer_pct": round(char_error_rate(tr_txt_ref, tr_txt_w3_vtl) * 100.0, 2),
        "tr_w3_vtl_wer_pct": round(word_error_rate(tr_txt_ref, tr_txt_w3_vtl) * 100.0, 2),
        "tr_w3_flow_cer_pct": round(char_error_rate(tr_txt_ref, tr_txt_w3_flow) * 100.0, 2),
        "tr_w3_flow_wer_pct": round(word_error_rate(tr_txt_ref, tr_txt_w3_flow) * 100.0, 2),
        "tr_w3_flow_buzz93_db": round(compute_buzz93_db(tr_w3_flow125), 2),
        "tr_zclamp_flow_cer_pct": round(char_error_rate(tr_txt_ref, tr_txt_zc_flow) * 100.0, 2),
        "tr_zclamp_flow_wer_pct": round(word_error_rate(tr_txt_ref, tr_txt_zc_flow) * 100.0, 2),
        "tr_zclamp_flow_buzz93_db": round(compute_buzz93_db(tr_zclamp_flow125), 2),
        "tr_ref_text": tr_txt_ref,
        "tr_w3_vtl_text": tr_txt_w3_vtl,
        "tr_w3_flow_text": tr_txt_w3_flow,
        "tr_zclamp_flow_text": tr_txt_zc_flow,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step3_1_noriko_flow_ep500_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    gd.upload_file(sum_p, args.drive_dst)
    print("\n=== FAZ 2 ADIM 3.1 NORIKO 20H FLOWMELNET (EP 500) OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
