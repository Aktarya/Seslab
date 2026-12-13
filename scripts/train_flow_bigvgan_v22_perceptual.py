#!/usr/bin/env python3
"""
Seslab Adim 3 (v2.2 Perceptual): Saf 100-Bant Flow + BigVGAN v2
- Dogrudan 100-bant Mel100ToVUVNet (w_vuv = 0.08)
- Spektral Keskinlik Mel-Gradient (w_grad = 0.10)
- Hafif Whisper-Small Encoder Kosinus Kaybi (w_whisp = 0.06, karma plan: Ep<=1250 every=6, Ep>1250 every=4)
- Resume destegi (--resume-ckpt, --vuv-ckpt) + her 100 epochta Google Drive yedekleme (--drive-backup-dir)
"""

import os
import sys
import math
import time
import json
import random
import argparse
import datetime
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly
from scipy.optimize import nnls

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR, HOP_LENGTH, N_MELS, SIGMA_MIN,
    write_wav_24k, extract_f0_voicing_energy, load_bigvgan_v2,
    download_dataset, FlowMelNet, sample_ode_midpoint,
    full_acoustic_report, mr_stft_loss, update_ema,
)

SR_W = 16000
HOP_W = 160
N_FFT_BV = 1024
N_MELS_W = 80


def build_mel100_to_mel80_matrix() -> np.ndarray:
    import librosa
    fb_bv = librosa.filters.mel(sr=SR, n_fft=N_FFT_BV, n_mels=N_MELS, fmin=0.0, fmax=12000.0)
    fb_w_24k = librosa.filters.mel(sr=SR, n_fft=N_FFT_BV, n_mels=N_MELS_W, fmin=0.0, fmax=8000.0)
    M = np.zeros((N_MELS_W, N_MELS), dtype=np.float32)
    A = fb_bv.T
    for i in range(N_MELS_W):
        w, _ = nnls(A, fb_w_24k[i])
        M[i] = w.astype(np.float32)
    return M


def mel100_to_whisper_mel80_batch(mel100: torch.Tensor, M_100_80: torch.Tensor):
    T_bv = mel100.shape[-1]
    T_w = max(8, int(round(T_bv * (HOP_LENGTH / SR) * (SR_W / HOP_W))))
    pow100 = torch.exp(torch.clamp(2.0 * mel100.float(), min=-25.0, max=20.0))
    pow80 = torch.matmul(M_100_80.unsqueeze(0), pow100)
    pow80 = F.interpolate(pow80, size=T_w, mode="linear", align_corners=False)
    log_spec = torch.clamp(pow80, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
    w_mel = (log_spec + 4.0) / 4.0
    if T_w >= 3000:
        w_mel = w_mel[:, :, :3000]
        t_enc = 1500
    else:
        w_mel = F.pad(w_mel, (0, 3000 - T_w), mode="constant", value=0.0)
        t_enc = max(1, T_w // 2)
    return w_mel, t_enc


class Mel100ToVUVNet(nn.Module):
    def __init__(self, in_dim: int = N_MELS, dim: int = 128):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, dim, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=5, padding=2 * d, dilation=d),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv1d(dim, dim, kernel_size=1),
            )
            for d in (1, 2, 4)
        ])
        self.head = nn.Conv1d(dim, 1, kernel_size=1)

    def forward(self, mel100: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(mel100))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(1)


def _pyworld_vuv_bv_worker(fp: str):
    import pyworld as pw
    d = np.load(fp)
    r24 = d["real_int16"].astype(np.float32) / 32768.0
    v24 = d["vtl_int16"].astype(np.float32) / 32768.0
    L = min(len(r24), len(v24))
    r24, v24 = r24[:L], v24[:L]
    n_bv = max(1, L // HOP_LENGTH)

    r16 = resample_poly(r24, 2, 3).astype(np.float32)
    v16 = resample_poly(v24, 2, 3).astype(np.float32)
    n_w = min(len(r16), len(v16)) // HOP_W

    def get_mask_bv(w16, apply_rms_gate: bool):
        x64 = w16[:n_w * HOP_W].astype(np.float64)
        _f0, t_ax = pw.dio(x64, SR_W, f0_floor=60.0, f0_ceil=260.0, frame_period=10.0)
        f0 = pw.stonemask(x64, _f0, t_ax, SR_W)
        f0 = f0[:n_w] if len(f0) >= n_w else np.pad(f0, (0, n_w - len(f0)), mode="edge")
        m = ((f0 >= 60.0) & (f0 <= 260.0)).astype(np.float32)
        if apply_rms_gate:
            pad = HOP_W
            xp = np.pad(w16[:n_w * HOP_W], (pad, pad + 320), mode="reflect")
            idx = np.arange(n_w)[:, None] * HOP_W + np.arange(320)[None, :]
            rms = np.sqrt(np.mean(xp[idx] ** 2, axis=1) + 1e-10)
            m = m * (rms >= 0.008).astype(np.float32)
        x_old = np.linspace(0.0, 1.0, len(m))
        x_new = np.linspace(0.0, 1.0, n_bv)
        return (np.interp(x_new, x_old, m) >= 0.5).astype(np.float32)

    return os.path.basename(fp), get_mask_bv(r16, True).astype(np.float16), get_mask_bv(v16, False).astype(np.float16)


class VUV100Dataset(Dataset):
    def __init__(self, items, seg_frames=256):
        self.items = items
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        rm, vm, _, r_vuv, v_vuv = self.items[idx % len(self.items)]
        use_vtl = (idx % 2 == 1)
        mel = (vm if use_vtl else rm).astype(np.float32)
        vuv = (v_vuv if use_vtl else r_vuv).astype(np.float32)
        T = mel.shape[1]
        if T <= self.seg_frames:
            p = self.seg_frames - T
            mel = np.pad(mel, ((0, 0), (0, p)), mode="edge")
            vuv = np.pad(vuv, (0, p), mode="constant")
        else:
            st = random.randint(0, T - self.seg_frames)
            mel = mel[:, st:st + self.seg_frames]
            vuv = vuv[st:st + self.seg_frames]
        return torch.from_numpy(mel), torch.from_numpy(vuv)


class FlowPerceptualDataset(Dataset):
    def __init__(self, items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=256):
        self.items = items
        self.real_mean, self.real_std = real_mean, real_std
        self.vtl_mean, self.vtl_std = vtl_mean, vtl_std
        self.c33_mean, self.c33_std = c33_mean, c33_std
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 2

    def __getitem__(self, idx):
        rm, vm, c33, r_vuv, _ = self.items[idx % len(self.items)]
        T = rm.shape[1]
        if T <= self.seg_frames:
            p = self.seg_frames - T
            rm = np.pad(rm, ((0, 0), (0, p)), mode="edge")
            vm = np.pad(vm, ((0, 0), (0, p)), mode="edge")
            c33 = np.pad(c33, ((0, 0), (0, p)), mode="edge")
            r_vuv = np.pad(r_vuv, (0, p), mode="constant")
        else:
            st = random.randint(0, T - self.seg_frames)
            rm = rm[:, st:st + self.seg_frames]
            vm = vm[:, st:st + self.seg_frames]
            c33 = c33[:, st:st + self.seg_frames]
            r_vuv = r_vuv[st:st + self.seg_frames]
        x1 = (rm.astype(np.float32) - self.real_mean) / self.real_std
        vm_n = (vm.astype(np.float32) - self.vtl_mean) / self.vtl_std
        c33_n = (c33.astype(np.float32) - self.c33_mean) / self.c33_std
        cond = np.concatenate([vm_n, c33_n], axis=0)
        return torch.from_numpy(x1), torch.from_numpy(cond), torch.from_numpy(r_vuv.astype(np.float32))


def train_mel100_vuv_judge(train_items, val_item, device, use_cuda, amp_dtype, out_dir, epochs=30):
    t0 = time.time()
    print(f"=== FAZ 1: Dogrudan 100-Bant Mel100ToVUVNet Egitimi ({epochs} ep) ===", flush=True)
    ds_v = VUV100Dataset(train_items, seg_frames=256)
    ld_v = DataLoader(ds_v, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    judge = Mel100ToVUVNet(in_dim=N_MELS, dim=128).to(device)
    opt = torch.optim.AdamW(judge.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    v_rm = torch.from_numpy(val_item[0].astype(np.float32)).unsqueeze(0).to(device)
    v_vm = torch.from_numpy(val_item[1].astype(np.float32)).unsqueeze(0).to(device)
    v_rv = val_item[3].astype(np.float32)
    v_vv = val_item[4].astype(np.float32)

    best_acc, best_real_acc, best_state = 0.0, 0.0, None
    for ep in range(1, epochs + 1):
        judge.train()
        for mel, vuv in ld_v:
            mel, vuv = mel.to(device), vuv.to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                loss = F.binary_cross_entropy_with_logits(judge(mel), vuv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            judge.eval()
            with torch.no_grad():
                pr_r = (torch.sigmoid(judge(v_rm))[0].cpu().numpy() >= 0.5).astype(np.float32)
                pr_v = (torch.sigmoid(judge(v_vm))[0].cpu().numpy() >= 0.5).astype(np.float32)
                acc_r = 100.0 * float(np.mean(pr_r == v_rv))
                acc_v = 100.0 * float(np.mean(pr_v == v_vv))
                acc = 0.5 * (acc_r + acc_v)
                if acc > best_acc:
                    best_acc, best_real_acc = acc, acc_r
                    best_state = {k: v.detach().cpu().clone() for k, v in judge.state_dict().items()}
    judge.load_state_dict(best_state)
    judge.eval()
    for p in judge.parameters():
        p.requires_grad_(False)
    torch.save({"model": best_state, "val_acc_pct": round(best_acc, 2), "val_real_acc_pct": round(best_real_acc, 2)},
               os.path.join(out_dir, "mel100_vuv_judge.pt"))
    print(f"Mel100ToVUVNet hazir! RealAcc={best_real_acc:.2f}% | Ort={best_acc:.2f}% ({time.time() - t0:.1f} sn)", flush=True)
    return judge, best_real_acc, best_acc


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--data-dir", default="/content/data_flow_v22")
    parser.add_argument("--out-dir", default="/content/out_flow_v22")
    parser.add_argument("--resume-ckpt", default="")
    parser.add_argument("--vuv-ckpt", default="")
    parser.add_argument("--drive-backup-dir", default="")
    parser.add_argument("--backup-every", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1650)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--sway-coef", type=float, default=-0.5)
    parser.add_argument("--w-vuv", type=float, default=0.08)
    parser.add_argument("--w-grad", type=float, default=0.10)
    parser.add_argument("--w-whisp", type=float, default=0.06)
    parser.add_argument("--whisper-every", type=int, default=6)
    parser.add_argument("--whisper-every-late", type=int, default=4)
    parser.add_argument("--whisper-late-ep", type=int, default=1250)
    parser.add_argument("--aux-start-ep", type=int, default=40)
    parser.add_argument("--aux-ramp-ep", type=int, default=80)
    parser.add_argument("--max-minutes", type=float, default=290.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Device: {gpu_name} | amp={amp_dtype} | target_ep={args.epochs} | wh_every={args.whisper_every}->{args.whisper_every_late}@{args.whisper_late_ep}", flush=True)

    # Opsiyonel Google Drive istemcisi (her 100 epochta yedekleme icin)
    gd_client = None
    if args.drive_backup_dir and os.environ.get("GDRIVE_REFRESH_TOKEN"):
        try:
            from gdrive_sync import GDriveClient
            gd_client = GDriveClient()
            print(f"Google Drive 100-epoch yedekleme aktif: {args.drive_backup_dir}", flush=True)
        except Exception as e:
            print(f"UYARI: Drive yedekleme baslatilamadi ({e})", flush=True)

    # 1. Veri seti + pyworld VUV
    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    val_candidates = [f for f in npz_files if os.path.basename(f) == "clip_c4_1064.npz"]
    val_file = val_candidates[0] if val_candidates else npz_files[-1]

    t_pw = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    pw_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for nm, rv, vv in ex.map(_pyworld_vuv_bv_worker, npz_files):
            pw_map[nm] = (rv, vv)
    print(f"pyworld 93.75 fps VUV cikarildi: {len(pw_map)} klip ({time.time() - t_pw:.1f} sn)", flush=True)

    # 2. BigVGAN 100-band Mel on-hazirlik
    bigvgan_model, h, get_mel_spectrogram = load_bigvgan_v2(args.bigvgan_dir, device)
    t_prep = time.time()
    all_items, val_item, val_real_wav = [], None, None

    sum_rm = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_rm2 = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_vm = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_vm2 = np.zeros((N_MELS, 1), dtype=np.float64)
    sum_c = np.zeros((33, 1), dtype=np.float64)
    sum_c2 = np.zeros((33, 1), dtype=np.float64)
    total_fr = 0

    with torch.no_grad():
        for fp in npz_files:
            nm = os.path.basename(fp)
            d = np.load(fp)
            r = d["real_int16"].astype(np.float32) / 32768.0
            v = d["vtl_int16"].astype(np.float32) / 32768.0
            m30 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
            L = min(len(r), len(v))
            r, v = r[:L], v[:L]

            rm = get_mel_spectrogram(torch.from_numpy(r).unsqueeze(0).to(device), h).squeeze(0).cpu().numpy()
            vm = get_mel_spectrogram(torch.from_numpy(v).unsqueeze(0).to(device), h).squeeze(0).cpu().numpy()
            rv_gt, vv_gt = pw_map[nm]
            n_fr = min(rm.shape[1], vm.shape[1], len(m30), len(rv_gt), len(vv_gt))
            if n_fr < 40:
                continue
            rm, vm = rm[:, :n_fr], vm[:, :n_fr]
            rv_gt, vv_gt = rv_gt[:n_fr], vv_gt[:n_fr]
            m30_t = m30[:n_fr].T
            pros = extract_f0_voicing_energy(r, n_fr)
            c33 = np.concatenate([m30_t, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)

            item = (rm.astype(np.float16), vm.astype(np.float16), c33.astype(np.float16), rv_gt, vv_gt)
            if fp == val_file:
                val_item, val_real_wav = item, r
            else:
                all_items.append(item)
                rm_t, vm_t = rm.astype(np.float64), vm.astype(np.float64)
                sum_rm += rm_t.sum(axis=1, keepdims=True)
                sum_rm2 += (rm_t ** 2).sum(axis=1, keepdims=True)
                sum_vm += vm_t.sum(axis=1, keepdims=True)
                sum_vm2 += (vm_t ** 2).sum(axis=1, keepdims=True)
                sum_c += c33.sum(axis=1, keepdims=True)
                sum_c2 += (c33 ** 2).sum(axis=1, keepdims=True)
                total_fr += n_fr

    bigvgan_model = bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    real_mean = (sum_rm / total_fr).astype(np.float32)
    real_std = np.maximum(np.sqrt(np.maximum(sum_rm2 / total_fr - real_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    vtl_mean = (sum_vm / total_fr).astype(np.float32)
    vtl_std = np.maximum(np.sqrt(np.maximum(sum_vm2 / total_fr - vtl_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    c33_mean = (sum_c / total_fr).astype(np.float32)
    c33_std = np.maximum(np.sqrt(np.maximum(sum_c2 / total_fr - c33_mean ** 2, 1e-6)), 1e-2).astype(np.float32)
    print(f"Mel100 on-hazirlik bitti: {len(all_items)} egitim + 1 val ({time.time() - t_prep:.1f} sn)", flush=True)

    # 3. Mel100ToVUVNet (hazir varsa yukle, yoksa egit)
    if args.vuv_ckpt and os.path.isfile(args.vuv_ckpt):
        vuv_judge = Mel100ToVUVNet(in_dim=N_MELS, dim=128).to(device)
        vck = torch.load(args.vuv_ckpt, map_location=device, weights_only=False)
        vuv_judge.load_state_dict(vck["model"] if "model" in vck else vck)
        vuv_judge.eval()
        for p in vuv_judge.parameters():
            p.requires_grad_(False)
        vuv_val_real_acc = float(vck.get("val_real_acc_pct", 90.13))
        vuv_val_avg_acc = float(vck.get("val_acc_pct", 94.46))
        print(f"Hazir Mel100ToVUVNet yuklendi: RealAcc={vuv_val_real_acc:.2f}% | Ort={vuv_val_avg_acc:.2f}%", flush=True)
    else:
        vuv_judge, vuv_val_real_acc, vuv_val_avg_acc = train_mel100_vuv_judge(
            all_items, val_item, device, use_cuda, amp_dtype, args.out_dir, epochs=30
        )

    # 4. Dondurulmus Whisper-Small Encoder
    whisper_enc = None
    M_100_80 = torch.from_numpy(build_mel100_to_mel80_matrix()).float().to(device)
    if args.w_whisp > 0.0:
        from transformers import WhisperModel
        w_full = WhisperModel.from_pretrained("openai/whisper-small", torch_dtype=amp_dtype)
        whisper_enc = w_full.encoder.to(device).eval()
        for p in whisper_enc.parameters():
            p.requires_grad_(False)
        del w_full
        print("Dondurulmus Whisper-Small Encoder yuklendi.", flush=True)

    # 5. FlowMelNet + Resume
    net_raw = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device)
    net_ema = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    net_ema.load_state_dict(net_raw.state_dict())

    start_ep = 0
    if args.resume_ckpt and os.path.isfile(args.resume_ckpt):
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        net_raw.load_state_dict(ck["model"])
        net_ema.load_state_dict(ck["model"])
        start_ep = int(ck.get("epochs_completed", 0))
        if "real_mean" in ck:
            real_mean, real_std = ck["real_mean"].astype(np.float32), ck["real_std"].astype(np.float32)
            vtl_mean, vtl_std = ck["vtl_mean"].astype(np.float32), ck["vtl_std"].astype(np.float32)
            c33_mean, c33_std = ck["c33_mean"].astype(np.float32), ck["c33_std"].astype(np.float32)
        print(f"Resume yuklendi! Baslangic Ep={start_ep} -> Hedef Ep={args.epochs}", flush=True)

    v_rm = val_item[0].astype(np.float32)
    v_vm = val_item[1].astype(np.float32)
    v_c33 = val_item[2].astype(np.float32)
    val_cond_np = np.concatenate([(v_vm - vtl_mean) / vtl_std, (v_c33 - c33_mean) / c33_std], axis=0)
    t_val_cond = torch.from_numpy(val_cond_np).unsqueeze(0).to(device)
    t_val_real_mel = torch.from_numpy(v_rm).unsqueeze(0).to(device)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)
    val_vtl_mel_l1 = float(F.l1_loss(torch.from_numpy(v_vm), torch.from_numpy(v_rm)).item())

    ds = FlowPerceptualDataset(all_items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=args.seg_frames)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    rem_epochs = max(1, args.epochs - start_ep)
    warmup_ep = 15 if start_ep > 0 else 20

    def lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(max(1, warmup_ep))
        prog = float(ep_idx - warmup_ep) / float(max(1, rem_epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    train_hist, val_epochs, val_mel_hist = [], [], []
    completed_ep = start_ep
    global_step = 0

    def save_ckpt(path: str, ep_num: int):
        torch.save({
            "model": net_ema.state_dict(),
            "real_mean": real_mean, "real_std": real_std,
            "vtl_mean": vtl_mean, "vtl_std": vtl_std,
            "c33_mean": c33_mean, "c33_std": c33_std,
            "epochs_completed": ep_num,
            "aux_weights": {"vuv": args.w_vuv, "grad": args.w_grad, "whisp": args.w_whisp},
        }, path)

    print(f"=== FAZ 2: Flow v2.2 Perceptual Egitimi (Ep {start_ep} -> {args.epochs}, cap={args.max_minutes} dk) ===", flush=True)
    for ep in range(start_ep + 1, args.epochs + 1):
        net_raw.train()
        ep_cfm, ep_vuv, ep_grad, ep_wh, steps = 0.0, 0.0, 0.0, 0.0, 0
        aux_ramp = min(1.0, max(0.0, float(ep - args.aux_start_ep) / float(max(1, args.aux_ramp_ep))))
        cur_wh_every = args.whisper_every_late if ep > args.whisper_late_ep else args.whisper_every

        for x1, cond, r_vuv in loader:
            x1 = x1.to(device)
            cond = cond.to(device)
            r_vuv = r_vuv.to(device)
            B = x1.shape[0]
            global_step += 1

            if args.p_uncond > 0.0:
                drop_mask = (torch.rand(B, 1, 1, device=device) < args.p_uncond).to(cond.dtype)
                cond_in = cond * (1.0 - drop_mask)
                cond_ok = (1.0 - drop_mask.view(B))
            else:
                cond_in = cond
                cond_ok = torch.ones(B, device=device)

            t = torch.sigmoid(torch.randn(B, device=device) * 0.8)
            t_view = t.view(B, 1, 1)
            x0 = torch.randn_like(x1)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_view) * x0 + t_view * x1
            u_t = x1 - (1.0 - SIGMA_MIN) * x0

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                v_pred = net_raw(x_t, t, cond_in)
                loss_cfm = F.mse_loss(v_pred, u_t) + 0.25 * F.l1_loss(v_pred, u_t)
                loss = loss_cfm
                l_vuv_val, l_grad_val, l_wh_val = 0.0, 0.0, 0.0

                if aux_ramp > 0.0:
                    w_t = torch.clamp((t - 0.35) / 0.65, 0.0, 1.0).pow(2) * cond_ok
                    w_sum = w_t.sum()
                    if w_sum > 1e-4:
                        x1_hat_norm = x_t + (1.0 - t_view) * v_pred
                        x1_hat_mel = x1_hat_norm * t_real_std + t_real_mean
                        x1_real_mel = x1 * t_real_std + t_real_mean

                        if args.w_grad > 0.0:
                            df_hat = x1_hat_mel[:, 1:, :] - x1_hat_mel[:, :-1, :]
                            df_real = x1_real_mel[:, 1:, :] - x1_real_mel[:, :-1, :]
                            dt_hat = x1_hat_mel[:, :, 1:] - x1_hat_mel[:, :, :-1]
                            dt_real = x1_real_mel[:, :, 1:] - x1_real_mel[:, :, :-1]
                            per_b_grad = (df_hat - df_real).abs().mean(dim=(1, 2)) + 0.5 * (dt_hat - dt_real).abs().mean(dim=(1, 2))
                            loss_grad = (per_b_grad * w_t).sum() / w_sum
                            loss = loss + (aux_ramp * args.w_grad) * loss_grad
                            l_grad_val = float(loss_grad.item())

                        if args.w_vuv > 0.0:
                            with torch.no_grad():
                                soft_tgt = torch.sigmoid(vuv_judge(x1_real_mel))
                                vuv_tgt = 0.5 * r_vuv + 0.5 * soft_tgt
                            vuv_logits = vuv_judge(x1_hat_mel)
                            per_b_vuv = F.binary_cross_entropy_with_logits(vuv_logits, vuv_tgt, reduction="none").mean(dim=1)
                            loss_vuv = (per_b_vuv * w_t).sum() / w_sum
                            loss = loss + (aux_ramp * args.w_vuv) * loss_vuv
                            l_vuv_val = float(loss_vuv.item())

                        if whisper_enc is not None and args.w_whisp > 0.0 and (global_step % cur_wh_every == 0):
                            valid_idx = torch.nonzero(w_t > 0.05, as_tuple=False).squeeze(-1)
                            if valid_idx.numel() > 0:
                                k = min(8, valid_idx.numel())
                                sel = valid_idx[torch.topk(w_t[valid_idx], k=k).indices]
                                wm_hat, t_enc = mel100_to_whisper_mel80_batch(x1_hat_mel[sel], M_100_80)
                                with torch.no_grad():
                                    wm_real, _ = mel100_to_whisper_mel80_batch(x1_real_mel[sel], M_100_80)
                                    h_real = whisper_enc(wm_real.to(amp_dtype)).last_hidden_state[:, :t_enc, :].float()
                                h_hat = whisper_enc(wm_hat.to(amp_dtype)).last_hidden_state[:, :t_enc, :].float()
                                cos_d = 1.0 - F.cosine_similarity(h_hat, h_real, dim=-1).mean(dim=1)
                                ws = w_t[sel]
                                loss_wh = (cos_d * ws).sum() / (ws.sum() + 1e-6)
                                loss = loss + (aux_ramp * args.w_whisp) * loss_wh
                                l_wh_val = float(loss_wh.item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf tespit edildi! Epoch {ep}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                opt.step()

            update_ema(net_ema, net_raw, decay=0.999 if ep > 30 else 0.98)
            ep_cfm += float(loss_cfm.item())
            ep_vuv += l_vuv_val
            ep_grad += l_grad_val
            ep_wh += l_wh_val
            steps += 1

        sched.step()
        completed_ep = ep
        train_hist.append(ep_cfm / max(1, steps))

        if ep == start_ep + 1 or ep % 50 == 0 or ep == args.epochs:
            net_ema.eval()
            with torch.no_grad():
                pred_n = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=1.0, sway_coef=args.sway_coef, seed=42)
                pred_mel = pred_n * t_real_std + t_real_mean
                vmel_l1 = float(F.l1_loss(pred_mel, t_val_real_mel).item())
                val_epochs.append(ep)
                val_mel_hist.append(vmel_l1)
            el_m = (time.time() - t0) / 60.0
            print(
                f"Ep {ep:4d}/{args.epochs} | CFM={ep_cfm/steps:.4f} | VUV={ep_vuv/steps:.3f} | "
                f"Grad={ep_grad/steps:.3f} | Wh={ep_wh/steps:.3f} (1/{cur_wh_every}) | "
                f"LR={sched.get_last_lr()[0]:.2e} | ValMel100={vmel_l1:.4f} | {el_m:.1f} dk",
                flush=True,
            )

        # Her 100 epochta Google Drive yedekleme
        if args.backup_every > 0 and ep % args.backup_every == 0 and ep < args.epochs:
            bk_path = os.path.join(args.out_dir, "flow_mel_gen_latest.pt")
            save_ckpt(bk_path, ep)
            if gd_client is not None:
                try:
                    gd_client.upload_file(bk_path, args.drive_backup_dir)
                    print(f"  [DRIVE YEDEK OK] Ep {ep} -> {args.drive_backup_dir}/flow_mel_gen_latest.pt", flush=True)
                except Exception as e:
                    print(f"  [UYARI] Ep {ep} Drive yedek hatasi: {e}", flush=True)

        if (time.time() - t0) / 60.0 >= args.max_minutes:
            print(f"Sure sinirina ulasildi ({args.max_minutes} dk), Ep {ep}'te temiz kapanis yapiliyor.", flush=True)
            break

    # 6. Final BigVGAN v2 sentezi (CFG 1.0 & 1.15)
    if whisper_enc is not None:
        whisper_enc = whisper_enc.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    bigvgan_model = bigvgan_model.to(device).eval()
    net_ema.eval()
    cfg_results = {}
    best_cfg, best_l1, best_wav = 1.0, 999.0, None
    with torch.no_grad():
        for cfg in (1.0, 1.15):
            pred_n = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=cfg, sway_coef=args.sway_coef, seed=42)
            pred_mel = pred_n * t_real_std + t_real_mean
            l1_v = float(F.l1_loss(pred_mel, t_val_real_mel).item())
            cfg_results[str(cfg)] = round(l1_v, 4)
            wav_g = bigvgan_model(pred_mel).squeeze().cpu().numpy().astype(np.float32)
            if l1_v < best_l1:
                best_l1, best_cfg, best_wav = l1_v, cfg, wav_g
        oracle_wav = bigvgan_model(t_val_real_mel).squeeze().cpu().numpy().astype(np.float32)

    L_min = min(len(val_real_wav), len(best_wav), len(oracle_wav))
    val_real_wav, best_wav, oracle_wav = val_real_wav[:L_min], best_wav[:L_min], oracle_wav[:L_min]

    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), val_real_wav)
    write_wav_24k(os.path.join(args.out_dir, "val_flow_bigvgan.wav"), best_wav)
    write_wav_24k(os.path.join(args.out_dir, "val_bigvgan_oracle.wav"), oracle_wav)

    with torch.no_grad():
        post_mel = get_mel_spectrogram(torch.from_numpy(best_wav).unsqueeze(0).to(device), h)
        real_mel_c = get_mel_spectrogram(torch.from_numpy(val_real_wav).unsqueeze(0).to(device), h)
        Tm = min(post_mel.shape[-1], real_mel_c.shape[-1])
        post_bv_l1 = float(F.l1_loss(post_mel[:, :, :Tm], real_mel_c[:, :, :Tm]).item())
        mrstft_v = mr_stft_loss(torch.from_numpy(best_wav).unsqueeze(0).to(device), torch.from_numpy(val_real_wav).unsqueeze(0).to(device))

    diag = full_acoustic_report(val_real_wav, best_wav)

    ckpt_path = os.path.join(args.out_dir, "flow_mel_gen.pt")
    save_ckpt(ckpt_path, completed_ep)
    ckpt_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)

    if gd_client is not None:
        try:
            gd_client.upload_file(ckpt_path, args.drive_backup_dir)
            print(f"[FINAL DRIVE MODEL OK] {args.drive_backup_dir}/flow_mel_gen.pt", flush=True)
        except Exception as e:
            print(f"[UYARI] Final Drive model yukleme hatasi: {e}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.suptitle(f"Adim 3 Flow v2.2 Perceptual (Ep {completed_ep}) — Mel100={best_l1:.4f} | MR-STFT={mrstft_v:.4f}", fontsize=12, fontweight="bold")
    axes[0].plot(range(start_ep + 1, start_ep + len(train_hist) + 1), train_hist, color="#2563eb", lw=1.6)
    axes[0].set_title("CFM Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[1].plot(val_epochs, val_mel_hist, marker="o", color="#10b981", lw=1.8)
    axes[1].set_title("Val 100-Band Mel L1")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "step3_flow_grafik.png"), dpi=140)
    plt.close()

    tr_now = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)")
    summary = {
        "version": "Flow Matching v2.2 Perceptual (Mel100ToVUVNet + Whisper-Small + Mel-Grad) + BigVGAN v2",
        "gpu": gpu_name,
        "params_m": round(sum(p.numel() for p in net_raw.parameters()) / 1e6, 2),
        "start_ep": start_ep,
        "epochs_completed": completed_ep,
        "aux_weights": {"w_vuv": args.w_vuv, "w_grad": args.w_grad, "w_whisp": args.w_whisp,
                        "whisper_every": args.whisper_every, "whisper_every_late": args.whisper_every_late,
                        "whisper_late_ep": args.whisper_late_ep},
        "vuv100_judge_val_real_acc_pct": round(vuv_val_real_acc, 2),
        "vuv100_judge_val_avg_acc_pct": round(vuv_val_avg_acc, 2),
        "val_clip": os.path.basename(val_file),
        "val_vtl_mel_l1": round(val_vtl_mel_l1, 4),
        "val_flow_mel_l1": round(best_l1, 4),
        "val_post_bigvgan_mel_l1": round(post_bv_l1, 4),
        "val_mrstft": round(mrstft_v, 4),
        "best_cfg": best_cfg,
        "cfg_mel_l1": cfg_results,
        "diag": diag,
        "ckpt_mb": ckpt_mb,
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "timestamp": tr_now,
    }
    with open(os.path.join(args.out_dir, "step3_flow_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("=== FLOW v2.2 PERCEPTUAL TAMAMLANDI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
