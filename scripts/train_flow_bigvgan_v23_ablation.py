#!/usr/bin/env python3
"""
Seslab Adim 3 (v2.3 A/B Deneyi): Whisper'siz 3x Hizli Flow + Matematiksel Ritim & d4c Harmoniklik
Iki temiz deney modu (--mode):
  1) math_only:     CFM (1.0) + Mel-Gradient (0.06) + Cift Olcekli Zarf Modulasyonu STFT (0.08)
  2) math_plus_d4c: Yukaridakiler + pyworld d4c Bant Bazli Harmoniklik Hakemi Mel100ToHarmonicityNet (0.06)
Whisper egitim icinde YOK -> ~3x hizli (~750-850 epoch / 26 dk L4); final CER/WER yine bagimsiz whisper-medium ile olculur.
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


class DualScaleModulationLoss(nn.Module):
    """
    Zaman-cozunurluklu cift olcekli Zarf Modulasyonu (Temporal STFT over Mel100):
    - Kisa pencere (32 kare ~0.34 sn, hop 8): tekil hece atak-tepe-sonum & unsuz gecisleri
    - Orta pencere (64 kare ~0.68 sn, hop 16): kelime ici vurgu ve ritim akisi
    DC (0 Hz) haric log-genlik L1 farki; %100 saf matematik, sifir sinir agi gurultusu.
    """
    def __init__(self, max_mod_hz: float = 0.0, mel_sr: float = float(SR) / float(HOP_LENGTH)):
        super().__init__()
        self.max_mod_hz = float(max_mod_hz)
        self.mel_sr = float(mel_sr)
        self.register_buffer("w32", torch.hann_window(32), persistent=False)
        self.register_buffer("w64", torch.hann_window(64), persistent=False)

    def _one_scale(self, pred_mel: torch.Tensor, real_mel: torch.Tensor, n_fft: int, hop: int, win: torch.Tensor) -> torch.Tensor:
        # pred_mel, real_mel: [B, 100, T] -> per-sample scalar [B]
        B, C, T = pred_mel.shape
        xp = pred_mel.float().reshape(B * C, T)
        xr = real_mel.float().reshape(B * C, T)
        sp = torch.stft(xp, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        sr = torch.stft(xr, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        # DC bini (0 Hz) haric; max_mod_hz > 0 ise yalnizca insan konusma ritmi bandi (orn. 2-20 Hz)
        if self.max_mod_hz > 0.0:
            k_max = max(2, min(n_fft // 2, int(round(self.max_mod_hz * n_fft / self.mel_sr))))
            mp = torch.log(sp[:, 1:k_max + 1, :].abs() + 1e-4)
            mr = torch.log(sr[:, 1:k_max + 1, :].abs() + 1e-4)
        else:
            mp = torch.log(sp[:, 1:, :].abs() + 1e-4)
            mr = torch.log(sr[:, 1:, :].abs() + 1e-4)
        diff = (mp - mr).abs().reshape(B, C, -1).mean(dim=(1, 2))
        return diff

    def forward(self, pred_mel: torch.Tensor, real_mel: torch.Tensor) -> torch.Tensor:
        l32 = self._one_scale(pred_mel, real_mel, 32, 8, self.w32)
        l64 = self._one_scale(pred_mel, real_mel, 64, 16, self.w64)
        return 0.5 * (l32 + l64)


class SEConvBlock(nn.Module):
    """Dilated Residual Conv1d + Squeeze-and-Excitation kanal dikkati."""
    def __init__(self, dim: int, dilation: int, dropout: float = 0.08):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, dim)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, dim)
        self.drop = nn.Dropout(dropout)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim, dim // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(dim // 4, dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = F.gelu(self.gn2(self.conv2(h)))
        h = h * self.se(h)
        return x + h


class Mel100ToHarmonicityNet(nn.Module):
    """
    Yuksek Dogruluklu 100-Bant BigVGAN Mel -> 5 Kanalli Bant Bazli Harmoniklik Hakemi:
      - Dahili Mel normalizasyonu + frekans-ekseni turevi (harmonik tarak keskinligi) + zaman turevi (300 ch)
      - 6 bloklu derin SE-Dilated ResNet (dim=256, d=1,2,4,8,1,2)
      - 2 katmanli Pre-Norm Transformer Encoder (cift yonlu tum-klip baglami, eval() modunda %100 turevlenebilir)
      - Cikti: ch 0..3 = 4 bant harmoniklik (0-1k, 1-2.5k, 2.5-5k, 5-8k Hz), ch 4 = voiced (0/1)
    """
    def __init__(self, in_dim: int = N_MELS, dim: int = 256, out_dim: int = 5):
        super().__init__()
        self.register_buffer("mel_mean", torch.zeros(1, in_dim, 1))
        self.register_buffer("mel_std", torch.ones(1, in_dim, 1))
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_dim * 3, dim, kernel_size=5, padding=2),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            SEConvBlock(dim, dilation=d, dropout=0.08)
            for d in (1, 2, 4, 8, 1, 2)
        ])
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=8, dim_feedforward=dim * 4,
            dropout=0.08, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_norm = nn.GroupNorm(8, dim)
        self.head = nn.Sequential(
            nn.Conv1d(dim, dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(dim // 2, out_dim, kernel_size=1),
        )

    def set_norm(self, mean_np: np.ndarray, std_np: np.ndarray):
        self.mel_mean.copy_(torch.from_numpy(mean_np.astype(np.float32)).view(1, -1, 1))
        self.mel_std.copy_(torch.from_numpy(std_np.astype(np.float32)).view(1, -1, 1))

    def forward_logits(self, mel100: torch.Tensor) -> torch.Tensor:
        x = (mel100 - self.mel_mean) / self.mel_std
        # Frekans-ekseni turevi (harmonik tarak vs duz gurultu ayirimi)
        df = F.pad(x[:, 1:, :] - x[:, :-1, :], (0, 0, 0, 1))
        # Zaman-ekseni turevi (atak, patlamali ve surtunmeli gecisler)
        dt = F.pad(x[:, :, 1:] - x[:, :, :-1], (0, 1))
        feat = torch.cat([x, df, dt], dim=1)  # [B, 300, T]
        h = self.in_proj(feat)
        for blk in self.blocks:
            h = blk(h)
        # Transformer baglami [B, T, D]
        ht = self.transformer(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.out_norm(h + ht))
        return self.head(h)  # [B, 5, T] ham logit

    def forward(self, mel100: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(mel100))


def _pyworld_d4c_worker(fp: str):
    """pyworld dio + stonemask + d4c ile 5 kanalli bant bazli harmoniklik [5, T_bv] cikarir."""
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

    # 16 kHz FFT=1024 -> 513 bin (0..8000 Hz), 4 algisal bant dilimi
    # bin = f / 8000 * 512
    b_slices = [(1, 64), (64, 160), (160, 320), (320, 513)]

    def extract_5ch(w16, apply_rms_gate: bool):
        x64 = w16[:n_w * HOP_W].astype(np.float64)
        _f0, t_ax = pw.dio(x64, SR_W, f0_floor=60.0, f0_ceil=260.0, frame_period=10.0)
        f0 = pw.stonemask(x64, _f0, t_ax, SR_W)
        ap = pw.d4c(x64, f0, t_ax, SR_W)  # [T_pw, 513] in [0, 1]
        if len(f0) >= n_w:
            f0, ap = f0[:n_w], ap[:n_w]
        else:
            p = n_w - len(f0)
            f0 = np.pad(f0, (0, p), mode="edge")
            ap = np.pad(ap, ((0, p), (0, 0)), mode="edge")
        voiced = ((f0 >= 60.0) & (f0 <= 260.0)).astype(np.float32)
        if apply_rms_gate:
            pad = HOP_W
            xp = np.pad(w16[:n_w * HOP_W], (pad, pad + 320), mode="reflect")
            idx = np.arange(n_w)[:, None] * HOP_W + np.arange(320)[None, :]
            rms = np.sqrt(np.mean(xp[idx] ** 2, axis=1) + 1e-10)
            voiced = voiced * (rms >= 0.008).astype(np.float32)

        # Harmoniklik = (1 - aperiodicity) * voiced (sessiz karelerde 0)
        harm_4 = np.empty((4, n_w), dtype=np.float32)
        for bi, (lo, hi) in enumerate(b_slices):
            h_b = np.clip(1.0 - np.mean(ap[:, lo:hi], axis=1), 0.0, 1.0).astype(np.float32)
            harm_4[bi] = h_b * voiced
        feat_w = np.vstack([harm_4, voiced[None, :]])  # [5, n_w]

        x_old = np.linspace(0.0, 1.0, n_w)
        x_new = np.linspace(0.0, 1.0, n_bv)
        feat_bv = np.empty((5, n_bv), dtype=np.float32)
        for c in range(5):
            feat_bv[c] = np.interp(x_new, x_old, feat_w[c])
        feat_bv[4] = (feat_bv[4] >= 0.5).astype(np.float32)
        return feat_bv.astype(np.float16)

    return os.path.basename(fp), extract_5ch(r16, True), extract_5ch(v16, False)


class Harm100Dataset(Dataset):
    def __init__(self, items, seg_frames=256):
        self.items = items
        self.seg_frames = seg_frames

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        rm, vm, _, r_h5, v_h5 = self.items[idx % len(self.items)]
        use_vtl = (idx % 2 == 1)
        mel = (vm if use_vtl else rm).astype(np.float32)
        h5 = (v_h5 if use_vtl else r_h5).astype(np.float32)
        T = mel.shape[1]
        if T <= self.seg_frames:
            p = self.seg_frames - T
            mel = np.pad(mel, ((0, 0), (0, p)), mode="edge")
            h5 = np.pad(h5, ((0, 0), (0, p)), mode="constant")
        else:
            st = random.randint(0, T - self.seg_frames)
            mel = mel[:, st:st + self.seg_frames]
            h5 = h5[:, st:st + self.seg_frames]
        return torch.from_numpy(mel), torch.from_numpy(h5)


class FlowAblationDataset(Dataset):
    def __init__(self, items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=256, has_d4c=False):
        self.items = items
        self.real_mean, self.real_std = real_mean, real_std
        self.vtl_mean, self.vtl_std = vtl_mean, vtl_std
        self.c33_mean, self.c33_std = c33_mean, c33_std
        self.seg_frames = seg_frames
        self.has_d4c = has_d4c

    def __len__(self):
        return len(self.items) * 2

    def __getitem__(self, idx):
        it = self.items[idx % len(self.items)]
        rm, vm, c33 = it[0], it[1], it[2]
        r_h5 = it[3] if self.has_d4c else None
        T = rm.shape[1]
        if T <= self.seg_frames:
            p = self.seg_frames - T
            rm = np.pad(rm, ((0, 0), (0, p)), mode="edge")
            vm = np.pad(vm, ((0, 0), (0, p)), mode="edge")
            c33 = np.pad(c33, ((0, 0), (0, p)), mode="edge")
            if self.has_d4c:
                r_h5 = np.pad(r_h5, ((0, 0), (0, p)), mode="constant")
        else:
            st = random.randint(0, T - self.seg_frames)
            rm = rm[:, st:st + self.seg_frames]
            vm = vm[:, st:st + self.seg_frames]
            c33 = c33[:, st:st + self.seg_frames]
            if self.has_d4c:
                r_h5 = r_h5[:, st:st + self.seg_frames]
        x1 = (rm.astype(np.float32) - self.real_mean) / self.real_std
        vm_n = (vm.astype(np.float32) - self.vtl_mean) / self.vtl_std
        c33_n = (c33.astype(np.float32) - self.c33_mean) / self.c33_std
        cond = np.concatenate([vm_n, c33_n], axis=0)
        h5_t = torch.from_numpy(r_h5.astype(np.float32)) if self.has_d4c else torch.zeros(1)
        return torch.from_numpy(x1), torch.from_numpy(cond), h5_t


def train_harmonicity_judge(all_items, val_item, real_mean, real_std, device, use_cuda, amp_dtype, out_dir, epochs=100):
    t0 = time.time()
    # 20 gorulmemis kliplik gercek genelleme dogrulama seti (19 sabit ayrik klip + val_item)
    n_hold = min(19, max(5, len(all_items) // 30))
    rng = random.Random(1234)
    idxs = list(range(len(all_items)))
    rng.shuffle(idxs)
    hold_set = set(idxs[:n_hold])
    j_train = [all_items[i] for i in range(len(all_items)) if i not in hold_set]
    j_val = [all_items[i] for i in range(len(all_items)) if i in hold_set] + [val_item]

    judge = Mel100ToHarmonicityNet(in_dim=N_MELS, dim=256, out_dim=5).to(device)
    judge.set_norm(real_mean, real_std)
    judge_ema = Mel100ToHarmonicityNet(in_dim=N_MELS, dim=256, out_dim=5).to(device).eval()
    judge_ema.load_state_dict(judge.state_dict())
    n_params_m = sum(p.numel() for p in judge.parameters()) / 1e6
    print(
        f"=== FAZ 1: Yuksek Dogruluklu Mel100ToHarmonicityNet ({n_params_m:.2f}M param, "
        f"{len(j_train)} egitim / {len(j_val)} gorulmemis val klip, {epochs} ep) ===",
        flush=True,
    )

    ds_h = Harm100Dataset(j_train, seg_frames=256)
    ld_h = DataLoader(ds_h, batch_size=64, shuffle=True, drop_last=True, num_workers=0)
    opt = torch.optim.AdamW(judge.parameters(), lr=1.0e-3, weight_decay=2e-4)
    warmup = 5
    def j_lr(e):
        if e < warmup:
            return float(e + 1) / float(warmup)
        p = float(e - warmup) / float(max(1, epochs - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, j_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    def eval_judge(model):
        model.eval()
        band_abs = np.zeros(4, dtype=np.float64)
        band_n = 0
        all_p4, all_t4 = [], []
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for it in j_val:
                vm = torch.from_numpy(it[0].astype(np.float32)).unsqueeze(0).to(device)
                th5 = it[3].astype(np.float32)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    pr = model(vm)[0].float().cpu().numpy()
                band_abs += np.abs(pr[:4] - th5[:4]).sum(axis=1)
                band_n += th5.shape[1]
                all_p4.append(pr[:4].reshape(-1))
                all_t4.append(th5[:4].reshape(-1))
                pv = (pr[4] >= 0.5)
                tv = (th5[4] >= 0.5)
                tp += int(np.sum(pv & tv))
                fp += int(np.sum(pv & (~tv)))
                fn += int(np.sum((~pv) & tv))
                tn += int(np.sum((~pv) & (~tv)))
        band_mae = (band_abs / max(1, band_n)).tolist()
        mean_mae = float(np.mean(band_mae))
        p_cat = np.concatenate(all_p4)
        t_cat = np.concatenate(all_t4)
        corr = float(np.corrcoef(p_cat, t_cat)[0, 1]) if np.std(p_cat) > 1e-6 else 0.0
        v_acc = 100.0 * (tp + tn) / max(1, tp + tn + fp + fn)
        v_f1 = 100.0 * (2 * tp) / max(1, 2 * tp + fp + fn)
        return mean_mae, band_mae, corr, v_acc, v_f1

    best_mae, best_metrics, best_state = 999.0, {}, None
    for ep in range(1, epochs + 1):
        judge.train()
        for mel, h5 in ld_h:
            mel, h5 = mel.to(device), h5.to(device)
            # Hafif Mel gurultu artirimi (Flow'un urettigi hafif kusurlu Mel'lere dayaniklilik)
            if random.random() < 0.30:
                mel = mel + torch.randn_like(mel) * 0.05
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                logits = judge.forward_logits(mel)
                pred_h4 = torch.sigmoid(logits[:, :4, :])
                tgt_h4 = h5[:, :4, :]
                l_band = F.l1_loss(pred_h4, tgt_h4) + 0.5 * F.smooth_l1_loss(pred_h4, tgt_h4, beta=0.05)
                l_dt = F.l1_loss(pred_h4[:, :, 1:] - pred_h4[:, :, :-1], tgt_h4[:, :, 1:] - tgt_h4[:, :, :-1])
                l_vuv = F.binary_cross_entropy_with_logits(logits[:, 4, :], h5[:, 4, :])
                loss = l_band + 0.25 * l_dt + 0.35 * l_vuv
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
                opt.step()
            update_ema(judge_ema, judge, decay=0.992 if ep > 10 else 0.95)
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            mae, b_mae, corr, v_acc, v_f1 = eval_judge(judge_ema)
            if mae < best_mae:
                best_mae = mae
                best_metrics = {
                    "val_harm_mae": round(mae, 4),
                    "val_band_mae": {
                        "0_1k": round(b_mae[0], 4),
                        "1_2p5k": round(b_mae[1], 4),
                        "2p5_5k": round(b_mae[2], 4),
                        "5_8k": round(b_mae[3], 4),
                    },
                    "val_harm_corr": round(corr, 4),
                    "val_real_vuv_acc_pct": round(v_acc, 2),
                    "val_real_vuv_f1_pct": round(v_f1, 2),
                    "val_clips": len(j_val),
                    "best_ep": ep,
                }
                best_state = {k: v.detach().cpu().clone() for k, v in judge_ema.state_dict().items()}
            if ep % 10 == 0 or ep == epochs:
                print(
                    f"  Harm100 Ep {ep:3d}/{epochs} | 20-Klip MAE={mae:.4f} (r={corr:.4f}) | "
                    f"Bantlar=[{b_mae[0]:.3f},{b_mae[1]:.3f},{b_mae[2]:.3f},{b_mae[3]:.3f}] | "
                    f"VUV Acc={v_acc:.2f}% F1={v_f1:.2f}%",
                    flush=True,
                )

    judge_ema.load_state_dict(best_state)
    judge_ema.eval()
    for p in judge_ema.parameters():
        p.requires_grad_(False)
    torch.save({"model": best_state, **best_metrics}, os.path.join(out_dir, "mel100_harm_judge.pt"))
    print(
        f"Yuksek Dogruluklu Mel100ToHarmonicityNet hazir! ({time.time() - t0:.1f} sn) | "
        f"MAE={best_metrics['val_harm_mae']:.4f} | r={best_metrics['val_harm_corr']:.4f} | "
        f"VUV={best_metrics['val_real_vuv_acc_pct']:.2f}% (F1={best_metrics['val_real_vuv_f1_pct']:.2f}%) | "
        f"Bantlar={best_metrics['val_band_mae']}",
        flush=True,
    )
    return judge_ema, best_metrics


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["math_only", "math_plus_d4c"], required=True)
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--data-dir", default="/content/data_v23")
    parser.add_argument("--out-dir", default="/content/out_v23")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seg-frames", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--p-uncond", type=float, default=0.10)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--sway-coef", type=float, default=-0.5)
    parser.add_argument("--w-grad", type=float, default=0.06)
    parser.add_argument("--w-mod", type=float, default=0.08)
    parser.add_argument("--w-harm", type=float, default=0.06)
    parser.add_argument("--mod-max-hz", type=float, default=0.0)
    parser.add_argument("--no-time-grad", action="store_true")
    parser.add_argument("--aux-start-ep", type=int, default=40)
    parser.add_argument("--aux-ramp-ep", type=int, default=80)
    parser.add_argument("--max-minutes", type=float, default=26.0)
    parser.add_argument("--resume-ckpt", default="")
    parser.add_argument("--resume-harm-ckpt", default="")
    parser.add_argument("--d4c-pcgrad", action="store_true")
    parser.add_argument("--d4c-conf-tau", type=float, default=0.06)
    parser.add_argument("--drive-backup-folder", default="")
    parser.add_argument("--backup-every-ep", type=int, default=200)
    args = parser.parse_args()

    use_d4c = (args.mode == "math_plus_d4c")
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Mode: {args.mode} | GPU: {gpu_name} | w_grad={args.w_grad} | w_mod={args.w_mod} | w_harm={args.w_harm if use_d4c else 0.0}", flush=True)

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    val_candidates = [f for f in npz_files if os.path.basename(f) == "clip_c4_1064.npz"]
    val_file = val_candidates[0] if val_candidates else npz_files[-1]

    d4c_map = {}
    if use_d4c:
        t_d4c = time.time()
        n_workers = min(8, os.cpu_count() or 4)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for nm, rh5, vh5 in ex.map(_pyworld_d4c_worker, npz_files):
                d4c_map[nm] = (rh5, vh5)
        print(f"pyworld d4c 5-kanal harmoniklik cikarildi: {len(d4c_map)} klip ({time.time() - t_d4c:.1f} sn)", flush=True)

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
            n_fr = min(rm.shape[1], vm.shape[1], len(m30))
            if use_d4c:
                rh5, vh5 = d4c_map[nm]
                n_fr = min(n_fr, rh5.shape[1], vh5.shape[1])
            if n_fr < 40:
                continue
            rm, vm = rm[:, :n_fr], vm[:, :n_fr]
            m30_t = m30[:n_fr].T
            pros = extract_f0_voicing_energy(r, n_fr)
            c33 = np.concatenate([m30_t, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)

            if use_d4c:
                item = (rm.astype(np.float16), vm.astype(np.float16), c33.astype(np.float16), rh5[:, :n_fr], vh5[:, :n_fr])
            else:
                item = (rm.astype(np.float16), vm.astype(np.float16), c33.astype(np.float16))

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

    harm_judge, harm_metrics = None, None
    if use_d4c:
        if args.resume_harm_ckpt and os.path.isfile(args.resume_harm_ckpt):
            hck = torch.load(args.resume_harm_ckpt, map_location=device, weights_only=False)
            harm_judge = Mel100ToHarmonicityNet(in_dim=N_MELS, dim=256, out_dim=5).to(device)
            harm_judge.load_state_dict(hck["model"])
            harm_judge.eval()
            for p in harm_judge.parameters():
                p.requires_grad_(False)
            harm_metrics = {k: v for k, v in hck.items() if k != "model"}
            torch.save(hck, os.path.join(args.out_dir, "mel100_harm_judge.pt"))
            print(
                f"Hazir Harmoniklik Hakemi yuklendi: {args.resume_harm_ckpt} | "
                f"MAE={harm_metrics.get('val_harm_mae')} | VUV={harm_metrics.get('val_real_vuv_acc_pct')}%",
                flush=True,
            )
        else:
            harm_judge, harm_metrics = train_harmonicity_judge(
                all_items, val_item, real_mean, real_std, device, use_cuda, amp_dtype, args.out_dir, epochs=100
            )

    mod_loss_fn = DualScaleModulationLoss(max_mod_hz=args.mod_max_hz).to(device)

    v_rm = val_item[0].astype(np.float32)
    v_vm = val_item[1].astype(np.float32)
    v_c33 = val_item[2].astype(np.float32)
    val_cond_np = np.concatenate([(v_vm - vtl_mean) / vtl_std, (v_c33 - c33_mean) / c33_std], axis=0)
    t_val_cond = torch.from_numpy(val_cond_np).unsqueeze(0).to(device)
    t_val_real_mel = torch.from_numpy(v_rm).unsqueeze(0).to(device)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)
    val_vtl_mel_l1 = float(F.l1_loss(torch.from_numpy(v_vm), torch.from_numpy(v_rm)).item())

    ds = FlowAblationDataset(all_items, real_mean, real_std, vtl_mean, vtl_std, c33_mean, c33_std, seg_frames=args.seg_frames, has_d4c=use_d4c)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    net_raw = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device)
    net_ema = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    start_ep = 0
    if args.resume_ckpt and os.path.isfile(args.resume_ckpt):
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        net_raw.load_state_dict(ck["model"])
        net_ema.load_state_dict(ck["model"])
        start_ep = int(ck.get("epochs_completed", 0))
        print(f"Resume yuklendi: {args.resume_ckpt} (Ep {start_ep} -> {args.epochs})", flush=True)
    else:
        net_ema.load_state_dict(net_raw.state_dict())

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    warmup_ep = 20

    def lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(max(1, warmup_ep))
        prog = float(ep_idx - warmup_ep) / float(max(1, args.epochs - warmup_ep))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    for _ in range(start_ep):
        sched.step()
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    train_hist, val_epochs, val_mel_hist = [], [], []
    completed_ep = start_ep

    t_flow0 = time.time()
    print(f"=== FAZ 2: Flow v2.3 ({args.mode}) Egitim (Ep {start_ep + 1}..{args.epochs}, cap={args.max_minutes} dk) ===", flush=True)
    pcgrad_conflicts_total, pcgrad_steps_total = 0, 0
    for ep in range(start_ep + 1, args.epochs + 1):
        net_raw.train()
        ep_cfm, ep_grad, ep_mod, ep_harm, steps = 0.0, 0.0, 0.0, 0.0, 0
        ep_pcg_conf, ep_pcg_tot = 0, 0
        aux_ramp = min(1.0, max(0.0, float(ep - args.aux_start_ep) / float(max(1, args.aux_ramp_ep))))

        for x1, cond, r_h5 in loader:
            x1 = x1.to(device)
            cond = cond.to(device)
            if use_d4c:
                r_h5 = r_h5.to(device)
            B = x1.shape[0]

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
                lg_v, lm_v, lh_v = 0.0, 0.0, 0.0

                if aux_ramp > 0.0:
                    w_t = torch.clamp((t - 0.35) / 0.65, 0.0, 1.0).pow(2) * cond_ok
                    w_sum = w_t.sum()
                    if w_sum > 1e-4:
                        x1_hat_norm = x_t + (1.0 - t_view) * v_pred
                        x1_hat_mel = x1_hat_norm * t_real_std + t_real_mean
                        x1_real_mel = x1 * t_real_std + t_real_mean

                        if args.w_grad > 0.0:
                            df_h = x1_hat_mel[:, 1:, :] - x1_hat_mel[:, :-1, :]
                            df_r = x1_real_mel[:, 1:, :] - x1_real_mel[:, :-1, :]
                            if args.no_time_grad:
                                pb_g = (df_h - df_r).abs().mean(dim=(1, 2))
                            else:
                                dt_h = x1_hat_mel[:, :, 1:] - x1_hat_mel[:, :, :-1]
                                dt_r = x1_real_mel[:, :, 1:] - x1_real_mel[:, :, :-1]
                                pb_g = (df_h - df_r).abs().mean(dim=(1, 2)) + 0.5 * (dt_h - dt_r).abs().mean(dim=(1, 2))
                            l_g = (pb_g * w_t).sum() / w_sum
                            loss = loss + (aux_ramp * args.w_grad) * l_g
                            lg_v = float(l_g.item())

                        if args.w_mod > 0.0:
                            pb_m = mod_loss_fn(x1_hat_mel, x1_real_mel)
                            l_m = (pb_m * w_t).sum() / w_sum
                            loss = loss + (aux_ramp * args.w_mod) * l_m
                            lm_v = float(l_m.item())

                        loss_harm_eff = None
                        if use_d4c and harm_judge is not None and args.w_harm > 0.0:
                            with torch.no_grad():
                                soft_h = harm_judge(x1_real_mel)
                            pr_h = harm_judge(x1_hat_mel)
                            if args.d4c_pcgrad:
                                # Madde 1: Gercek-Mel oz-tutarlilik guven maskesi w_conf = exp(-|soft_h - r_h5| / tau)
                                err_real = (soft_h - r_h5).abs().mean(dim=1)  # [B, T]
                                w_conf = torch.exp(-err_real / max(1e-4, args.d4c_conf_tau))
                                frame_err = (pr_h - r_h5).abs().mean(dim=1)   # [B, T]
                                pb_h = (frame_err * w_conf).sum(dim=1) / w_conf.sum(dim=1).clamp_min(1e-4)
                                l_h = (pb_h * w_t).sum() / w_sum
                                loss_harm_eff = (aux_ramp * args.w_harm) * l_h
                                lh_v = float(l_h.item())
                            else:
                                tgt_h = 0.5 * r_h5 + 0.5 * soft_h
                                pb_h = (pr_h - tgt_h).abs().mean(dim=(1, 2))
                                l_h = (pb_h * w_t).sum() / w_sum
                                loss = loss + (aux_ramp * args.w_harm) * l_h
                                lh_v = float(l_h.item())

            if not torch.isfinite(loss) or (args.d4c_pcgrad and "loss_harm_eff" in locals() and loss_harm_eff is not None and not torch.isfinite(loss_harm_eff)):
                raise RuntimeError(f"NaN/Inf tespit edildi! Epoch {ep}")

            use_pcg_now = (args.d4c_pcgrad and aux_ramp > 0.0 and "loss_harm_eff" in locals() and loss_harm_eff is not None)
            opt.zero_grad(set_to_none=True)
            if use_pcg_now:
                # Madde 3: PCGrad — hakem gradyani ana (CFM+Grad+Mod) gradyaniyla celisiyorsa celisen bileseni kes
                params = [p for p in net_raw.parameters() if p.requires_grad]
                if scaler.is_enabled():
                    scaler.scale(loss_harm_eff).backward(retain_graph=True)
                else:
                    loss_harm_eff.backward(retain_graph=True)
                g_harm = [p.grad.detach().clone() if p.grad is not None else None for p in params]
                opt.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                dot = torch.zeros((), device=device, dtype=torch.float32)
                norm_b2 = torch.zeros((), device=device, dtype=torch.float32)
                for p, gh in zip(params, g_harm):
                    if p.grad is not None and gh is not None:
                        gb32 = p.grad.float()
                        gh32 = gh.float()
                        dot += (gh32 * gb32).sum()
                        norm_b2 += (gb32 * gb32).sum()
                ep_pcg_tot += 1
                pcgrad_steps_total += 1
                if dot.item() < 0.0 and norm_b2.item() > 1e-12:
                    ep_pcg_conf += 1
                    pcgrad_conflicts_total += 1
                    coeff = (dot / (norm_b2 + 1e-12)).item()
                    for p, gh in zip(params, g_harm):
                        if p.grad is not None and gh is not None:
                            p.grad.add_(gh - coeff * p.grad)
                else:
                    for p, gh in zip(params, g_harm):
                        if p.grad is not None and gh is not None:
                            p.grad.add_(gh)
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                    opt.step()
            elif scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
                opt.step()
            loss_harm_eff = None

            update_ema(net_ema, net_raw, decay=0.999 if ep > 30 else 0.98)
            ep_cfm += float(loss_cfm.item())
            ep_grad += lg_v
            ep_mod += lm_v
            ep_harm += lh_v
            steps += 1

        sched.step()
        completed_ep = ep
        train_hist.append(ep_cfm / max(1, steps))

        if ep == 1 or ep % 100 == 0 or ep == args.epochs:
            net_ema.eval()
            with torch.no_grad():
                pred_n = sample_ode_midpoint(net_ema, t_val_cond, steps=args.ode_steps, cfg_scale=1.0, sway_coef=args.sway_coef, seed=42)
                pred_mel = pred_n * t_real_std + t_real_mean
                vmel_l1 = float(F.l1_loss(pred_mel, t_val_real_mel).item())
                val_epochs.append(ep)
                val_mel_hist.append(vmel_l1)
            el_m = (time.time() - t0) / 60.0
            print(
                f"Ep {ep:4d}/{args.epochs} | CFM={ep_cfm/steps:.4f} | Grad={ep_grad/steps:.3f} | "
                f"Mod={ep_mod/steps:.3f} | Harm={ep_harm/steps:.3f} | ramp={aux_ramp:.2f} | "
                f"ValMel100={vmel_l1:.4f} | PCGradConf={100.0*ep_pcg_conf/max(1,ep_pcg_tot):.0f}% | {el_m:.1f} dk",
                flush=True,
            )

        if args.drive_backup_folder and args.backup_every_ep > 0 and (ep % args.backup_every_ep == 0) and ep < args.epochs:
            try:
                tmp_ck = os.path.join(args.out_dir, "flow_mel_gen.pt")
                torch.save({
                    "model": net_ema.state_dict(),
                    "real_mean": real_mean, "real_std": real_std,
                    "vtl_mean": vtl_mean, "vtl_std": vtl_std,
                    "c33_mean": c33_mean, "c33_std": c33_std,
                    "epochs_completed": ep,
                    "mode": args.mode,
                }, tmp_ck)
                from gdrive_sync import GDriveClient
                GDriveClient().upload_file(tmp_ck, f"Projeler/Seslab/models/{args.drive_backup_folder}")
                print(f"  [DRIVE YEDEK OK] Ep {ep} -> {args.drive_backup_folder}/flow_mel_gen.pt", flush=True)
            except Exception as be:
                print(f"  [DRIVE YEDEK UYARI] Ep {ep}: {be}", flush=True)

        if (time.time() - t_flow0) / 60.0 >= args.max_minutes:
            print(f"Sure sinirina ulasildi ({args.max_minutes} dk), Ep {ep}'te temiz kapanis yapiliyor.", flush=True)
            break

    # Final BigVGAN v2 sentezi (CFG 1.0 & 1.15)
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
    torch.save({
        "model": net_ema.state_dict(),
        "real_mean": real_mean, "real_std": real_std,
        "vtl_mean": vtl_mean, "vtl_std": vtl_std,
        "c33_mean": c33_mean, "c33_std": c33_std,
        "epochs_completed": completed_ep,
        "best_cfg": best_cfg,
        "mode": args.mode,
    }, ckpt_path)
    ckpt_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.suptitle(f"Flow v2.3 [{args.mode}] (Ep {completed_ep}) — Mel100={best_l1:.4f} | MR-STFT={mrstft_v:.4f}", fontsize=12, fontweight="bold")
    axes[0].plot(range(1, len(train_hist) + 1), train_hist, color="#2563eb", lw=1.6)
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
        "version": f"Flow Matching v2.3 [{args.mode}] + BigVGAN v2",
        "mode": args.mode,
        "gpu": gpu_name,
        "params_m": round(sum(p.numel() for p in net_raw.parameters()) / 1e6, 2),
        "epochs_completed": completed_ep,
        "aux_weights": {"w_grad": args.w_grad, "w_mod": args.w_mod, "w_harm": args.w_harm if use_d4c else 0.0},
        "d4c_pcgrad_enabled": bool(args.d4c_pcgrad),
        "d4c_conf_tau": args.d4c_conf_tau if args.d4c_pcgrad else None,
        "pcgrad_conflict_rate_pct": round(100.0 * pcgrad_conflicts_total / max(1, pcgrad_steps_total), 1) if args.d4c_pcgrad else None,
        "harm_judge_val_mae": harm_metrics["val_harm_mae"] if harm_metrics is not None else None,
        "harm_judge_val_vuv_acc_pct": harm_metrics["val_real_vuv_acc_pct"] if harm_metrics is not None else None,
        "harm_judge_metrics": harm_metrics,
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
    print(f"=== FLOW v2.3 [{args.mode}] TAMAMLANDI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
