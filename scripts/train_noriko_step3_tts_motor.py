#!/usr/bin/env python3
"""
Seslab Faz 3.2: Noriko 20h IPA Fonem -> 30-Motor TTS Beyni (Matcha-TTS: MAS + Flow-Matching)
- Veri: Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz/
        (noriko_20h_ipa_transcripts.json + 14 egitim shard + val, 400.909 Hz motor30 -> 100 Hz kayipsiz egitim)
- Mimari:
    1) 6-katmanli Transformer Fonem Kodlayici (dim=256) -> Prior Motor30 (mu_x) + Duration Predictor
    2) Hizli C-derlemeli (gcc) Monotonic Alignment Search (MAS) ile otomatik fonem-motor sure hizalamasi
    3) 8-katmanli ConvNeXt/AdaLN Flow-Matching 30-Motor Dekoderi (dim=384, CFG p_uncond=0.10, EMA=0.9985)
- Cift Uctan-Uca TTS Dogrulamasi (SIFIR SES GIRISI — sadece yazili metin -> IPA -> 30-Motor -> VTL -> Flow Ep500 -> BigVGAN FT):
    1) Gorulmemis Japonca val metni (noriko_val_00001) + yeni Japonca cumle -> whisper-medium JA CER
    2) Ortak IPA fonemleriyle sifir-atis Turkce cumle -> whisper-medium TR CER/WER
"""

import os
import sys
import io
import math
import time
import json
import copy
import ctypes
import random
import shutil
import tarfile
import argparse
import datetime
import subprocess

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
    FlowMelNet, sample_ode_midpoint, load_bigvgan_v2, write_wav_24k, update_ema,
)
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    extract_f0_voicing_energy_female,
    compute_buzz93_db,
    char_error_rate,
    word_error_rate,
    synth_vtl_400hz,
)
from build_noriko_ipa_transcripts import ja_to_ipa_tokens

SR_MOTOR_TTS = 100.0  # 10 ms/cerceve (Nyquist 50 Hz; insan artikulasyonu <25 Hz -> %100 kayipsiz)


# ==================== HIZLI C-DERLEMELI MONOTONIC ALIGNMENT SEARCH ====================
_MAS_C_SRC = r"""
#include <math.h>
void mas_single(const float* val, int L, int T, float* path) {
    float* Q = (float*)__builtin_malloc((size_t)L * (size_t)T * sizeof(float));
    const float NEG = -1e9f;
    for (int i = 0; i < L * T; ++i) { Q[i] = NEG; path[i] = 0.0f; }
    for (int t = 0; t < T; ++t) {
        int l_max = (t + 1 < L) ? (t + 1) : L;
        for (int l = 0; l < l_max; ++l) {
            float v = val[l * T + t];
            if (t == 0 && l == 0) {
                Q[0] = v;
            } else if (t > 0) {
                float stay = Q[l * T + (t - 1)];
                float prev = (l > 0) ? Q[(l - 1) * T + (t - 1)] : NEG;
                Q[l * T + t] = ((stay >= prev) ? stay : prev) + v;
            }
        }
    }
    int idx = L - 1;
    for (int t = T - 1; t >= 0; --t) {
        path[idx * T + t] = 1.0f;
        if (idx > 0 && t > 0) {
            if (Q[(idx - 1) * T + (t - 1)] > Q[idx * T + (t - 1)]) {
                idx--;
            }
        }
    }
    __builtin_free(Q);
}
"""


def _load_mas_lib(work_dir: str):
    c_path = os.path.join(work_dir, "mas_fast.c")
    so_path = os.path.join(work_dir, "mas_fast.so")
    try:
        with open(c_path, "w") as f:
            f.write(_MAS_C_SRC)
        r = subprocess.run(["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path], capture_output=True, text=True)
        if r.returncode == 0 and os.path.isfile(so_path):
            lib = ctypes.CDLL(so_path)
            lib.mas_single.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
            ]
            lib.mas_single.restype = None
            return lib
    except Exception:
        pass
    return None


def maximum_path_batch(neg_cent: torch.Tensor, x_lens: torch.Tensor, y_lens: torch.Tensor, mas_lib=None) -> torch.Tensor:
    """neg_cent: [B, L, T] -> hard monotonic alignment [B, L, T] on same device."""
    device = neg_cent.device
    B, L_max, T_max = neg_cent.shape
    val_np = neg_cent.detach().float().cpu().numpy()
    xl_np = x_lens.detach().cpu().numpy()
    yl_np = y_lens.detach().cpu().numpy()
    paths = np.zeros((B, L_max, T_max), dtype=np.float32)

    for b in range(B):
        L = int(xl_np[b])
        T = int(yl_np[b])
        if L <= 0 or T <= 0:
            continue
        sub = np.ascontiguousarray(val_np[b, :L, :T], dtype=np.float32)
        out = np.zeros((L, T), dtype=np.float32)
        if mas_lib is not None:
            mas_lib.mas_single(
                sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                L, T,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            Q = np.full((L, T), -1e9, dtype=np.float32)
            Q[0, 0] = sub[0, 0]
            for t in range(1, T):
                l_max = min(t + 1, L)
                stay = Q[:l_max, t - 1]
                prev = np.concatenate(([-1e9], Q[:l_max - 1, t - 1])) if l_max > 1 else np.array([-1e9], dtype=np.float32)
                Q[:l_max, t] = np.maximum(stay, prev) + sub[:l_max, t]
            idx = L - 1
            for t in range(T - 1, -1, -1):
                out[idx, t] = 1.0
                if idx > 0 and t > 0 and Q[idx - 1, t - 1] > Q[idx, t - 1]:
                    idx -= 1
        paths[b, :L, :T] = out
    return torch.from_numpy(paths).to(device)


# ==================== MIMARI: IPA FONEM -> 30-MOTOR FLOW TTS ====================
class SinusoidalPosEnc(nn.Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1], :]


class TimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        ang = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb)


class AdaConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 3)
        self.pw2 = nn.Linear(dim * 3, dim)
        self.ada = nn.Linear(dim, dim * 2)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], t_emb: [B, C]
        h = self.dw(x).transpose(1, 2)  # [B, T, C]
        h = self.norm(h)
        scale, shift = self.ada(t_emb).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + scale) + shift
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + h.transpose(1, 2)


class DurationPredictor(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(dim, 1, 1),
        )

    def forward(self, h: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        # h: [B, C, L], x_mask: [B, 1, L]
        return self.net(h * x_mask).squeeze(1) * x_mask.squeeze(1)


class IPAToMotorFlowTTS(nn.Module):
    def __init__(self, vocab_size: int, enc_dim: int = 256, enc_layers: int = 6, dec_dim: int = 384, dec_layers: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.pos = SinusoidalPosEnc(enc_dim)
        self.pre_conv = nn.Sequential(
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(enc_dim, enc_dim, 5, padding=2),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=enc_dim, nhead=4, dim_feedforward=enc_dim * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.enc_norm = nn.LayerNorm(enc_dim)
        self.proj_mu = nn.Conv1d(enc_dim, 30, 1)
        self.dur_pred = DurationPredictor(enc_dim)

        # Flow-Matching 30-Motor Decoder
        self.time_emb = TimeEmb(dec_dim)
        self.in_proj = nn.Conv1d(30 + 30 + enc_dim, dec_dim, 1)
        dilations = [1, 2, 4, 1, 2, 4, 1, 2][:dec_layers]
        self.blocks = nn.ModuleList([AdaConvNeXtBlock(dec_dim, kernel_size=7, dilation=d) for d in dilations])
        self.out_norm = nn.GroupNorm(8, dec_dim)
        self.out_proj = nn.Conv1d(dec_dim, 30, 1)

    def encode_text(self, x_ids: torch.Tensor, x_lens: torch.Tensor):
        B, L = x_ids.shape
        x_mask = (torch.arange(L, device=x_ids.device)[None, :] < x_lens[:, None]).float()  # [B, L]
        h = self.emb(x_ids) * math.sqrt(self.emb.embedding_dim)
        h = h + self.pre_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=(x_mask < 0.5))
        h = self.enc_norm(h).transpose(1, 2) * x_mask.unsqueeze(1)  # [B, C, L]
        mu_x = self.proj_mu(h) * x_mask.unsqueeze(1)  # [B, 30, L]
        log_dur = self.dur_pred(h.detach(), x_mask.unsqueeze(1))  # [B, L]
        return h, mu_x, log_dur, x_mask

    def decode_vel(self, x_t: torch.Tensor, t: torch.Tensor, mu_y: torch.Tensor, h_cond: torch.Tensor, y_mask: torch.Tensor):
        t_e = self.time_emb(t)
        h = self.in_proj(torch.cat([x_t, mu_y, h_cond], dim=1)) * y_mask
        for blk in self.blocks:
            h = blk(h, t_e) * y_mask
        v = self.out_proj(F.silu(self.out_norm(h))) * y_mask
        return v

    @torch.inference_mode()
    def synthesize_motor100(self, x_ids: torch.Tensor, steps: int = 24, cfg_scale: float = 1.5, length_scale: float = 1.0, seed: int = 42):
        device = x_ids.device
        x_lens = torch.tensor([x_ids.shape[1]], device=device, dtype=torch.long)
        h_text, mu_x, log_dur, _ = self.encode_text(x_ids, x_lens)
        dur = torch.clamp(torch.round((torch.exp(log_dur) - 1.0) * length_scale), min=1.0).long()  # [1, L]
        # Sinir <pau> tokenlari en az 6 cerceve (60 ms) olsun
        dur[0, 0] = max(int(dur[0, 0].item()), 6)
        dur[0, -1] = max(int(dur[0, -1].item()), 8)

        d_list = dur[0].tolist()
        T = sum(d_list)
        idx_map = []
        for l_i, d_i in enumerate(d_list):
            idx_map.extend([l_i] * d_i)
        idx_t = torch.tensor(idx_map, device=device, dtype=torch.long)
        mu_y = mu_x[:, :, idx_t]      # [1, 30, T]
        h_cond = h_text[:, :, idx_t]  # [1, C, T]
        y_mask = torch.ones((1, 1, T), device=device)

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        x = torch.randn((1, 30, T), generator=gen, device=device, dtype=torch.float32)
        z_mu = torch.zeros_like(mu_y)
        z_h = torch.zeros_like(h_cond)

        u = torch.linspace(0.0, 1.0, steps + 1, device=device)
        t_grid = u - 0.5 * (torch.cos(0.5 * math.pi * u) - 1.0 + u)
        t_grid[0], t_grid[-1] = 0.0, 1.0

        def vel(x_in, t_val):
            tb = torch.full((1,), float(t_val), device=device)
            vc = self.decode_vel(x_in, tb, mu_y, h_cond, y_mask)
            if cfg_scale == 1.0:
                return vc
            vu = self.decode_vel(x_in, tb, z_mu, z_h, y_mask)
            return vu + cfg_scale * (vc - vu)

        for i in range(steps):
            t0, t1 = float(t_grid[i].item()), float(t_grid[i + 1].item())
            dt = t1 - t0
            v0 = vel(x, t0)
            v_mid = vel(x + 0.5 * dt * v0, t0 + 0.5 * dt)
            x = x + dt * v_mid
        return x.squeeze(0).cpu().numpy(), mu_y.squeeze(0).cpu().numpy(), d_list


class NorikoMotorTTSDataset(Dataset):
    def __init__(self, items, m_mean, m_std):
        # items: list of (ipa_ids_i16 [L], motor100_f16 [30, T])
        self.items = items
        self.m_mean = m_mean
        self.m_std = m_std

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ids, m100 = self.items[idx]
        mn = (m100.astype(np.float32) - self.m_mean) / self.m_std
        return torch.from_numpy(ids.astype(np.int64)), torch.from_numpy(mn)


def collate_tts(batch):
    B = len(batch)
    x_lens = torch.tensor([b[0].shape[0] for b in batch], dtype=torch.long)
    y_lens = torch.tensor([b[1].shape[1] for b in batch], dtype=torch.long)
    L_max = int(x_lens.max().item())
    T_max = int(y_lens.max().item())
    x_pad = torch.zeros((B, L_max), dtype=torch.long)
    y_pad = torch.zeros((B, 30, T_max), dtype=torch.float32)
    for i, (x, y) in enumerate(batch):
        x_pad[i, :x.shape[0]] = x
        y_pad[i, :, :y.shape[1]] = y
    return x_pad, x_lens, y_pad, y_lens


def align_rms(yv: np.ndarray, target_rms: float = 0.085) -> np.ndarray:
    yv = yv * (target_rms / (float(np.sqrt(np.mean(yv ** 2))) + 1e-6))
    pk = float(np.max(np.abs(yv)) + 1e-6)
    return yv * (0.96 / pk) if pk > 0.96 else yv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-dst", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--ipa-json", default="noriko_20h_ipa_transcripts.json")
    parser.add_argument("--flow-drive-file", default="noriko_flow_v23_ep500.pt")
    parser.add_argument("--bv-drive-file", default="noriko_bigvgan_v2_ft_dalgazarf.pt")
    parser.add_argument("--out-ckpt-name", default="noriko_tts_ipa_to_motor30.pt")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backup-every-ep", type=int, default=30)
    parser.add_argument("--max-minutes", type=float, default=160.0)
    parser.add_argument("--work-dir", default="/content/work_faz3_tts")
    parser.add_argument("--out-dir", default="/content/out_faz3_tts")
    args = parser.parse_args()

    t0_all = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"=== FAZ 3.2: NORIKO 20H IPA->30-MOTOR TTS BEYNI (MAS + FLOW) | GPU: {gpu_name} ===", flush=True)

    mas_lib = _load_mas_lib(args.work_dir)
    print(f"[MAS] Hizli C-derlemeli MAS: {'AKTIF' if mas_lib is not None else 'Python fallback'}", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) IPA Transkript JSON indir
    ipa_p = os.path.join(args.work_dir, args.ipa_json)
    gd.download_file(args.drive_src, args.ipa_json, ipa_p)
    with open(ipa_p, "r", encoding="utf-8") as f:
        ipa_data = json.load(f)
    recs = ipa_data["records"]
    vocab = ["<pad>", "<unk>"] + sorted(ipa_data["vocab"])
    tok2id = {t: i for i, t in enumerate(vocab)}
    pau_id = tok2id["<pau>"]
    unk_id = tok2id["<unk>"]
    print(f"[IPA OK] {len(recs)} kayit | vocab={len(vocab)} token", flush=True)

    # 2) Drive'dan 14 shard + val oku, hijyen filtresiyle 100 Hz motor30 hazirla
    t_prep = time.time()
    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)

    train_items = []
    val_items = []
    val0_raw = None
    filtered_cnt = 0

    sum_m = np.zeros((30, 1), dtype=np.float64)
    sum_m2 = np.zeros((30, 1), dtype=np.float64)
    m_lo = np.full(30, 1e9, dtype=np.float32)
    m_hi = np.full(30, -1e9, dtype=np.float32)
    tot_fr = 0

    def process_tar(tar_path: str, is_val: bool):
        nonlocal filtered_cnt, val0_raw, sum_m, sum_m2, m_lo, m_hi, tot_fr
        with tarfile.open(tar_path, "r") as tf:
            members = sorted([m for m in tf.getmembers() if m.name.endswith(".npz")], key=lambda x: x.name)
            for m in members:
                cid = os.path.splitext(os.path.basename(m.name))[0]
                rec = recs.get(cid)
                if not rec or not rec.get("ipa"):
                    filtered_cnt += 1
                    continue
                ipa_toks = rec["ipa"]
                dur_s = float(rec["dur_s"])
                rate = len(ipa_toks) / max(dur_s, 0.1)
                if not is_val and (dur_s < 1.5 or dur_s > 18.0 or len(ipa_toks) < 8 or rate < 6.0 or rate > 25.0):
                    filtered_cnt += 1
                    continue

                d = np.load(io.BytesIO(tf.extractfile(m).read()))
                m30_400 = d["motor30"].astype(np.float32)  # [T_400, 30]
                n_100 = max(16, int(round(m30_400.shape[0] * (SR_MOTOR_TTS / SR_VTL_DEFAULT))))
                m100 = F.interpolate(
                    torch.from_numpy(m30_400.T).unsqueeze(0), size=n_100, mode="linear", align_corners=False
                ).squeeze(0).numpy()  # [30, n_100]

                ids = np.array([pau_id] + [tok2id.get(t, unk_id) for t in ipa_toks] + [pau_id], dtype=np.int16)
                if n_100 < len(ids) + 4:
                    filtered_cnt += 1
                    continue

                if is_val:
                    val_items.append((ids, m100.astype(np.float16)))
                    if val0_raw is None:
                        r24 = d["real_wav"].astype(np.float32) / 32768.0
                        val0_raw = (cid, rec["ja_text"], ipa_toks, ids, r24)
                else:
                    train_items.append((ids, m100.astype(np.float16)))
                    m64 = m100.astype(np.float64)
                    sum_m += m64.sum(axis=1, keepdims=True)
                    sum_m2 += (m64 ** 2).sum(axis=1, keepdims=True)
                    m_lo = np.minimum(m_lo, m100.min(axis=1))
                    m_hi = np.maximum(m_hi, m100.max(axis=1))
                    tot_fr += n_100

    val_tar = os.path.join(tar_dir, "noriko_init_vtl_val.tar")
    gd.download_file(args.drive_src, "noriko_init_vtl_val.tar", val_tar)
    process_tar(val_tar, is_val=True)
    os.remove(val_tar)

    for si in range(14):
        sn = f"noriko_init_vtl_shard_{si:03d}.tar"
        sp = os.path.join(tar_dir, sn)
        gd.download_file(args.drive_src, sn, sp)
        process_tar(sp, is_val=False)
        os.remove(sp)
        if (si + 1) % 4 == 0 or si == 13:
            print(f"  Shard {si+1:2d}/14 | egitim={len(train_items)} | elenen={filtered_cnt} | {(time.time()-t_prep)/60:.1f} dk", flush=True)

    m_mean = (sum_m / tot_fr).astype(np.float32)
    m_std = np.maximum(np.sqrt(np.maximum(sum_m2 / tot_fr - m_mean ** 2, 1e-6)), 1e-3).astype(np.float32)
    print(f"Veri hazir: {len(train_items)} temiz egitim + {len(val_items)} val ({filtered_cnt} gurultulu klip elendi, {(time.time()-t_prep)/60:.1f} dk)", flush=True)

    # 3) Model + Egitim
    net_raw = IPAToMotorFlowTTS(vocab_size=len(vocab), enc_dim=256, enc_layers=6, dec_dim=384, dec_layers=8).to(device)
    net_ema = copy.deepcopy(net_raw).eval()
    for p in net_ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net_raw.parameters()) / 1e6
    print(f"[MODEL] IPAToMotorFlowTTS: {n_params:.2f}M parametre", flush=True)

    ds_tr = NorikoMotorTTSDataset(train_items, m_mean, m_std)
    ds_va = NorikoMotorTTSDataset(val_items, m_mean, m_std)
    loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, collate_fn=collate_tts)
    loader_va = DataLoader(ds_va, batch_size=min(8, len(ds_va)), shuffle=False, num_workers=0, collate_fn=collate_tts)

    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    warmup_ep = 5

    def lr_lambda(ep_idx):
        if ep_idx < warmup_ep:
            return float(ep_idx + 1) / float(warmup_ep)
        prog = float(ep_idx - warmup_ep) / float(max(1, args.epochs - warmup_ep))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))

    ckpt_path = os.path.join(args.out_dir, args.out_ckpt_name)
    best_val_loss = 999.0
    best_state = None
    tr_hist, va_hist, va_eps = [], [], []
    completed_ep = 0
    t_tr0 = time.time()

    def run_val():
        net_ema.eval()
        tot_l, tot_p, tot_d, nb = 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for x_ids, x_lens, y, y_lens in loader_va:
                x_ids, x_lens = x_ids.to(device), x_lens.to(device)
                y, y_lens = y.to(device), y_lens.to(device)
                B, _, T_max = y.shape
                y_mask = (torch.arange(T_max, device=device)[None, :] < y_lens[:, None]).float().unsqueeze(1)
                h_text, mu_x, log_dur, x_mask = net_ema.encode_text(x_ids, x_lens)
                # MAS
                y2 = (y ** 2).sum(dim=1, keepdim=True)          # [B, 1, T]
                m2 = (mu_x ** 2).sum(dim=1).unsqueeze(-1)       # [B, L, 1]
                ym = torch.bmm(mu_x.transpose(1, 2), y)         # [B, L, T]
                neg_cent = -0.5 * (y2 + m2 - 2.0 * ym)
                attn = maximum_path_batch(neg_cent, x_lens, y_lens, mas_lib=mas_lib)
                mu_y = torch.bmm(mu_x, attn)
                h_cond = torch.bmm(h_text, attn)
                dur_gt = attn.sum(dim=-1)

                l_prior = (((mu_y - y) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
                l_dur = (((log_dur - torch.log(dur_gt + 1.0)) ** 2) * x_mask).sum() / (x_mask.sum() + 1e-6)

                t = torch.full((B,), 0.5, device=device)
                x0 = torch.randn_like(y)
                x_t = (1.0 - (1.0 - SIGMA_MIN) * 0.5) * x0 + 0.5 * y
                u_t = y - (1.0 - SIGMA_MIN) * x0
                v_pred = net_ema.decode_vel(x_t, t, mu_y, h_cond, y_mask)
                l_cfm = (((v_pred - u_t) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
                tot_l += float(l_cfm.item())
                tot_p += float(l_prior.item())
                tot_d += float(l_dur.item())
                nb += 1
        return tot_l / max(1, nb), tot_p / max(1, nb), tot_d / max(1, nb)

    print(f"\n=== EGITIM BASLIYOR ({args.epochs} epoch, {len(loader_tr)} adim/ep) ===", flush=True)
    for ep in range(1, args.epochs + 1):
        net_raw.train()
        ep_cfm = ep_pri = ep_dur = 0.0
        steps = 0

        for x_ids, x_lens, y, y_lens in loader_tr:
            x_ids, x_lens = x_ids.to(device, non_blocking=True), x_lens.to(device, non_blocking=True)
            y, y_lens = y.to(device, non_blocking=True), y_lens.to(device, non_blocking=True)
            B, _, T_max = y.shape
            y_mask = (torch.arange(T_max, device=device)[None, :] < y_lens[:, None]).float().unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                h_text, mu_x, log_dur, x_mask = net_raw.encode_text(x_ids, x_lens)
                with torch.no_grad():
                    y_f = y.float()
                    mx_f = mu_x.float()
                    neg_cent = -0.5 * (
                        (y_f ** 2).sum(dim=1, keepdim=True)
                        + (mx_f ** 2).sum(dim=1).unsqueeze(-1)
                        - 2.0 * torch.bmm(mx_f.transpose(1, 2), y_f)
                    )
                    attn = maximum_path_batch(neg_cent, x_lens, y_lens, mas_lib=mas_lib)
                attn_c = attn.to(mu_x.dtype)
                mu_y = torch.bmm(mu_x, attn_c)
                h_cond = torch.bmm(h_text, attn_c)
                dur_gt = attn.sum(dim=-1)

                l_prior = (((mu_y - y) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
                l_dur = (((log_dur - torch.log(dur_gt + 1.0)) ** 2) * x_mask).sum() / (x_mask.sum() + 1e-6)

                # CFG kosul dusurme (%10)
                drop = (torch.rand(B, 1, 1, device=device) < 0.10).to(mu_y.dtype)
                mu_in = mu_y * (1.0 - drop)
                h_in = h_cond * (1.0 - drop)

                t = torch.sigmoid(torch.randn(B, device=device) * 0.8)
                tv = t.view(B, 1, 1)
                x0 = torch.randn_like(y)
                x_t = (1.0 - (1.0 - SIGMA_MIN) * tv) * x0 + tv * y
                u_t = y - (1.0 - SIGMA_MIN) * x0
                v_pred = net_raw.decode_vel(x_t, t, mu_in, h_in, y_mask)

                diff = (v_pred - u_t) * y_mask
                l_cfm = (diff ** 2).sum() / (y_mask.sum() * 30.0 + 1e-6) + 0.2 * diff.abs().sum() / (y_mask.sum() * 30.0 + 1e-6)

                # Fiziksel motor puruzsuzluk (velocity L1, t > 0.4)
                x1_hat = x_t + (1.0 - tv) * v_pred
                dm = y_mask[:, :, 1:] * y_mask[:, :, :-1]
                w_t = torch.clamp((t - 0.4) / 0.6, 0.0, 1.0).view(B, 1, 1)
                l_vel = ((torch.abs((x1_hat[:, :, 1:] - x1_hat[:, :, :-1]) - (y[:, :, 1:] - y[:, :, :-1])) * dm * w_t).sum()) / (dm.sum() * 30.0 + 1e-6)

                loss = l_cfm + 0.5 * l_prior + 0.5 * l_dur + 0.08 * l_vel

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue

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

            update_ema(net_ema, net_raw, 0.9985 if ep > 15 else 0.995)
            ep_cfm += float(l_cfm.item())
            ep_pri += float(l_prior.item())
            ep_dur += float(l_dur.item())
            steps += 1

        sched.step()
        completed_ep = ep
        tr_hist.append(ep_cfm / max(1, steps))
        el_m = (time.time() - t_tr0) / 60.0

        if ep == 1 or ep % 10 == 0 or ep == args.epochs or el_m >= args.max_minutes:
            vc, vp, vd = run_val()
            vscore = vc + 0.5 * vp + 0.5 * vd
            va_eps.append(ep)
            va_hist.append(vc)
            tag = ""
            if vscore < best_val_loss:
                best_val_loss = vscore
                best_state = {k: v.detach().cpu() for k, v in net_ema.state_dict().items()}
                tag = " *BEST*"
            print(
                f"  TTS Ep {ep:3d}/{args.epochs} | TrCFM {tr_hist[-1]:.4f} | Pri {ep_pri/steps:.4f} | Dur {ep_dur/steps:.4f} | "
                f"ValCFM {vc:.4f} | ValPri {vp:.4f} | ValDur {vd:.4f} | {el_m:.1f} dk{tag}",
                flush=True,
            )

        if args.backup_every_ep > 0 and ep % args.backup_every_ep == 0 and ep < args.epochs and best_state is not None:
            torch.save({
                "model": best_state, "vocab": vocab,
                "m_mean": m_mean, "m_std": m_std, "m_lo": m_lo, "m_hi": m_hi,
                "sr_motor_tts": SR_MOTOR_TTS, "epochs_completed": completed_ep, "best_val_loss": best_val_loss,
            }, ckpt_path)
            gd.upload_file(ckpt_path, args.drive_dst)
            print(f"  [DRIVE YEDEK OK] Ep {ep} -> {args.drive_dst}/{args.out_ckpt_name}", flush=True)

        if el_m >= args.max_minutes:
            print(f"  [SURE SINIRI] {el_m:.1f} dk doldu, Ep {ep}'de kapatiliyor.", flush=True)
            break

    if best_state is not None:
        net_ema.load_state_dict(best_state)
    net_ema.eval()
    torch.save({
        "model": {k: v.detach().cpu() for k, v in net_ema.state_dict().items()},
        "vocab": vocab, "m_mean": m_mean, "m_std": m_std, "m_lo": m_lo, "m_hi": m_hi,
        "sr_motor_tts": SR_MOTOR_TTS, "epochs_completed": completed_ep, "best_val_loss": best_val_loss,
    }, ckpt_path)
    gd.upload_file(ckpt_path, args.drive_dst)
    print(f"[DRIVE MODEL OK] {args.drive_dst}/{args.out_ckpt_name} (Ep {completed_ep})", flush=True)

    # ==================== UCTAN-UCA TTS DOGRULAMA (METIN -> MOTOR -> VTL -> FLOW -> BIGVGAN FT) ====================
    flow_p = os.path.join(args.work_dir, args.flow_drive_file)
    bv_p = os.path.join(args.work_dir, args.bv_drive_file)
    gd.download_file(args.drive_dst, args.flow_drive_file, flow_p)
    gd.download_file(args.drive_dst, args.bv_drive_file, bv_p)

    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    ck_bv = torch.load(bv_p, map_location=device, weights_only=False)
    bigvgan_model.load_state_dict({k: v.float().to(device) for k, v in ck_bv["generator_fp16"].items()})
    bigvgan_model.eval()
    del ck_bv

    ck_flow = torch.load(flow_p, map_location=device, weights_only=False)
    flow_net = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    flow_net.load_state_dict(ck_flow["model"])
    f_real_mean = torch.from_numpy(np.asarray(ck_flow["real_mean"], dtype=np.float32)).unsqueeze(0).to(device)
    f_real_std = torch.from_numpy(np.asarray(ck_flow["real_std"], dtype=np.float32)).unsqueeze(0).to(device)
    f_vtl_mean = np.asarray(ck_flow["vtl_mean"], dtype=np.float32)
    f_vtl_std = np.asarray(ck_flow["vtl_std"], dtype=np.float32)
    f_c33_mean = np.asarray(ck_flow["c33_mean"], dtype=np.float32)
    f_c33_std = np.asarray(ck_flow["c33_std"], dtype=np.float32)
    del ck_flow

    def ipa_to_speech(ipa_tokens, tag: str, cfg_tts: float = 1.5, length_scale: float = 1.0):
        ids = np.array([pau_id] + [tok2id.get(t, unk_id) for t in ipa_tokens] + [pau_id], dtype=np.int64)
        x_t = torch.from_numpy(ids).unsqueeze(0).to(device)
        m100_n, _, _ = net_ema.synthesize_motor100(x_t, steps=24, cfg_scale=cfg_tts, length_scale=length_scale, seed=42)
        m100 = np.clip(m100_n * m_std + m_mean, m_lo[:, None], m_hi[:, None])  # [30, T_100]
        n_400 = max(20, int(round(m100.shape[1] * (SR_VTL_DEFAULT / SR_MOTOR_TTS))))
        m400 = F.interpolate(
            torch.from_numpy(m100).unsqueeze(0), size=n_400, mode="linear", align_corners=False
        ).squeeze(0).numpy().T  # [T_400, 30]

        vtl_wav = align_rms(synth_vtl_400hz(m400, args.speaker, args.work_dir, tag), 0.085)
        with torch.no_grad():
            vm = get_mel_spec(torch.from_numpy(vtl_wav).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
        n_fr = vm.shape[1]
        mp_93 = F.interpolate(
            torch.from_numpy(m400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
        ).squeeze(0).numpy()
        pros = extract_f0_voicing_energy_female(vtl_wav, n_fr)
        c33 = np.concatenate([mp_93, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
        cond = np.concatenate([(vm - f_vtl_mean) / f_vtl_std, (c33 - f_c33_mean) / f_c33_std], axis=0)
        with torch.inference_mode():
            pred_n = sample_ode_midpoint(
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device), steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42
            )
            pred_m = pred_n * f_real_std + f_real_mean
            wav_out = bigvgan_model(pred_m).squeeze().float().cpu().numpy()
        return vtl_wav, wav_out

    # 1) Gorulmemis Noriko Val Metni (sadece yazi!)
    ja_val_cid, ja_val_txt, ja_val_ipa, _, ja_val_ref = val0_raw
    ja_val_vtl, ja_val_wav = ipa_to_speech(ja_val_ipa, "ja_val", cfg_tts=1.5)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tts_ja_val_ref.wav"), ja_val_ref)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tts_ja_val_vtl.wav"), ja_val_vtl)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tts_ja_val_final.wav"), ja_val_wav)

    # 2) Sifirdan yepyeni Japonca cumle
    ja_custom_txt = "こんにちは、のりこです。今日はとてもいい天気ですね。一緒に楽しく話しましょう。"
    ja_custom_ipa = ja_to_ipa_tokens(ja_custom_txt)
    _, ja_custom_wav = ipa_to_speech(ja_custom_ipa, "ja_custom", cfg_tts=1.5)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tts_ja_custom_final.wav"), ja_custom_wav)

    # 3) Ortak IPA fonemleriyle sifir-atis Turkce cumle (100% Noriko 36-token alfabesi!)
    tr_custom_txt = "Merhaba, ben Noriko. Sana bir haber getirdim, hava harika, seninle oturup kahve içmek istiyorum."
    tr_shared_ipa = [
        "m", "e", "ɾ", "h", "a", "b", "a", "<pau>",
        "b", "e", "n", "<pau>", "n", "o", "ɾ", "i", "k", "o", "<pau>",
        "s", "a", "n", "a", "b", "i", "ɾ", "h", "a", "b", "e", "ɾ", "g", "e", "t", "i", "ɾ", "d", "i", "m", "<pau>",
        "h", "a", "w", "a", "h", "a", "ɾ", "i", "k", "a", "<pau>",
        "s", "e", "n", "i", "n", "ɾ", "e", "o", "t", "u", "ɾ", "u", "p",
        "k", "a", "h", "w", "e", "i", "tɕ", "m", "e", "k", "i", "s", "t", "i", "j", "o", "ɾ", "u", "m",
    ]
    _, tr_shared_wav = ipa_to_speech(tr_shared_ipa, "tr_shared", cfg_tts=1.5, length_scale=1.08)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tts_tr_shared_ipa_final.wav"), tr_shared_wav)

    # Whisper-medium ASR
    net_raw.cpu(); net_ema.cpu(); flow_net.cpu(); bigvgan_model.cpu()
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

    ja_val_hyp = transcribe(ja_val_wav, "ja")
    ja_cust_hyp = transcribe(ja_custom_wav, "ja")
    tr_cust_hyp = transcribe(tr_shared_wav, "tr")

    # Egitim grafigi
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].plot(range(1, len(tr_hist) + 1), tr_hist, color="#2563eb", lw=1.8, label="Train Motor CFM")
    axes[0].set_title(f"Faz 3.2 IPA->30-Motor (Ep {completed_ep})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CFM Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(va_eps, va_hist, "o-", color="#16a34a", lw=2, label="Val Motor CFM")
    axes[1].set_title(
        f"JA Val CER: {char_error_rate(ja_val_txt, ja_val_hyp)*100:.1f}% | "
        f"JA Yeni CER: {char_error_rate(ja_custom_txt, ja_cust_hyp)*100:.1f}%"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val CFM Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "faz3_2_noriko_tts_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 3.2: Noriko 20h IPA->30-Motor TTS (MAS + Flow-Matching)",
        "gpu": gpu_name,
        "train_clips": len(train_items),
        "filtered_clips": filtered_cnt,
        "val_clips": len(val_items),
        "epochs_completed": completed_ep,
        "best_val_loss": round(best_val_loss, 4),
        "ckpt_name": args.out_ckpt_name,
        "ja_val_clip": ja_val_cid,
        "ja_val_ref_text": ja_val_txt,
        "ja_val_hyp_text": ja_val_hyp,
        "ja_val_cer_pct": round(char_error_rate(ja_val_txt, ja_val_hyp) * 100.0, 2),
        "ja_val_buzz93_db": round(compute_buzz93_db(ja_val_wav), 2),
        "ja_custom_ref_text": ja_custom_txt,
        "ja_custom_hyp_text": ja_cust_hyp,
        "ja_custom_cer_pct": round(char_error_rate(ja_custom_txt, ja_cust_hyp) * 100.0, 2),
        "ja_custom_buzz93_db": round(compute_buzz93_db(ja_custom_wav), 2),
        "tr_shared_ref_text": tr_custom_txt,
        "tr_shared_hyp_text": tr_cust_hyp,
        "tr_shared_cer_pct": round(char_error_rate(tr_custom_txt, tr_cust_hyp) * 100.0, 2),
        "tr_shared_wer_pct": round(word_error_rate(tr_custom_txt, tr_cust_hyp) * 100.0, 2),
        "tr_shared_buzz93_db": round(compute_buzz93_db(tr_shared_wav), 2),
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "faz3_2_noriko_tts_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    gd.upload_file(sum_p, args.drive_dst)
    print("\n=== FAZ 3.2 NORIKO IPA->30-MOTOR TTS OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
