#!/usr/bin/env python3
"""
Seslab Faz 4.2 (Yol 3): Vocaloid / Synthesizer V Tipi Surekli Kontrol Egrili Donusturucu
(Fonem + 4 Bayrak + Gercek Hiz + 4 Surekli Ifade Egrisi [PIT, DYN, BRE, OPE] -> 30 Fiziksel Kas).

- Sifir yeni veri: 20h Noriko JA + 5h Sila TR motor100 verisinden 60-80ms yumusatilmis
  [PIT, DYN, BRE, OPE] egrileri otomatik cikarilir (bilgi sizintisina karsi bottleneck +
  kanal-bazli dropout + gurultu).
- Dahili CurvePredictor: Otomatik modda metinden dogal 4 egriyi uretir; moduller veya
  kullanici bu 4 egriyi bukerek 30 kasin tamamini fiziksel tutarlilikla (OOD'siz) surer.
"""

import os
import sys
import io
import math
import time
import json
import copy
import random
import tarfile
import argparse
import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d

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
from train_noriko_step3_tts_motor import (
    SR_MOTOR_TTS,
    _load_mas_lib,
    maximum_path_batch,
    SinusoidalPosEnc,
    TimeEmb,
    AdaConvNeXtBlock,
    align_rms,
)
from train_noriko_faz3_3_multilingual_tts import FlowDurationPredictor
from f34_prosody_g2p import (
    PAUSE_TOKENS,
    tr_text_to_f34_with_wb,
    ja_text_to_f34_with_wb,
    inject_pauses_and_measure_rate_f34,
    f34_items_to_arrays,
)


def norm_rate(rate_val: float) -> float:
    return float(np.clip((float(rate_val) - 15.0) / 4.0, -2.5, 2.5))


# ==================== 4 VOCALOID KONTROL EGRISI CIKARICI ====================
def extract_vocaloid_curves_4ch(m100: np.ndarray) -> np.ndarray:
    """
    Ham 30xT (100 Hz) motor matrisinden 4 insan-duzenlenebilir, 60-80ms yumusatilmis
    Vocaloid ifade egrisi cikarir:
      0: PIT (log-F0, otumlu karelerden enterpole edilmis, sigma=60ms)
      1: DYN (subglottal akciger basinci pr, sigma=60ms)
      2: BRE (glottis nefeslilik 0.6*xb + 0.4*xt, sigma=80ms)
      3: OPE (artikulasyon acikligi 0.6*JA + 0.4*LD, sigma=80ms)
    """
    T = m100.shape[1]
    f0 = m100[0].astype(np.float32)
    pr = m100[1].astype(np.float32)
    xb = m100[2].astype(np.float32)
    xt = m100[3].astype(np.float32)
    ja = m100[14].astype(np.float32)
    ld = m100[16].astype(np.float32)

    # 1) PIT: otumlu karelerde log-F0, otumsuz aralarda dogrusal enterpolasyon
    voiced = (pr > 250.0) & (f0 > 70.0)
    t_idx = np.arange(T, dtype=np.float32)
    if np.sum(voiced) >= 2:
        log_f0 = np.interp(t_idx, t_idx[voiced], np.log(np.clip(f0[voiced], 60.0, 600.0))).astype(np.float32)
    else:
        log_f0 = np.log(np.clip(f0, 60.0, 600.0)).astype(np.float32)
    pit = gaussian_filter1d(log_f0, sigma=6.0).astype(np.float32)

    # 2) DYN: akciger basinci zarfi
    dyn = gaussian_filter1d(pr, sigma=6.0).astype(np.float32)

    # 3) BRE: glottis acikligi / nefeslilik
    bre = gaussian_filter1d(0.6 * xb + 0.4 * xt, sigma=8.0).astype(np.float32)

    # 4) OPE: cene + dudak acikligi
    ope = gaussian_filter1d(0.6 * ja + 0.4 * ld, sigma=8.0).astype(np.float32)

    return np.stack([pit, dyn, bre, ope], axis=0).astype(np.float32)  # [4, T]


# ==================== DAHILI 4-EGRI TAHMINCISI ====================
class VocaloidCurvePredictor(nn.Module):
    """Metin h_cond + spk + rate bilgisinden dogal [PIT, DYN, BRE, OPE] egrilerini tahmin eder."""
    def __init__(self, cond_dim: int = 256, hid_dim: int = 192):
        super().__init__()
        self.spk_proj = nn.Linear(cond_dim, hid_dim)
        self.rate_proj = nn.Linear(cond_dim, hid_dim)
        self.in_conv = nn.Conv1d(cond_dim, hid_dim, 1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hid_dim, hid_dim, 7, padding=3 * d, dilation=d),
                nn.GroupNorm(8, hid_dim),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Conv1d(hid_dim, hid_dim, 5, padding=2),
                nn.GroupNorm(8, hid_dim),
            )
            for d in (1, 2, 4, 1)
        ])
        self.out_proj = nn.Conv1d(hid_dim, 4, 1)

    def forward(self, h_cond: torch.Tensor, spk_e: torch.Tensor, rate_e: torch.Tensor, y_mask: torch.Tensor):
        h = (self.in_conv(h_cond) + self.spk_proj(spk_e).unsqueeze(2) + self.rate_proj(rate_e).unsqueeze(2)) * y_mask
        for blk in self.blocks:
            h = F.silu(h + blk(h)) * y_mask
        return self.out_proj(h) * y_mask  # [B, 4, T]


# ==================== FAZ 4.2 VOCALOID EGRI KOSULLU TTS ====================
class VocaloidCurveMotorTTS(nn.Module):
    def __init__(
        self, vocab_size: int, n_langs: int = 2, n_spks: int = 2,
        enc_dim: int = 256, enc_layers: int = 6, dec_dim: int = 384, dec_layers: int = 8,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.we_emb = nn.Embedding(2, enc_dim)
        self.long_emb = nn.Embedding(2, enc_dim)
        self.acc_emb = nn.Embedding(3, enc_dim)
        self.tone_emb = nn.Embedding(4, enc_dim)

        self.lang_emb = nn.Embedding(n_langs, enc_dim)
        self.spk_emb = nn.Embedding(n_spks, enc_dim)
        self.rate_enc_proj = nn.Sequential(
            nn.Linear(1, enc_dim),
            nn.SiLU(),
            nn.Linear(enc_dim, enc_dim),
        )

        self.pos = SinusoidalPosEnc(enc_dim, max_len=1536)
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

        self.spk_prior_proj = nn.Linear(enc_dim, enc_dim)
        self.proj_mu = nn.Conv1d(enc_dim, 30, 1)

        self.dur_pred = FlowDurationPredictor(cond_dim=enc_dim, hid_dim=192, n_layers=4)
        self.curve_pred = VocaloidCurvePredictor(cond_dim=enc_dim, hid_dim=192)

        # 4 Vocaloid egrisi + 4 gecerlilik maskesi -> 64-kanalli kosul gommesi
        self.curve_cond_proj = nn.Sequential(
            nn.Conv1d(8, 64, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(64, 64, 5, padding=2),
        )

        # 30-Motor Flow-Matching Dekoderi
        self.time_emb = TimeEmb(dec_dim)
        self.spk_dec_proj = nn.Linear(enc_dim, dec_dim)
        self.rate_dec_proj = nn.Linear(enc_dim, dec_dim)
        self.in_proj = nn.Conv1d(30 + 30 + enc_dim + 64, dec_dim, 1)
        dilations = [1, 2, 4, 1, 2, 4, 1, 2][:dec_layers]
        self.blocks = nn.ModuleList([AdaConvNeXtBlock(dec_dim, kernel_size=7, dilation=d) for d in dilations])
        self.out_norm = nn.GroupNorm(8, dec_dim)
        self.out_proj = nn.Conv1d(dec_dim, 30, 1)

    def encode_text(
        self,
        x_ids: torch.Tensor, we_ids: torch.Tensor, long_ids: torch.Tensor,
        acc_ids: torch.Tensor, tone_ids: torch.Tensor,
        x_lens: torch.Tensor, lang_ids: torch.Tensor, spk_ids: torch.Tensor, rate_n: torch.Tensor,
    ):
        B, L = x_ids.shape
        x_mask = (torch.arange(L, device=x_ids.device)[None, :] < x_lens[:, None]).float()
        l_e = self.lang_emb(lang_ids)
        s_e = self.spk_emb(spk_ids)
        r_e = self.rate_enc_proj(rate_n.unsqueeze(1))

        h = (
            self.emb(x_ids) * math.sqrt(self.emb.embedding_dim)
            + 0.35 * self.we_emb(we_ids)
            + 0.35 * self.long_emb(long_ids)
            + 0.45 * self.acc_emb(acc_ids)
            + 0.30 * self.tone_emb(tone_ids)
            + l_e.unsqueeze(1)
        )
        h = h + self.pre_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=(x_mask < 0.5))
        h = self.enc_norm(h).transpose(1, 2) * x_mask.unsqueeze(1)

        h_prior = h + self.spk_prior_proj(s_e).unsqueeze(2)
        mu_x = self.proj_mu(h_prior) * x_mask.unsqueeze(1)
        return h, mu_x, x_mask, s_e, r_e

    def decode_vel(
        self, x_t: torch.Tensor, t: torch.Tensor, mu_y: torch.Tensor,
        h_cond: torch.Tensor, c4_in: torch.Tensor, c4_mask: torch.Tensor,
        spk_e: torch.Tensor, rate_e: torch.Tensor, y_mask: torch.Tensor,
    ):
        t_e = self.time_emb(t) + self.spk_dec_proj(spk_e) + self.rate_dec_proj(rate_e)
        c_feat = self.curve_cond_proj(torch.cat([c4_in * c4_mask, c4_mask], dim=1)) * y_mask
        h = self.in_proj(torch.cat([x_t, mu_y, h_cond, c_feat], dim=1)) * y_mask
        for blk in self.blocks:
            h = blk(h, t_e) * y_mask
        return self.out_proj(F.silu(self.out_norm(h))) * y_mask

    @torch.inference_mode()
    def synthesize_motor100(
        self,
        x_ids: torch.Tensor, we_ids: torch.Tensor, long_ids: torch.Tensor,
        acc_ids: torch.Tensor, tone_ids: torch.Tensor,
        lang_id: int, spk_id: int, speaking_rate: float,
        tok2id: dict, curve_modifier=None, steps: int = 24, cfg_scale: float = 1.5,
        length_scale: float = 1.0, dur_temp: float = 0.55, pause_scale: float = 1.0, seed: int = 42,
    ):
        device = x_ids.device
        L = x_ids.shape[1]
        x_lens = torch.tensor([L], device=device, dtype=torch.long)
        l_t = torch.tensor([lang_id], device=device, dtype=torch.long)
        s_t = torch.tensor([spk_id], device=device, dtype=torch.long)
        r_t = torch.tensor([norm_rate(speaking_rate)], device=device, dtype=torch.float32)

        h_text, mu_x, x_mask, spk_e, rate_e = self.encode_text(
            x_ids, we_ids, long_ids, acc_ids, tone_ids, x_lens, l_t, s_t, r_t
        )
        h_dur = (h_text + rate_e.unsqueeze(2)) * x_mask.unsqueeze(1)
        log_dur = self.dur_pred.sample(h_dur, x_mask.unsqueeze(1), steps=8, temp=dur_temp, seed=seed)
        raw_dur = (torch.exp(torch.clamp(log_dur, 0.0, 5.2)) - 1.0) * length_scale

        sp_id = tok2id.get("<sp>", -1)
        sil_id = tok2id.get("<sil>", -1)
        br_id = tok2id.get("<breath>", -1)
        pause_ids = {sp_id, sil_id, br_id}

        d_list = []
        ids_list = x_ids[0].tolist()
        for idx, tid in enumerate(ids_list):
            d_val = float(raw_dur[0, idx].item())
            if idx == 0 and tid in pause_ids:
                d_val = float(np.clip(d_val, 6.0, 10.0))
            elif idx == L - 1 and tid in pause_ids:
                d_val = float(np.clip(d_val, 12.0, 18.0))
            elif tid == sp_id:
                d_val = float(np.clip(d_val * pause_scale, 8.0, 22.0))
            elif tid == sil_id:
                d_val = float(np.clip(d_val * pause_scale, 20.0, 42.0))
            elif tid == br_id:
                d_val = float(np.clip(d_val * pause_scale, 14.0, 32.0))
            d_list.append(max(1, int(round(d_val))))

        T = sum(d_list)
        idx_map = []
        for l_i, d_i in enumerate(d_list):
            idx_map.extend([l_i] * d_i)
        idx_t = torch.tensor(idx_map, device=device, dtype=torch.long)
        mu_y = mu_x[:, :, idx_t]
        h_cond = h_text[:, :, idx_t]
        y_mask = torch.ones((1, 1, T), device=device)

        # 1) Metinden dogal 4 Vocaloid egrisini tahmin et
        c4_pred = self.curve_pred(h_cond, spk_e, rate_e, y_mask)  # [1, 4, T]
        c4_np = c4_pred.squeeze(0).cpu().numpy()
        if curve_modifier is not None:
            c4_np = curve_modifier(c4_np)
        c4_in = torch.from_numpy(c4_np.astype(np.float32)).unsqueeze(0).to(device)
        c4_mask = torch.ones((1, 4, T), device=device)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, 30, T), device=device, generator=gen)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
        z_mu = torch.zeros_like(mu_y)
        z_h = torch.zeros_like(h_cond)
        z_c4 = torch.zeros_like(c4_in)
        z_cm = torch.zeros_like(c4_mask)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            tm = 0.5 * (t0 + t1)
            t0_b = torch.full((1,), float(t0), device=device)
            tm_b = torch.full((1,), float(tm), device=device)

            vc0 = self.decode_vel(x, t0_b, mu_y, h_cond, c4_in, c4_mask, spk_e, rate_e, y_mask)
            if cfg_scale > 1.0:
                vu0 = self.decode_vel(x, t0_b, z_mu, z_h, z_c4, z_cm, spk_e, rate_e, y_mask)
                v0 = vu0 + cfg_scale * (vc0 - vu0)
            else:
                v0 = vc0
            xm = x + 0.5 * dt * v0

            vcm = self.decode_vel(xm, tm_b, mu_y, h_cond, c4_in, c4_mask, spk_e, rate_e, y_mask)
            if cfg_scale > 1.0:
                vum = self.decode_vel(xm, tm_b, z_mu, z_h, z_c4, z_cm, spk_e, rate_e, y_mask)
                vm = vum + cfg_scale * (vcm - vum)
            else:
                vm = vcm
            x = x + dt * vm

        return x.squeeze(0).cpu().numpy(), d_list, c4_np


# ==================== VERI SETI ====================
class Faz42VocaloidDataset(Dataset):
    def __init__(self, items, m_mean: np.ndarray, m_std: np.ndarray, c_mean: np.ndarray, c_std: np.ndarray):
        self.items = items  # (cid, ids, we, lg, ac, tn, m100, c4, lang_id, spk_id, rate_n)
        self.m_mean = m_mean[:, None]
        self.m_std = m_std[:, None]
        self.c_mean = c_mean[:, None]
        self.c_std = c_std[:, None]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, ids, we, lg, ac, tn, m100, c4, lang_id, spk_id, rate_n = self.items[idx]
        m_n = (m100 - self.m_mean) / self.m_std
        c_n = np.clip((c4 - self.c_mean) / self.c_std, -3.5, 3.5)
        return (
            torch.from_numpy(ids.astype(np.int64)),
            torch.from_numpy(we.astype(np.int64)),
            torch.from_numpy(lg.astype(np.int64)),
            torch.from_numpy(ac.astype(np.int64)),
            torch.from_numpy(tn.astype(np.int64)),
            torch.from_numpy(m_n.astype(np.float32)),
            torch.from_numpy(c_n.astype(np.float32)),
            int(lang_id),
            int(spk_id),
            float(rate_n),
        )


def collate_f42(batch):
    B = len(batch)
    x_lens = torch.tensor([b[0].shape[0] for b in batch], dtype=torch.long)
    y_lens = torch.tensor([b[5].shape[1] for b in batch], dtype=torch.long)
    lang_ids = torch.tensor([b[7] for b in batch], dtype=torch.long)
    spk_ids = torch.tensor([b[8] for b in batch], dtype=torch.long)
    rate_ns = torch.tensor([b[9] for b in batch], dtype=torch.float32)

    L_max = int(x_lens.max().item())
    T_max = int(y_lens.max().item())
    xs = torch.zeros((B, L_max), dtype=torch.long)
    wes = torch.zeros((B, L_max), dtype=torch.long)
    lgs = torch.zeros((B, L_max), dtype=torch.long)
    acs = torch.zeros((B, L_max), dtype=torch.long)
    tns = torch.zeros((B, L_max), dtype=torch.long)
    ys = torch.zeros((B, 30, T_max), dtype=torch.float32)
    cs = torch.zeros((B, 4, T_max), dtype=torch.float32)

    for i, (x, we, lg, ac, tn, y, c, _, _, _) in enumerate(batch):
        L = x.shape[0]
        T = y.shape[1]
        xs[i, :L] = x
        wes[i, :L] = we
        lgs[i, :L] = lg
        acs[i, :L] = ac
        tns[i, :L] = tn
        ys[i, :, :T] = y
        cs[i, :, :T] = c
    return xs, wes, lgs, acs, tns, x_lens, ys, cs, y_lens, lang_ids, spk_ids, rate_ns


def apply_clean_silence_gate_pr(m100: np.ndarray, d_list: list, ipa_l: list, pr_floor: float) -> np.ndarray:
    m = m100.copy()
    T = m.shape[1]
    sil_mask = np.zeros(T, dtype=np.float32)
    pos = 0
    for tok, dur in zip(ipa_l, d_list):
        end = min(T, pos + int(dur))
        if tok in ("<sil>", "<sp>") and end > pos:
            s_i = pos + (0 if pos == 0 else 2)
            e_i = end - (0 if end == T else 2)
            if e_i > s_i:
                sil_mask[s_i:e_i] = 1.0
        pos = end
    if np.any(sil_mask > 0.0):
        gate = np.clip(gaussian_filter1d(sil_mask, sigma=1.5), 0.0, 1.0)
        m[1] = m[1] * (1.0 - gate) + pr_floor * gate
    return m


# ==================== VOCALOID EGRI STIL MODULLERI (4-EGRI UZAYINDA!) ====================
def make_vocaloid_style_modifier(style: str):
    """
    30 kasa dogrudan dokunmak yerine yalnizca 4 normalize Vocaloid egrisini
    [0:PIT, 1:DYN, 2:BRE, 3:OPE] buker; tum 30 kas dekoder tarafindan tutarli uretilir.
    """
    if style == "neutral":
        return None

    def _mod(c4: np.ndarray) -> np.ndarray:
        out = c4.copy()
        if style == "didactic":
            # Net melodi salinimi + kararli enerji + acik artikulasyon
            p_m = float(np.mean(out[0]))
            out[0] = p_m + 1.25 * (out[0] - p_m)
            out[1] = out[1] + 0.30
            out[3] = out[3] + 0.25
        elif style == "cheerful":
            # Yuksek/canli perde + yuksek dinamik + parlak (dusuk BRE) + acik agiz
            p_m = float(np.mean(out[0]))
            out[0] = (p_m + 0.55) + 1.35 * (out[0] - p_m)
            out[1] = out[1] + 0.45
            out[2] = out[2] - 0.35
            out[3] = out[3] + 0.30
        elif style == "calm_sad":
            # Alcak/dar perde + yumusak dinamik + artmis nefeslilik (BRE) + hafif kapali agiz
            p_m = float(np.mean(out[0]))
            out[0] = (p_m - 0.55) + 0.60 * (out[0] - p_m)
            out[1] = out[1] - 0.50
            out[2] = out[2] + 0.60
            out[3] = out[3] - 0.25
        return np.clip(out, -3.0, 3.0)

    return _mod


# ==================== ANA EGITIM & DOGRULAMA ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/f42_tts")
    parser.add_argument("--out-dir", default="/content/f42_tts_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-tr-sila", default="Projeler/Seslab/datasets/dataset-5h-tr-sila-noriko-motor100")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--tr-cache-name", default="tr_sila_5h_noriko_motor100_cache.pt")
    parser.add_argument("--ipa-json", default="noriko_20h_ipa_transcripts.json")
    parser.add_argument("--ckpt-name", default="noriko_tts_f42_vocaloid_curves_ja_tr.pt")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train-min", type=float, default=150.0)
    parser.add_argument("--backup-every-ep", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"=== FAZ 4.2 (YOL 3): VOCALOID 4-EGRILI [PIT,DYN,BRE,OPE] DONUSTURUCU | GPU: {gpu_name} ===", flush=True)

    mas_lib = _load_mas_lib(args.work_dir)
    print(f"[MAS] Hizli C kutuphanesi: {'AKTIF (gcc -O3)' if mas_lib is not None else 'Python fallback'}", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    t_prep = time.time()

    # 1) Sila 5h TR
    sila_p = os.path.join(args.work_dir, args.tr_cache_name)
    gd.download_file(args.drive_tr_sila, args.tr_cache_name, sila_p)
    tr_records = torch.load(sila_p, map_location="cpu", weights_only=False)
    print(f"[SILA TR OK] {len(tr_records)} temiz kadin klip yuklendi ({time.time()-t_prep:.1f} sn)", flush=True)

    tr_raw_train, tr_raw_val = [], []
    tr_dropped = 0
    for idx_r, rec in enumerate(tr_records):
        m100 = rec["motor100_fp16"].astype(np.float32)
        ipa_l = rec["ipa"]
        we = rec["word_end"].astype(np.int64)
        lg = rec["is_long"].astype(np.int64)
        ac = rec["accent"].astype(np.int64)
        tn = rec["tone"].astype(np.int64)
        s_rate = float(rec["speaking_rate"])
        if len(ipa_l) >= m100.shape[1] - 2 or len(ipa_l) < 5:
            tr_dropped += 1
            continue
        c4 = extract_vocaloid_curves_4ch(m100)
        tup = (rec["cid"], ipa_l, we, lg, ac, tn, m100, c4, norm_rate(s_rate))
        if len(tr_raw_val) < 50 and (idx_r % 50 == 0):
            tr_raw_val.append(tup)
        else:
            tr_raw_train.append(tup)

    # 2) Noriko 20h JA
    ipa_p = os.path.join(args.work_dir, args.ipa_json)
    gd.download_file(args.drive_ja, args.ipa_json, ipa_p)
    with open(ipa_p, "r", encoding="utf-8") as f:
        ja_recs = json.load(f)["records"]

    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)
    ja_raw_train, ja_raw_val = [], []
    val0_raw = None
    ja_dropped = 0
    ja_rates = []

    for sh in [f"noriko_init_vtl_shard_{i:03d}.tar" for i in range(14)] + ["noriko_init_vtl_val.tar"]:
        is_val = ("val" in sh)
        tp = os.path.join(tar_dir, sh)
        gd.download_file(args.drive_ja, sh, tp)
        with tarfile.open(tp, "r") as tf:
            for mem in tf.getmembers():
                if not mem.name.endswith(".npz"):
                    continue
                cid = os.path.splitext(os.path.basename(mem.name))[0]
                rec = ja_recs.get(cid)
                if not rec or not rec.get("ipa"):
                    continue
                raw = tf.extractfile(mem).read()
                d = np.load(io.BytesIO(raw))
                mp = d["motor30"].astype(np.float32)
                wav24 = d["real_wav"].astype(np.float32) / 32768.0
                dur_s = mp.shape[0] / SR_VTL_DEFAULT
                if dur_s < 0.6 or dur_s > 18.0:
                    continue

                txt = rec.get("ja_text", "") or rec.get("text", "")
                items_wb = ja_text_to_f34_with_wb(txt, fallback_ipa=rec.get("ipa"))
                if len(items_wb) < 4:
                    ja_dropped += 1
                    continue

                t_100 = max(12, int(round(mp.shape[0] * (SR_MOTOR_TTS / SR_VTL_DEFAULT))))
                m100 = F.interpolate(
                    torch.from_numpy(mp.T).unsqueeze(0), size=t_100, mode="linear", align_corners=False
                ).squeeze(0).numpy().astype(np.float32)

                ipa_l, we, lg, ac, tn, s_rate, _ = inject_pauses_and_measure_rate_f34(
                    wav24, items_wb, motor100=m100, sr=SR
                )
                if not is_val and (s_rate < 5.0 or s_rate > 26.0 or len(ipa_l) < 5 or len(ipa_l) >= t_100 - 2):
                    ja_dropped += 1
                    continue
                if len(ipa_l) >= t_100 - 2:
                    continue

                c4 = extract_vocaloid_curves_4ch(m100)
                ja_rates.append(s_rate)
                tup = (cid, ipa_l, we.astype(np.int64), lg.astype(np.int64), ac.astype(np.int64), tn.astype(np.int64), m100, c4, norm_rate(s_rate))
                if is_val:
                    ja_raw_val.append(tup)
                    if val0_raw is None or cid == "noriko_val_00001":
                        val0_raw = (cid, txt, ipa_l, we.astype(np.int64), lg.astype(np.int64), ac.astype(np.int64), tn.astype(np.int64), s_rate)
                else:
                    ja_raw_train.append(tup)
        os.remove(tp)

    tok_set = set(PAUSE_TOKENS)
    for tup in ja_raw_train + ja_raw_val + tr_raw_train + tr_raw_val:
        tok_set.update(tup[1])
    vocab = ["<pad>", "<unk>"] + sorted(tok_set)
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id["<unk>"]

    print(
        f"[VERI HAZIR] JA: {len(ja_raw_train)} tr / {len(ja_raw_val)} val | "
        f"TR (Sila): {len(tr_raw_train)} tr / {len(tr_raw_val)} val | "
        f"Vocab: {len(vocab)} token ({time.time()-t_prep:.1f} sn)",
        flush=True,
    )

    # Motor30 ve Curve4 normalizasyon istatistikleri
    s1 = np.zeros(30, dtype=np.float64); s2 = np.zeros(30, dtype=np.float64)
    c1 = np.zeros(4, dtype=np.float64); c2 = np.zeros(4, dtype=np.float64)
    m_lo = np.full(30, 1e9, dtype=np.float32); m_hi = np.full(30, -1e9, dtype=np.float32)
    n_tot = 0
    for tup in ja_raw_train + tr_raw_train:
        m, c = tup[6], tup[7]
        s1 += m.sum(axis=1); s2 += (m ** 2).sum(axis=1)
        c1 += c.sum(axis=1); c2 += (c ** 2).sum(axis=1)
        m_lo = np.minimum(m_lo, m.min(axis=1))
        m_hi = np.maximum(m_hi, m.max(axis=1))
        n_tot += m.shape[1]
    m_mean = (s1 / max(n_tot, 1)).astype(np.float32)
    m_std = np.maximum(np.sqrt(np.maximum(s2 / max(n_tot, 1) - m_mean ** 2, 1e-8)), 1e-4).astype(np.float32)
    c_mean = (c1 / max(n_tot, 1)).astype(np.float32)
    c_std = np.maximum(np.sqrt(np.maximum(c2 / max(n_tot, 1) - c_mean ** 2, 1e-8)), 1e-4).astype(np.float32)

    def encode_items(raw_list, lang_id: int, spk_id: int):
        out = []
        for cid, ipa_l, we, lg, ac, tn, m100, c4, r_n in raw_list:
            ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
            out.append((cid, ids, we, lg, ac, tn, m100, c4, lang_id, spk_id, r_n))
        return out

    train_items = encode_items(ja_raw_train, 0, 0) + encode_items(tr_raw_train, 1, 1)
    val_items = encode_items(ja_raw_val, 0, 0) + encode_items(tr_raw_val, 1, 1)

    tr_loader = DataLoader(
        Faz42VocaloidDataset(train_items, m_mean, m_std, c_mean, c_std),
        batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_cuda,
        collate_fn=collate_f42, drop_last=True,
    )
    va_loader = DataLoader(
        Faz42VocaloidDataset(val_items, m_mean, m_std, c_mean, c_std),
        batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_f42,
    )

    net_raw = VocaloidCurveMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device)
    net_ema = copy.deepcopy(net_raw).eval()
    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    n_params = sum(p.numel() for p in net_raw.parameters())
    print(f"[MODEL] VocaloidCurveMotorTTS: {n_params/1e6:.2f}M param | batch={args.batch_size} | steps/ep={len(tr_loader)}", flush=True)

    tr_hist, va_hist, va_eps = [], [], []
    best_val = 1e9
    best_state = None
    t_train0 = time.time()
    completed_ep = 0

    def run_batch(xs, wes, lgs, acs, tns, x_lens, ys, cs, y_lens, lang_ids, spk_ids, rate_ns, model, is_train: bool):
        xs, wes, lgs, acs, tns = xs.to(device), wes.to(device), lgs.to(device), acs.to(device), tns.to(device)
        x_lens, ys, cs, y_lens = x_lens.to(device), ys.to(device), cs.to(device), y_lens.to(device)
        lang_ids, spk_ids, rate_ns = lang_ids.to(device), spk_ids.to(device), rate_ns.to(device)
        B, _, T = ys.shape
        y_mask = (torch.arange(T, device=device)[None, :] < y_lens[:, None]).float().unsqueeze(1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h_text, mu_x, x_mask, spk_e, rate_e = model.encode_text(
                xs, wes, lgs, acs, tns, x_lens, lang_ids, spk_ids, rate_ns
            )

            with torch.no_grad():
                mu_f = mu_x.float()
                y_f = ys.float()
                y_sq = (y_f ** 2).sum(dim=1, keepdim=True)
                mu_sq = (mu_f ** 2).sum(dim=1, keepdim=True).transpose(1, 2)
                cross = torch.bmm(mu_f.transpose(1, 2), y_f)
                neg_cent = -0.5 * (y_sq + mu_sq - 2.0 * cross)
                attn = maximum_path_batch(neg_cent, x_lens, y_lens, mas_lib=mas_lib)

            dur_gt = attn.sum(dim=2)
            log_dur_gt = torch.log(dur_gt + 1.0) * x_mask

            attn_t = attn.to(mu_x.dtype)
            mu_y = torch.bmm(mu_x, attn_t) * y_mask
            h_cond = torch.bmm(h_text, attn_t) * y_mask

            prior_loss = (F.l1_loss(mu_y, ys, reduction="none") * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
            h_dur = (h_text.detach() + rate_e.detach().unsqueeze(2)) * x_mask.unsqueeze(1)
            dur_loss = model.dur_pred.compute_loss(log_dur_gt.float(), h_dur.float(), x_mask.unsqueeze(1).float())

            # Dahili 4-egri tahmincisi (h_cond.detach ile MAS dengesini bozmadan)
            c4_pred = model.curve_pred(h_cond.detach(), spk_e.detach(), rate_e.detach(), y_mask)
            curve_loss = (F.smooth_l1_loss(c4_pred, cs, reduction="none") * y_mask).sum() / (y_mask.sum() * 4.0 + 1e-6)

            t = torch.rand(B, device=device)
            t_b = t.view(B, 1, 1)
            x0 = torch.randn_like(ys)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_b) * x0 + t_b * ys
            u_t = ys - (1.0 - SIGMA_MIN) * x0

            if is_train:
                cfg_drop = (torch.rand(B, 1, 1, device=device) < 0.10).to(mu_y.dtype)
                mu_in = mu_y * (1.0 - cfg_drop)
                h_in = h_cond * (1.0 - cfg_drop)

                # Anti-leakage: kanal-bazli %25 dropout + tum egri %15 dropout + hafif gurultu
                ch_keep = (torch.rand(B, 4, 1, device=device) >= 0.25).to(mu_y.dtype)
                all_keep = (torch.rand(B, 1, 1, device=device) >= 0.15).to(mu_y.dtype)
                c4_mask = (ch_keep * all_keep * (1.0 - cfg_drop)).expand(B, 4, T)
                c4_in = (cs + 0.08 * torch.randn_like(cs)) * c4_mask
            else:
                mu_in, h_in = mu_y, h_cond
                c4_in = c4_pred.detach()  # Val sirasinda gercek cikarim kosulunu (pred_c4) olc!
                c4_mask = torch.ones((B, 4, T), device=device, dtype=mu_y.dtype)

            v_pred = model.decode_vel(x_t, t, mu_in, h_in, c4_in, c4_mask, spk_e, rate_e, y_mask)
            cfm_loss = (((v_pred - u_t) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)

            if T > 1:
                pair_m = y_mask[:, :, 1:] * y_mask[:, :, :-1]
                dv_pred = v_pred[:, :, 1:] - v_pred[:, :, :-1]
                du_t = u_t[:, :, 1:] - u_t[:, :, :-1]
                vel_loss = (F.l1_loss(dv_pred, du_t, reduction="none") * pair_m).sum() / (pair_m.sum() * 30.0 + 1e-6)
            else:
                vel_loss = torch.zeros((), device=device)

            loss = cfm_loss + 0.5 * prior_loss + 0.5 * dur_loss + 0.40 * curve_loss + 0.15 * vel_loss
        return loss, float(cfm_loss.item()), float(prior_loss.item()), float(dur_loss.item()), float(curve_loss.item()), float(vel_loss.item())

    ckpt_local = os.path.join(args.work_dir, args.ckpt_name)

    def save_ckpt(ep_num: int):
        torch.save({
            "version": "faz4_2_vocaloid_curves_4ch_ja_tr",
            "model_ema": best_state if best_state is not None else {k: v.cpu() for k, v in net_ema.state_dict().items()},
            "vocab": vocab,
            "m_mean": m_mean,
            "m_std": m_std,
            "m_lo": m_lo,
            "m_hi": m_hi,
            "c_mean": c_mean,
            "c_std": c_std,
            "sr_motor_tts": SR_MOTOR_TTS,
            "epoch": ep_num,
            "best_val": best_val,
        }, ckpt_local)

    for ep in range(1, args.epochs + 1):
        net_raw.train()
        sum_cfm = sum_pri = sum_dur = sum_crv = sum_vel = 0.0
        n_b = 0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss, c_l, p_l, d_l, cr_l, v_l = run_batch(*batch, net_raw, is_train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
            opt.step()
            update_ema(net_ema, net_raw, decay=0.9985)
            sum_cfm += c_l; sum_pri += p_l; sum_dur += d_l; sum_crv += cr_l; sum_vel += v_l
            n_b += 1
        sched.step()
        tr_cfm = sum_cfm / max(n_b, 1)
        tr_crv = sum_crv / max(n_b, 1)
        tr_dur = sum_dur / max(n_b, 1)
        tr_hist.append(tr_cfm)
        completed_ep = ep

        elapsed_m = (time.time() - t_train0) / 60.0
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or elapsed_m >= args.max_train_min:
            net_ema.eval()
            vc = vp = vd = vcr = vv = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in va_loader:
                    _, c_l, p_l, d_l, cr_l, v_l = run_batch(*batch, net_ema, is_train=False)
                    vc += c_l; vp += p_l; vd += d_l; vcr += cr_l; vv += v_l
                    vn += 1
            vc /= max(vn, 1); vp /= max(vn, 1); vd /= max(vn, 1); vcr /= max(vn, 1); vv /= max(vn, 1)
            v_tot = vc + 0.5 * vp + 0.5 * vd + 0.40 * vcr + 0.15 * vv
            va_eps.append(ep)
            va_hist.append(vc)
            mark = ""
            if v_tot < best_val:
                best_val = v_tot
                best_state = {k: v.detach().cpu().clone() for k, v in net_ema.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  F4.2 Ep {ep:3d}/{args.epochs} | TrCFM {tr_cfm:.4f} | Crv {tr_crv:.4f} | Dur {tr_dur:.4f} | "
                f"ValCFM {vc:.4f} | ValCrv {vcr:.4f} | {elapsed_m:.1f} dk{mark}",
                flush=True,
            )

        if args.backup_every_ep > 0 and ep % args.backup_every_ep == 0 and ep < args.epochs and best_state is not None:
            save_ckpt(ep)
            gd.upload_file(ckpt_local, args.drive_s3, args.ckpt_name)
            print(f"  [DRIVE YEDEK OK] Ep {ep} -> {args.drive_s3}/{args.ckpt_name}", flush=True)

        if elapsed_m >= args.max_train_min:
            print(f"  [SURE SINIRI] {elapsed_m:.1f} dk doldu, Ep {ep}'de kapatiliyor.", flush=True)
            break

    save_ckpt(completed_ep)
    gd.upload_file(ckpt_local, args.drive_s3, args.ckpt_name)
    print(f"[DRIVE MODEL OK] {args.drive_s3}/{args.ckpt_name} (Ep {completed_ep})", flush=True)

    # ==================== UCTAN-UCA VOCALOID EGRI DOGRULAMASI ====================
    if best_state is not None:
        net_ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net_ema.eval()

    flow_p = os.path.join(args.work_dir, "noriko_flow_v23_ep500.pt")
    bv_p = os.path.join(args.work_dir, "noriko_bigvgan_v2_ft_dalgazarf.pt")
    gd.download_file(args.drive_s3, "noriko_flow_v23_ep500.pt", flow_p)
    gd.download_file(args.drive_s3, "noriko_bigvgan_v2_ft_dalgazarf.pt", bv_p)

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

    style_rates = {"neutral": 14.5, "didactic": 12.2, "cheerful": 15.8, "calm_sad": 11.8}
    style_pauses = {"neutral": 1.0, "didactic": 1.20, "cheerful": 0.85, "calm_sad": 1.20}

    def f42_to_speech(ipa_l, we_a, lg_a, ac_a, tn_a, lang_id: int, spk_id: int, style: str, tag: str, custom_rate=None):
        ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
        s_rate = float(custom_rate) if custom_rate is not None else style_rates[style]
        p_scale = style_pauses[style]
        m100_n, d_list, c4_used = net_ema.synthesize_motor100(
            torch.from_numpy(ids).unsqueeze(0).to(device),
            torch.from_numpy(we_a).unsqueeze(0).to(device),
            torch.from_numpy(lg_a).unsqueeze(0).to(device),
            torch.from_numpy(ac_a).unsqueeze(0).to(device),
            torch.from_numpy(tn_a).unsqueeze(0).to(device),
            lang_id=lang_id, spk_id=spk_id, speaking_rate=s_rate,
            tok2id=tok2id, curve_modifier=make_vocaloid_style_modifier(style),
            steps=24, cfg_scale=1.5, length_scale=1.0, dur_temp=0.55, pause_scale=p_scale, seed=42,
        )
        m100 = np.clip(m100_n * m_std[:, None] + m_mean[:, None], m_lo[:, None], m_hi[:, None])
        m100 = apply_clean_silence_gate_pr(m100, d_list, ipa_l, float(m_lo[1]))

        n_400 = max(20, int(round(m100.shape[1] * (SR_VTL_DEFAULT / SR_MOTOR_TTS))))
        m400 = F.interpolate(
            torch.from_numpy(m100).unsqueeze(0), size=n_400, mode="linear", align_corners=False
        ).squeeze(0).numpy().T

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

        p_out = extract_f0_voicing_energy_female(wav_out, len(wav_out) // HOP_LENGTH)
        v_m = p_out[:, 2] > 0.5
        f0_vals = p_out[v_m, 0] if v_m.any() else np.array([0.0])
        f0_med = float(np.median(f0_vals))
        f0_std = float(np.std(f0_vals))
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(wav_out ** 2)) + 1e-8))
        return wav_out, c4_used, f0_med, f0_std, rms_db, round(len(wav_out) / float(SR), 2)

    tests = []

    # 1) JA Val (neutral)
    _, ja_val_txt, jv_ipa, jv_we, jv_lg, jv_ac, jv_tn, jv_rate = val0_raw
    w, _, f0m, f0s, rms, dur = f42_to_speech(jv_ipa, jv_we, jv_lg, jv_ac, jv_tn, 0, 0, "neutral", "f42_ja_val", custom_rate=jv_rate)
    write_wav_24k(os.path.join(args.out_dir, "f42_ja_val.wav"), w)
    tests.append(("f42_ja_val.wav", "ja", "neutral", ja_val_txt, w, f0m, f0s, rms, dur))

    # 2) TR + JA 4 Vocaloid Stili (Faz 4.1 v2 ile birebir ayni cumleler!)
    tr_txt = "Bugün önemli bir konuyu konuşacağız. Önce derin bir nefes al, sonra dikkatlice dinle; her şey düşündüğünden çok daha basit."
    ja_txt = "こんにちは、のりこです。今日はとても大切な話をします。ゆっくり聞いてくださいね。"
    tr_arrs = f34_items_to_arrays(tr_text_to_f34_with_wb(tr_txt), lead_tok="<sp>", trail_tok="<sil>")
    ja_arrs = f34_items_to_arrays(ja_text_to_f34_with_wb(ja_txt), lead_tok="<sp>", trail_tok="<sil>")

    for lang, l_id, txt, arrs in [("tr", 1, tr_txt, tr_arrs), ("ja", 0, ja_txt, ja_arrs)]:
        for st_nm in ["neutral", "didactic", "cheerful", "calm_sad"]:
            fn = f"f42_{lang}_{st_nm}.wav"
            w, _, f0m, f0s, rms, dur = f42_to_speech(*arrs, l_id, 0, st_nm, f"f42_{lang}_{st_nm}")
            write_wav_24k(os.path.join(args.out_dir, fn), w)
            tests.append((fn, lang, st_nm, txt, w, f0m, f0s, rms, dur))

    # Whisper-medium degerlendirmesi
    net_raw.cpu(); net_ema.cpu(); flow_net.cpu(); bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    results = {}
    for fn, lang, st_nm, ref_txt, wav, f0m, f0s, rms, dur in tests:
        w16 = resample_poly(wav, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        hyp = w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        results[fn] = {
            "lang": lang,
            "style": st_nm,
            "dur_s": dur,
            "f0_med_hz": round(f0m, 1),
            "f0_std_hz": round(f0s, 1),
            "rms_db": round(rms, 2),
            "buzz93_db": round(compute_buzz93_db(wav), 2),
            "cer_pct": round(char_error_rate(ref_txt, hyp) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, hyp) * 100.0, 2) if lang == "tr" else None,
            "hyp": hyp,
        }

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    axes[0].plot(range(1, len(tr_hist) + 1), tr_hist, color="#2563eb", lw=1.8, label="Train Motor CFM")
    axes[0].plot(va_eps, va_hist, "o-", color="#16a34a", lw=1.8, label="Val Motor CFM (pred_c4)")
    axes[0].set_title(f"Faz 4.2 Vocaloid 4-Egri [PIT,DYN,BRE,OPE] (Ep {completed_ep})")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("CFM Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    st_order = ["neutral", "didactic", "cheerful", "calm_sad"]
    x_pos = np.arange(len(st_order))
    tr_f0 = [results[f"f42_tr_{s}.wav"]["f0_med_hz"] for s in st_order]
    ja_f0 = [results[f"f42_ja_{s}.wav"]["f0_med_hz"] for s in st_order]
    tr_sd = [results[f"f42_tr_{s}.wav"]["f0_std_hz"] for s in st_order]
    ja_sd = [results[f"f42_ja_{s}.wav"]["f0_std_hz"] for s in st_order]
    axes[1].bar(x_pos - 0.18, tr_f0, width=0.34, yerr=tr_sd, capsize=4, label="TR F0", color="#2563eb", alpha=0.85)
    axes[1].bar(x_pos + 0.18, ja_f0, width=0.34, yerr=ja_sd, capsize=4, label="JA F0", color="#16a34a", alpha=0.85)
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(st_order)
    axes[1].set_title("Vocaloid 4-Egri Kontrollu Cikti F0 Medyan ± Std")
    axes[1].set_ylabel("F0 (Hz)"); axes[1].legend(); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "faz4_2_vocaloid_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 4.2 (Yol 3): Vocaloid 4-Egrili [PIT,DYN,BRE,OPE] Donusturucu + CurvePredictor",
        "gpu": gpu_name,
        "vocab_size": len(vocab),
        "epochs_completed": completed_ep,
        "best_val_loss": round(float(best_val), 4),
        "ckpt_name": args.ckpt_name,
        "elapsed_min": round((time.time() - t_train0) / 60.0, 1),
        "tests": results,
    }
    with open(os.path.join(args.out_dir, "faz4_2_vocaloid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    tar_p = os.path.join(args.work_dir, "faz4_2_vocaloid_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in sorted(os.listdir(args.out_dir)):
            tf.add(os.path.join(args.out_dir, fn), arcname=fn)
    gd.upload_file(tar_p, args.drive_s3, "faz4_2_vocaloid_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/faz4_2_vocaloid_media.tar.gz", flush=True)


if __name__ == "__main__":
    main()
