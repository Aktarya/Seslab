#!/usr/bin/env python3
"""
Seslab Faz 3.3: Cok Dilli (JA 20h + TR 5h) + 3 Akustik Durak (<sp>, <sil>, <breath>)
+ Dagilim Koruyan Flow Duration Predictor + Faktorize Konusmaci (spk_id) IPA -> 30-Motor TTS

Yenilikler (Faz 3.2 -> Faz 3.3):
  1) 3 Ayri Akustik Durak Sinifi:
     - <sp>     : Kisa obek/virgul duragi (60-180 ms)
     - <sil>    : Tam sessizlik / cumle sonu (200+ ms, glottis kapali)
     - <breath> : Nefes alma (voicing=0, orta-yuksek ZCR/hava akisi, 80-450 ms)
     Egitim verisindeki gercek 24 kHz ses dalgalarindan otomatik etiketlenir.
  2) Dagilim Koruyan 1D Flow-Matching Duration Predictor:
     - MSE ortalamasina sikisma (metronom) sorununu cozer.
     - Inferansta length_scale, dur_temp ve pause_scale ile dogrudan ritim kontrolu sunar.
  3) Cok Dilli (JA + TR) & Faktorize Konusmaci Mimarisi:
     - 5 saatlik Turkce sesler (dataset-5h-v21) Noriko W3'ten gecirilerek Noriko 30-motor uzayina
       cevrilir + Whisper-large-v3-turbo (TR) + deterministik TR G2P ile tam Turkce IPA (/l,v,ɯ,ø,y,ʃ,ʒ,tʃ,dʒ,ː/)
       cikarilir ve Drive'a onbelleklenir (tr_5h_noriko_tts_cache.pt).
     - Fonem Kodlayici konusmacidan bagimsiz (dil + evrensel IPA ogrenir);
       30-Motor Dekoderi spk_id (0=Noriko Kadin, 1=TR Erkek) kosulludur.
     - Inferansta Turkce IPA + lang=TR + spk=0 (Noriko) verilerek Noriko'nun dogal kadin
       ses yolundan aksansiz, akici Turkce + Japonca sentezlenir.
"""

import os
import sys
import io
import re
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
from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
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
from train_noriko_step3_tts_motor import (
    SR_MOTOR_TTS,
    _load_mas_lib,
    maximum_path_batch,
    SinusoidalPosEnc,
    TimeEmb,
    AdaConvNeXtBlock,
    align_rms,
)

PAUSE_TOKENS = ("<sp>", "<sil>", "<breath>")
WB_MARK = "<wb>"


# ==================== TURKCE & JAPONCA EVRENSEL IPA G2P ====================
_TR_CHAR_MAP = {
    "a": "a", "e": "e", "ı": "ɯ", "i": "i", "o": "o", "ö": "ø", "u": "u", "ü": "y",
    "â": "a", "î": "i", "û": "u",
    "b": "b", "c": "dʒ", "ç": "tʃ", "d": "d", "f": "f", "g": "g", "h": "h",
    "j": "ʒ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "r": "ɾ",
    "s": "s", "ş": "ʃ", "t": "t", "v": "v", "y": "j", "z": "z",
}


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def tr_to_ipa_with_wb(text: str):
    """Turkce metni evrensel IPA + noktalama (<sp>/<sil>) + kelime siniri (<wb>) dizisine cevirir."""
    s = tr_lower(text or "")
    out = []
    for ch in s:
        if ch in ",;:—–-":
            if out and out[-1] not in ("<sp>", "<sil>", "<breath>"):
                out.append("<sp>")
        elif ch in ".?!…":
            if out and out[-1] not in ("<sp>", "<sil>", "<breath>"):
                out.append("<sil>")
        elif ch.isspace():
            if out and out[-1] not in (WB_MARK, "<sp>", "<sil>", "<breath>"):
                out.append(WB_MARK)
        elif ch == "ğ":
            if out and out[-1] in ("a", "e", "ɯ", "i", "o", "ø", "u", "y"):
                out.append("ː")
        elif ch in _TR_CHAR_MAP:
            out.append(_TR_CHAR_MAP[ch])
    # Temizle
    while out and out[0] == WB_MARK:
        out.pop(0)
    while out and out[-1] == WB_MARK:
        out.pop()
    return out


def ja_to_ipa_with_wb(text: str):
    """Japonca metni noktalama duyarli (<sp>/<sil>) evrensel IPA + <wb> dizisine cevirir."""
    s = (text or "").strip()
    if not s:
        return []
    parts = re.split(r"([、,。\.？！?!\s]+)", s)
    out = []
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"[、,]+", p):
            if out and out[-1] not in ("<sp>", "<sil>"):
                out.append("<sp>")
        elif re.fullmatch(r"[。\.？！?!]+", p):
            if out and out[-1] not in ("<sp>", "<sil>"):
                out.append("<sil>")
        elif p.isspace():
            if out and out[-1] not in (WB_MARK, "<sp>", "<sil>"):
                out.append(WB_MARK)
        else:
            toks = ja_to_ipa_tokens(p)
            for t in toks:
                if t == "<pau>":
                    if out and out[-1] not in ("<sp>", "<sil>"):
                        out.append("<sp>")
                else:
                    out.append(t)
            if out and out[-1] not in (WB_MARK, "<sp>", "<sil>"):
                out.append(WB_MARK)
    while out and out[0] == WB_MARK:
        out.pop(0)
    while out and out[-1] == WB_MARK:
        out.pop()
    return out


# ==================== AKUSTIK DURAK & NEFES (<sp>/<sil>/<breath>) TESPITI ====================
def inject_acoustic_pauses_and_breaths(wav24: np.ndarray, ipa_wb: list, sr: int = SR):
    """
    24 kHz gercek ses dalgasindan sessizlik, kisa durak ve nefes alma araliklarini tespit edip
    <sp>, <sil>, <breath> tokenlarini IPA dizisinin uygun noktalarina yerlestirir.
    """
    if len(ipa_wb) == 0:
        return []

    hop = int(round(sr / SR_MOTOR_TTS))  # 240 ornek = 10 ms
    n_fr = len(wav24) // hop
    if n_fr < 15:
        clean = [t for t in ipa_wb if t != WB_MARK]
        return ["<sil>"] + clean + ["<sil>"]

    frames = wav24[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    rms_db = 20.0 * np.log10(rms + 1e-7)
    peak_db = float(np.percentile(rms_db, 92))
    # Zero-crossing rate (nefes/hava akisi yuksek ZCR + dusuk-orta enerji verir)
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0, axis=1)

    # Konusma disi maske
    non_speech = (rms_db < max(peak_db - 24.0, -40.0)) | (rms_db < -38.0)

    # Ardisik konusma disi bloklari bul
    segs = []
    i = 0
    while i < n_fr:
        if non_speech[i]:
            j = i
            while j < n_fr and non_speech[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1

    def classify_seg(s_i: int, e_i: int) -> str:
        dur = e_i - s_i
        med_db = float(np.median(rms_db[s_i:e_i]))
        mean_zcr = float(np.mean(zcr[s_i:e_i]))
        # Nefes alma: 80-550 ms, dijital sessizlikten canli (-42..-18 dB), yuksek ZCR (>0.10)
        if 8 <= dur <= 55 and -42.0 <= med_db <= -18.0 and mean_zcr >= 0.10:
            return "<breath>"
        if dur >= 20:
            return "<sil>"
        return "<sp>"

    # Baslangic ve bitis sinirlari
    lead_tok = "<sil>"
    trail_tok = "<sil>"
    speech_start = 0
    speech_end = n_fr

    if segs and segs[0][0] == 0:
        s0, e0 = segs[0]
        speech_start = e0
        if e0 - s0 >= 8:
            # Baslangicta nefes var mi? (son 350 ms'ye bak)
            sub_s = max(s0, e0 - 35)
            lead_tok = classify_seg(sub_s, e0)
            if lead_tok == "<sp>":
                lead_tok = "<sil>"
        segs = segs[1:]

    if segs and segs[-1][1] == n_fr:
        s1, e1 = segs[-1]
        speech_end = s1
        segs = segs[:-1]

    speech_span = max(1, speech_end - speech_start)

    # Ic duraklari / nefesleri sec (>= 110 ms = 11 kare)
    internal_events = []
    for s_i, e_i in segs:
        dur = e_i - s_i
        if dur < 11:
            continue
        tok = classify_seg(s_i, e_i)
        mid = 0.5 * (s_i + e_i)
        frac = (mid - speech_start) / float(speech_span)
        if 0.06 <= frac <= 0.94:
            internal_events.append((frac, tok))

    # IPA dizisinde kelime sinirlarini ve mevcut duraklari bul
    tokens = list(ipa_wb)
    n_tok = len(tokens)
    wb_indices = [idx for idx, t in enumerate(tokens) if t == WB_MARK]
    pau_indices = [idx for idx, t in enumerate(tokens) if t in PAUSE_TOKENS]

    # Ic olaylari en yakin durak veya kelime sinirina isle
    inserts = []  # (idx, tok)
    for frac, tok in internal_events:
        target_idx = int(round(frac * (n_tok - 1)))
        # Yakinda mevcut bir durak varsa onu guncelle (ciftleme olmasin)
        near_pau = [p for p in pau_indices if abs(p - target_idx) <= max(3, int(0.12 * n_tok))]
        if near_pau:
            best_p = min(near_pau, key=lambda p: abs(p - target_idx))
            if tok == "<breath>" or (tok == "<sil>" and tokens[best_p] == "<sp>"):
                tokens[best_p] = tok
            continue
        # Yakinda kelime siniri varsa oraya koy
        if wb_indices:
            best_wb = min(wb_indices, key=lambda w: abs(w - target_idx))
            if abs(best_wb - target_idx) <= max(5, int(0.18 * n_tok)):
                tokens[best_wb] = tok
                pau_indices.append(best_wb)
                wb_indices.remove(best_wb)
                continue
        # Kelime siniri yoksa (or. noktalama/bosluksuz Japonca) orantili noktaya ekle
        inserts.append((target_idx, tok))

    for idx, tok in sorted(inserts, key=lambda x: x[0], reverse=True):
        if 0 < idx < len(tokens) and tokens[idx] not in PAUSE_TOKENS and tokens[idx - 1] not in PAUSE_TOKENS:
            tokens.insert(idx, tok)

    # <wb> isaretlerini temizle, ardisik duraklari tekillestir
    final_toks = [lead_tok]
    for t in tokens:
        if t == WB_MARK:
            continue
        if t in PAUSE_TOKENS and final_toks and final_toks[-1] in PAUSE_TOKENS:
            # Daha guclu olani tut (<breath> > <sil> > <sp>)
            prio = {"<sp>": 1, "<sil>": 2, "<breath>": 3}
            if prio[t] > prio[final_toks[-1]]:
                final_toks[-1] = t
            continue
        final_toks.append(t)

    if final_toks[-1] in PAUSE_TOKENS:
        final_toks[-1] = trail_tok
    else:
        final_toks.append(trail_tok)
    return final_toks


# ==================== 1D FLOW-MATCHING DURATION PREDICTOR ====================
class FlowDurationPredictor(nn.Module):
    """
    Dagilim koruyan 1D Conditional Flow-Matching Sure Tahmincisi.
    MSE ortalamasina sikisma yerine her fonemin dogal kisa/uzun sure dagilimini ogrenir.
    """
    def __init__(self, cond_dim: int = 256, hid_dim: int = 192, n_layers: int = 4):
        super().__init__()
        self.time_emb = TimeEmb(hid_dim)
        self.in_proj = nn.Conv1d(1 + cond_dim, hid_dim, 1)
        self.blocks = nn.ModuleList([
            AdaConvNeXtBlock(hid_dim, kernel_size=3, dilation=d) for d in [1, 2, 1, 2][:n_layers]
        ])
        self.out_norm = nn.GroupNorm(8, hid_dim)
        self.out_proj = nn.Conv1d(hid_dim, 1, 1)
        # Yardimci ortalama kafasi (erken epochlarda MAS + egitim istikrari icin)
        self.mean_head = nn.Sequential(
            nn.Conv1d(cond_dim, hid_dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hid_dim, 1, 1),
        )

    def predict_vel(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor):
        # z_t: [B, 1, L], cond: [B, C, L], mask: [B, 1, L]
        t_e = self.time_emb(t)
        h = self.in_proj(torch.cat([z_t, cond], dim=1)) * mask
        for blk in self.blocks:
            h = blk(h, t_e) * mask
        return self.out_proj(F.silu(self.out_norm(h))) * mask

    def compute_loss(self, target_log_dur: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor):
        # target_log_dur: [B, L], cond: [B, C, L], mask: [B, 1, L]
        B = target_log_dur.shape[0]
        x1 = target_log_dur.unsqueeze(1)  # [B, 1, L]
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        t_b = t.view(B, 1, 1)
        x_t = (1.0 - (1.0 - SIGMA_MIN) * t_b) * x0 + t_b * x1
        u_t = x1 - (1.0 - SIGMA_MIN) * x0
        v_pred = self.predict_vel(x_t, t, cond, mask)
        cfm_loss = (((v_pred - u_t) ** 2) * mask).sum() / (mask.sum() + 1e-6)
        mean_pred = self.mean_head(cond) * mask
        aux_loss = (F.l1_loss(mean_pred, x1, reduction="none") * mask).sum() / (mask.sum() + 1e-6)
        return cfm_loss + 0.25 * aux_loss

    @torch.inference_mode()
    def sample(self, cond: torch.Tensor, mask: torch.Tensor, steps: int = 8, temp: float = 0.65, seed: int = 42):
        gen = torch.Generator(device=cond.device).manual_seed(seed)
        x = torch.randn((cond.shape[0], 1, cond.shape[2]), device=cond.device, generator=gen) * temp
        ts = torch.linspace(0.0, 1.0, steps + 1, device=cond.device)
        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            tm = 0.5 * (t0 + t1)
            t0_b = torch.full((cond.shape[0],), float(t0), device=cond.device)
            tm_b = torch.full((cond.shape[0],), float(tm), device=cond.device)
            v0 = self.predict_vel(x, t0_b, cond, mask)
            xm = x + 0.5 * dt * v0
            vm = self.predict_vel(xm, tm_b, cond, mask)
            x = x + dt * vm
        return (x * mask).squeeze(1)  # [B, L]


# ==================== COK DILLI FAKTORIZE IPA -> 30-MOTOR TTS ====================
class MultilingualMotorTTS(nn.Module):
    def __init__(self, vocab_size: int, n_langs: int = 2, n_spks: int = 2,
                 enc_dim: int = 256, enc_layers: int = 6, dec_dim: int = 384, dec_layers: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, enc_dim, padding_idx=0)
        self.lang_emb = nn.Embedding(n_langs, enc_dim)
        self.spk_emb = nn.Embedding(n_spks, enc_dim)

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

        # Konusmaciya duyarli prior motor (MAS hizalamasi icin) — ama h_text konusmacidan bagimsiz!
        self.spk_prior_proj = nn.Linear(enc_dim, enc_dim)
        self.proj_mu = nn.Conv1d(enc_dim, 30, 1)

        # Dagilim koruyan 1D Flow Sure Tahmincisi (h_text + lang_emb ile kosullu)
        self.dur_pred = FlowDurationPredictor(cond_dim=enc_dim, hid_dim=192, n_layers=4)

        # 30-Motor Flow-Matching Dekoderi (spk_emb sadece burada!)
        self.time_emb = TimeEmb(dec_dim)
        self.spk_dec_proj = nn.Linear(enc_dim, dec_dim)
        self.in_proj = nn.Conv1d(30 + 30 + enc_dim, dec_dim, 1)
        dilations = [1, 2, 4, 1, 2, 4, 1, 2][:dec_layers]
        self.blocks = nn.ModuleList([AdaConvNeXtBlock(dec_dim, kernel_size=7, dilation=d) for d in dilations])
        self.out_norm = nn.GroupNorm(8, dec_dim)
        self.out_proj = nn.Conv1d(dec_dim, 30, 1)

    def encode_text(self, x_ids: torch.Tensor, x_lens: torch.Tensor, lang_ids: torch.Tensor, spk_ids: torch.Tensor):
        B, L = x_ids.shape
        x_mask = (torch.arange(L, device=x_ids.device)[None, :] < x_lens[:, None]).float()  # [B, L]
        l_e = self.lang_emb(lang_ids)  # [B, C]
        s_e = self.spk_emb(spk_ids)    # [B, C]

        h = self.emb(x_ids) * math.sqrt(self.emb.embedding_dim) + l_e.unsqueeze(1)
        h = h + self.pre_conv(h.transpose(1, 2)).transpose(1, 2)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=(x_mask < 0.5))
        h = self.enc_norm(h).transpose(1, 2) * x_mask.unsqueeze(1)  # [B, C, L] (konusmacidan bagimsiz!)

        # Prior motor tahmini konusmaci ofsetiyle hizalanir
        h_prior = h + self.spk_prior_proj(s_e).unsqueeze(2)
        mu_x = self.proj_mu(h_prior) * x_mask.unsqueeze(1)  # [B, 30, L]
        return h, mu_x, x_mask, s_e

    def decode_vel(self, x_t: torch.Tensor, t: torch.Tensor, mu_y: torch.Tensor,
                   h_cond: torch.Tensor, spk_e: torch.Tensor, y_mask: torch.Tensor):
        t_e = self.time_emb(t) + self.spk_dec_proj(spk_e)
        h = self.in_proj(torch.cat([x_t, mu_y, h_cond], dim=1)) * y_mask
        for blk in self.blocks:
            h = blk(h, t_e) * y_mask
        return self.out_proj(F.silu(self.out_norm(h))) * y_mask

    @torch.inference_mode()
    def synthesize_motor100(
        self, x_ids: torch.Tensor, lang_id: int, spk_id: int,
        pause_id_mins: dict, steps: int = 24, cfg_scale: float = 1.5,
        length_scale: float = 1.0, dur_temp: float = 0.65, pause_scale: float = 1.0, seed: int = 42
    ):
        device = x_ids.device
        L = x_ids.shape[1]
        x_lens = torch.tensor([L], device=device, dtype=torch.long)
        l_t = torch.tensor([lang_id], device=device, dtype=torch.long)
        s_t = torch.tensor([spk_id], device=device, dtype=torch.long)
        h_text, mu_x, x_mask, spk_e = self.encode_text(x_ids, x_lens, l_t, s_t)

        log_dur = self.dur_pred.sample(h_text, x_mask.unsqueeze(1), steps=8, temp=dur_temp, seed=seed)
        raw_dur = (torch.exp(torch.clamp(log_dur, 0.0, 5.2)) - 1.0) * length_scale
        d_list = []
        ids_list = x_ids[0].tolist()
        for idx, tid in enumerate(ids_list):
            d_val = float(raw_dur[0, idx].item())
            if tid in pause_id_mins:
                d_val = max(d_val * pause_scale, float(pause_id_mins[tid]))
            d_list.append(max(1, int(round(d_val))))

        T = sum(d_list)
        idx_map = []
        for l_i, d_i in enumerate(d_list):
            idx_map.extend([l_i] * d_i)
        idx_t = torch.tensor(idx_map, device=device, dtype=torch.long)
        mu_y = mu_x[:, :, idx_t]      # [1, 30, T]
        h_cond = h_text[:, :, idx_t]  # [1, C, T]
        y_mask = torch.ones((1, 1, T), device=device)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, 30, T), device=device, generator=gen)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
        z_mu = torch.zeros_like(mu_y)
        z_h = torch.zeros_like(h_cond)

        for i in range(steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            tm = 0.5 * (t0 + t1)
            t0_b = torch.full((1,), float(t0), device=device)
            tm_b = torch.full((1,), float(tm), device=device)

            vc0 = self.decode_vel(x, t0_b, mu_y, h_cond, spk_e, y_mask)
            if cfg_scale > 1.0:
                vu0 = self.decode_vel(x, t0_b, z_mu, z_h, spk_e, y_mask)
                v0 = vu0 + cfg_scale * (vc0 - vu0)
            else:
                v0 = vc0
            xm = x + 0.5 * dt * v0

            vcm = self.decode_vel(xm, tm_b, mu_y, h_cond, spk_e, y_mask)
            if cfg_scale > 1.0:
                vum = self.decode_vel(xm, tm_b, z_mu, z_h, spk_e, y_mask)
                vm = vum + cfg_scale * (vcm - vum)
            else:
                vm = vcm
            x = x + dt * vm

        return x.squeeze(0).cpu().numpy(), d_list  # [30, T], [L]


# ==================== VERI SETI ====================
class MultilingualTTSDataset(Dataset):
    def __init__(self, items, m_mean: np.ndarray, m_std: np.ndarray):
        self.items = items  # (cid, ids[L], m100[30, T], lang_id, spk_id)
        self.m_mean = m_mean[:, None]
        self.m_std = m_std[:, None]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, ids, m100, lang_id, spk_id = self.items[idx]
        m_n = (m100 - self.m_mean) / self.m_std
        return (
            torch.from_numpy(ids.astype(np.int64)),
            torch.from_numpy(m_n.astype(np.float32)),
            int(lang_id),
            int(spk_id),
        )


def collate_multi(batch):
    B = len(batch)
    x_lens = torch.tensor([b[0].shape[0] for b in batch], dtype=torch.long)
    y_lens = torch.tensor([b[1].shape[1] for b in batch], dtype=torch.long)
    lang_ids = torch.tensor([b[2] for b in batch], dtype=torch.long)
    spk_ids = torch.tensor([b[3] for b in batch], dtype=torch.long)
    L_max = int(x_lens.max().item())
    T_max = int(y_lens.max().item())
    xs = torch.zeros((B, L_max), dtype=torch.long)
    ys = torch.zeros((B, 30, T_max), dtype=torch.float32)
    for i, (x, y, _, _) in enumerate(batch):
        xs[i, :x.shape[0]] = x
        ys[i, :, :y.shape[1]] = y
    return xs, x_lens, ys, y_lens, lang_ids, spk_ids


# ==================== 5H TURKCE VERI HAZIRLIGI (NORIKO W3 + WHISPER-TURBO) ====================
def prepare_or_load_tr5h_cache(gd, work_dir: str, drive_tr_cache_dir: str, drive_w3_dir: str,
                               repo: str, device: torch.device):
    cache_name = "tr_5h_noriko_tts_cache.pt"
    local_cache = os.path.join(work_dir, cache_name)

    try:
        gd.download_file(drive_tr_cache_dir, cache_name, local_cache)
        if os.path.isfile(local_cache) and os.path.getsize(local_cache) > 1_000_000:
            data = torch.load(local_cache, map_location="cpu", weights_only=False)
            print(f"[TR CACHE OK] Drive'dan yuklendi: {len(data)} Turkce klip", flush=True)
            return data
    except Exception as e:
        print(f"[TR CACHE] Drive'da hazir onbellek yok ({e}), sifirdan cikariliyor...", flush=True)

    t0 = time.time()
    tr_dir = os.path.join(work_dir, "tr_5h_raw")
    os.makedirs(tr_dir, exist_ok=True)

    # 1) Tam 5 saatlik Turkce veri seti (dataset-5h: 5 parca) indir
    npz_list = []
    for part in range(5):
        fn = f"seslab_5h_chunk_{part}.tar.gz"
        url = f"https://github.com/{repo}/releases/download/dataset-5h/{fn}"
        tp = os.path.join(tr_dir, fn)
        subprocess.check_call(["curl", "-sSL", "--retry", "3", "-o", tp, url])
        with tarfile.open(tp, "r:gz") as tf:
            for mem in tf.getmembers():
                if not mem.name.endswith(".npz"):
                    continue
                cid = os.path.splitext(os.path.basename(mem.name))[0]
                raw = tf.extractfile(mem).read()
                d = np.load(io.BytesIO(raw))
                if "real_int16" in d:
                    wav24 = d["real_int16"].astype(np.float32) / 32768.0
                elif "real_wav" in d:
                    wav24 = d["real_wav"].astype(np.float32)
                elif "wav" in d:
                    wav24 = d["wav"].astype(np.float32)
                else:
                    continue
                dur_s = len(wav24) / float(SR)
                if 1.0 <= dur_s <= 14.5:
                    npz_list.append((cid, wav24))
        os.remove(tp)
    print(f"[TR 5H] {len(npz_list)} klip indirildi ({(time.time()-t0):.1f} sn)", flush=True)

    # 2) Noriko W3 ile 400.909 Hz -> 100 Hz motor30 cikar
    w3_p = os.path.join(work_dir, "noriko_tensortract_v2_1_400hz.pt")
    if not os.path.isfile(w3_p):
        gd.download_file(drive_w3_dir, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    ck_w3 = torch.load(w3_p, map_location=device, weights_only=False)
    w3_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device).eval()
    w3_net.load_state_dict(ck_w3["state_dict"])
    w3_mean = np.asarray(ck_w3["m_mean"], dtype=np.float32)
    w3_std = np.asarray(ck_w3["m_std"], dtype=np.float32)
    w3_lo = np.asarray(ck_w3["lo_30"], dtype=np.float32)
    w3_hi = np.asarray(ck_w3["hi_30"], dtype=np.float32)
    sr_vtl_w3 = float(ck_w3.get("sr_vtl", SR_VTL_DEFAULT))
    del ck_w3

    motors_100 = []
    with torch.inference_mode():
        for idx, (cid, wav24) in enumerate(npz_list):
            n_vtl = max(10, int(round(len(wav24) * (sr_vtl_w3 / float(SR)))))
            mel4, rms4 = compute_400hz_audio_feats(wav24, n_vtl, sr_vtl_w3)
            lr4 = ((np.log(rms4.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
            f81 = np.concatenate([mel4.astype(np.float32), lr4], axis=0)  # [81, T_400]
            x = torch.from_numpy(f81).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_n = w3_net(x).squeeze(0).float().cpu().numpy()  # [30, T_400]
            mp400 = np.clip(pred_n * w3_std[:, None] + w3_mean[:, None], w3_lo[:, None], w3_hi[:, None]).T.astype(np.float32)
            t100 = max(12, int(round(mp400.shape[0] * (SR_MOTOR_TTS / sr_vtl_w3))))
            m100 = F.interpolate(
                torch.from_numpy(mp400.T).unsqueeze(0), size=t100, mode="linear", align_corners=False
            ).squeeze(0).numpy().astype(np.float16)  # [30, T_100]
            motors_100.append(m100)
    del w3_net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[TR W3 OK] {len(motors_100)} klip Noriko-uzayi motor30 cikarildi ({(time.time()-t0):.1f} sn)", flush=True)

    # 3) Batched Whisper-large-v3-turbo ile Turkce transkript (noktalamali!)
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
    w_id = "openai/whisper-large-v3-turbo"
    w_proc = AutoProcessor.from_pretrained(w_id)
    w_mod = AutoModelForSpeechSeq2Seq.from_pretrained(
        w_id, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device).eval()

    texts = []
    bs = 32
    for i in range(0, len(npz_list), bs):
        batch_w16 = [resample_poly(w, 2, 3).astype(np.float32) for _, w in npz_list[i : i + bs]]
        inp = w_proc(batch_w16, sampling_rate=16000, return_tensors="pt", padding=True).input_features
        inp = inp.to(device=device, dtype=w_mod.dtype)
        with torch.inference_mode():
            gen_ids = w_mod.generate(inp, language="tr", task="transcribe", max_new_tokens=160)
        decoded = w_proc.batch_decode(gen_ids, skip_special_tokens=True)
        texts.extend([t.strip() for t in decoded])
        if (i // bs) % 20 == 0:
            print(f"  [TR Whisper] {min(i + bs, len(npz_list))}/{len(npz_list)} ({(time.time()-t0):.0f} sn)", flush=True)
    del w_mod, w_proc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4) TR G2P + gercek akustik <sp>/<sil>/<breath> etiketleme
    tr_records = []
    for (cid, wav24), m100, txt in zip(npz_list, motors_100, texts):
        ipa_wb = tr_to_ipa_with_wb(txt)
        if len([t for t in ipa_wb if t != WB_MARK]) < 5:
            continue
        ipa_full = inject_acoustic_pauses_and_breaths(wav24, ipa_wb, sr=SR)
        tr_records.append({
            "cid": cid,
            "text": txt,
            "ipa": ipa_full,
            "motor100_fp16": m100,
        })

    torch.save(tr_records, local_cache)
    gd.upload_file(local_cache, drive_tr_cache_dir, cache_name)
    print(f"[TR CACHE KAYDEDILDI] {len(tr_records)} klip -> {drive_tr_cache_dir}/{cache_name} ({(time.time()-t0):.1f} sn)", flush=True)
    return tr_records


# ==================== ANA EGITIM & DOGRULAMA ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/f33_multi_tts")
    parser.add_argument("--out-dir", default="/content/f33_multi_tts_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-tr-cache", default="Projeler/Seslab/datasets/dataset-5h-tr-noriko-motor100")
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--ipa-json", default="noriko_20h_ipa_transcripts.json")
    parser.add_argument("--ckpt-name", default="noriko_tts_f33_multilingual_ja_tr.pt")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train-min", type=float, default=150.0)
    parser.add_argument("--backup-every-ep", type=int, default=20)
    parser.add_argument("--tr-oversample", type=int, default=8)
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
    print(f"=== FAZ 3.3: COK DILLI (JA+TR) + 3 DURAK + FLOW DURATION TTS | GPU: {gpu_name} ===", flush=True)

    mas_lib = _load_mas_lib(args.work_dir)
    print(f"[MAS] Hizli C kutuphanesi: {'AKTIF (gcc -O3)' if mas_lib is not None else 'Python fallback'}", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) 5 saatlik Turkce Noriko-uzayi cache hazirla veya indir
    tr_records = prepare_or_load_tr5h_cache(
        gd, args.work_dir, args.drive_tr_cache, args.drive_w3, args.repo, device
    )

    # 2) Noriko 20h JA IPA Transkript + 14 shard + val oku ve akustik <sp>/<sil>/<breath> ekle
    ipa_p = os.path.join(args.work_dir, args.ipa_json)
    gd.download_file(args.drive_src, args.ipa_json, ipa_p)
    with open(ipa_p, "r", encoding="utf-8") as f:
        ja_recs = json.load(f)["records"]

    t_prep = time.time()
    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)

    ja_raw_train = []  # (cid, ipa_list, m100)
    ja_raw_val = []
    val0_raw = None
    ja_dropped = 0
    breath_cnt_ja = 0

    for sh in [f"noriko_init_vtl_shard_{i:03d}.tar" for i in range(14)] + ["noriko_init_vtl_val.tar"]:
        is_val = ("val" in sh)
        tp = os.path.join(tar_dir, sh)
        gd.download_file(args.drive_src, sh, tp)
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
                mp = d["motor30"].astype(np.float32)  # [T_400, 30]
                wav24 = d["real_wav"].astype(np.float32) / 32768.0
                dur_s = mp.shape[0] / SR_VTL_DEFAULT
                if dur_s < 0.6 or dur_s > 18.0:
                    continue

                # Noktalama + gercek akustik <sp>/<sil>/<breath>
                txt = rec.get("ja_text", "") or rec.get("text", "")
                ipa_wb = ja_to_ipa_with_wb(txt) if txt else list(rec["ipa"])
                ipa_full = inject_acoustic_pauses_and_breaths(wav24, ipa_wb, sr=SR)

                # Hijyen filtresi (duraklar haric fonem/sn)
                n_ph = sum(1 for t in ipa_full if t not in PAUSE_TOKENS)
                rate = n_ph / max(dur_s, 0.1)
                if not is_val and (rate < 5.0 or rate > 26.0 or n_ph < 4):
                    ja_dropped += 1
                    continue

                if "<breath>" in ipa_full:
                    breath_cnt_ja += 1

                t_100 = max(12, int(round(mp.shape[0] * (SR_MOTOR_TTS / SR_VTL_DEFAULT))))
                m100 = F.interpolate(
                    torch.from_numpy(mp.T).unsqueeze(0), size=t_100, mode="linear", align_corners=False
                ).squeeze(0).numpy().astype(np.float32)

                if len(ipa_full) >= t_100 - 2:
                    continue

                if is_val:
                    ja_raw_val.append((cid, ipa_full, m100))
                    if val0_raw is None or cid == "noriko_val_00001":
                        val0_raw = (cid, txt, ipa_full, m100, wav24)
                else:
                    ja_raw_train.append((cid, ipa_full, m100))
        os.remove(tp)

    # TR hijyen + train/val bolumu
    tr_raw_train = []
    tr_raw_val = []
    tr_dropped = 0
    breath_cnt_tr = 0
    for rec in tr_records:
        m100 = rec["motor100_fp16"].astype(np.float32)
        ipa_full = rec["ipa"]
        dur_s = m100.shape[1] / SR_MOTOR_TTS
        n_ph = sum(1 for t in ipa_full if t not in PAUSE_TOKENS)
        rate = n_ph / max(dur_s, 0.1)
        if rate < 4.5 or rate > 25.0 or n_ph < 5 or len(ipa_full) >= m100.shape[1] - 2:
            tr_dropped += 1
            continue
        if "<breath>" in ipa_full:
            breath_cnt_tr += 1
        if len(tr_raw_val) < 20 and (hash(rec["cid"]) % 100 == 0):
            tr_raw_val.append((rec["cid"], ipa_full, m100))
        else:
            tr_raw_train.append((rec["cid"], ipa_full, m100))

    # Birlesik evrensel IPA sozlugu
    tok_set = set(PAUSE_TOKENS) | set(_TR_CHAR_MAP.values()) | {"ː"}
    for _, ipa_l, _ in ja_raw_train + ja_raw_val + tr_raw_train + tr_raw_val:
        tok_set.update(ipa_l)
    vocab = ["<pad>", "<unk>"] + sorted(tok_set)
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id["<unk>"]

    print(
        f"[VERI HAZIR] JA: {len(ja_raw_train)} tr / {len(ja_raw_val)} val (elendi={ja_dropped}, nefesli={breath_cnt_ja}) | "
        f"TR: {len(tr_raw_train)} tr / {len(tr_raw_val)} val (elendi={tr_dropped}, nefesli={breath_cnt_tr}) | "
        f"Vocab: {len(vocab)} token ({(time.time()-t_prep):.1f} sn)",
        flush=True,
    )

    # Motor30 normalizasyon istatistikleri (Noriko + TR birlikte)
    s1 = np.zeros(30, dtype=np.float64)
    s2 = np.zeros(30, dtype=np.float64)
    m_lo = np.full(30, 1e9, dtype=np.float32)
    m_hi = np.full(30, -1e9, dtype=np.float32)
    n_tot = 0
    for _, _, m in ja_raw_train + tr_raw_train:
        s1 += m.sum(axis=1)
        s2 += (m ** 2).sum(axis=1)
        m_lo = np.minimum(m_lo, m.min(axis=1))
        m_hi = np.maximum(m_hi, m.max(axis=1))
        n_tot += m.shape[1]
    m_mean = (s1 / max(n_tot, 1)).astype(np.float32)
    m_std = np.maximum(np.sqrt(np.maximum(s2 / max(n_tot, 1) - m_mean ** 2, 1e-8)), 1e-4).astype(np.float32)

    def encode_items(raw_list, lang_id: int, spk_id: int):
        out = []
        for cid, ipa_l, m100 in raw_list:
            ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
            out.append((cid, ids, m100, lang_id, spk_id))
        return out

    train_items = encode_items(ja_raw_train, 0, 0) + encode_items(tr_raw_train, 1, 1) * max(1, args.tr_oversample)
    val_items = encode_items(ja_raw_val, 0, 0) + encode_items(tr_raw_val, 1, 1)

    tr_loader = DataLoader(
        MultilingualTTSDataset(train_items, m_mean, m_std),
        batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_cuda,
        collate_fn=collate_multi, drop_last=True,
    )
    va_loader = DataLoader(
        MultilingualTTSDataset(val_items, m_mean, m_std),
        batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_multi,
    )

    net_raw = MultilingualMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device)
    net_ema = copy.deepcopy(net_raw).eval()
    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    n_params = sum(p.numel() for p in net_raw.parameters())
    print(f"[MODEL] MultilingualMotorTTS + FlowDuration: {n_params/1e6:.2f}M param | batch={args.batch_size} | steps/ep={len(tr_loader)}", flush=True)

    tr_hist, va_hist, va_eps = [], [], []
    best_val = 1e9
    best_state = None
    t_train0 = time.time()
    completed_ep = 0

    def run_batch(xs, x_lens, ys, y_lens, lang_ids, spk_ids, model, is_train: bool):
        xs, x_lens = xs.to(device), x_lens.to(device)
        ys, y_lens = ys.to(device), y_lens.to(device)
        lang_ids, spk_ids = lang_ids.to(device), spk_ids.to(device)
        B, _, T = ys.shape
        y_mask = (torch.arange(T, device=device)[None, :] < y_lens[:, None]).float().unsqueeze(1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            h_text, mu_x, x_mask, spk_e = model.encode_text(xs, x_lens, lang_ids, spk_ids)

            # MAS (float32)
            with torch.no_grad():
                mu_f = mu_x.float()
                y_f = ys.float()
                y_sq = (y_f ** 2).sum(dim=1, keepdim=True)
                mu_sq = (mu_f ** 2).sum(dim=1, keepdim=True).transpose(1, 2)
                cross = torch.bmm(mu_f.transpose(1, 2), y_f)
                neg_cent = -0.5 * (y_sq + mu_sq - 2.0 * cross)
                attn = maximum_path_batch(neg_cent, x_lens, y_lens, mas_lib=mas_lib)

            dur_gt = attn.sum(dim=2)  # [B, L]
            log_dur_gt = torch.log(dur_gt + 1.0) * x_mask

            attn_t = attn.to(mu_x.dtype)
            mu_y = torch.bmm(mu_x, attn_t) * y_mask
            h_cond = torch.bmm(h_text, attn_t) * y_mask

            prior_loss = (F.l1_loss(mu_y, ys, reduction="none") * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
            dur_loss = model.dur_pred.compute_loss(log_dur_gt.float(), h_text.detach().float(), x_mask.unsqueeze(1).float())

            # 30-Motor Flow-Matching (CFG p_uncond=0.10)
            t = torch.rand(B, device=device)
            t_b = t.view(B, 1, 1)
            x0 = torch.randn_like(ys)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_b) * x0 + t_b * ys
            u_t = ys - (1.0 - SIGMA_MIN) * x0

            if is_train:
                drop = (torch.rand(B, 1, 1, device=device) < 0.10).to(mu_y.dtype)
                mu_in = mu_y * (1.0 - drop)
                h_in = h_cond * (1.0 - drop)
            else:
                mu_in, h_in = mu_y, h_cond

            v_pred = model.decode_vel(x_t, t, mu_in, h_in, spk_e, y_mask)
            cfm_loss = (((v_pred - u_t) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)

            loss = cfm_loss + 0.5 * prior_loss + 0.5 * dur_loss
        return loss, float(cfm_loss.item()), float(prior_loss.item()), float(dur_loss.item())

    ckpt_local = os.path.join(args.work_dir, args.ckpt_name)

    def save_ckpt(ep_num: int):
        torch.save({
            "version": "faz3_3_multilingual_ja_tr_flowdur_3pause",
            "model_ema": best_state if best_state is not None else {k: v.cpu() for k, v in net_ema.state_dict().items()},
            "vocab": vocab,
            "m_mean": m_mean,
            "m_std": m_std,
            "m_lo": m_lo,
            "m_hi": m_hi,
            "sr_motor_tts": SR_MOTOR_TTS,
            "epoch": ep_num,
            "best_val": best_val,
        }, ckpt_local)

    for ep in range(1, args.epochs + 1):
        net_raw.train()
        sum_cfm = sum_pri = sum_dur = 0.0
        n_b = 0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss, c_l, p_l, d_l = run_batch(*batch, net_raw, is_train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
            opt.step()
            update_ema(net_ema, net_raw, decay=0.9985)
            sum_cfm += c_l
            sum_pri += p_l
            sum_dur += d_l
            n_b += 1
        sched.step()
        tr_cfm = sum_cfm / max(n_b, 1)
        tr_pri = sum_pri / max(n_b, 1)
        tr_dur = sum_dur / max(n_b, 1)
        tr_hist.append(tr_cfm)
        completed_ep = ep

        elapsed_m = (time.time() - t_train0) / 60.0
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or elapsed_m >= args.max_train_min:
            net_ema.eval()
            vc = vp = vd = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in va_loader:
                    _, c_l, p_l, d_l = run_batch(*batch, net_ema, is_train=False)
                    vc += c_l
                    vp += p_l
                    vd += d_l
                    vn += 1
            vc /= max(vn, 1)
            vp /= max(vn, 1)
            vd /= max(vn, 1)
            v_tot = vc + 0.5 * vp + 0.5 * vd
            va_eps.append(ep)
            va_hist.append(vc)
            mark = ""
            if v_tot < best_val:
                best_val = v_tot
                best_state = {k: v.detach().cpu().clone() for k, v in net_ema.state_dict().items()}
                mark = " *BEST*"
            print(
                f"  F3.3 Ep {ep:3d}/{args.epochs} | TrCFM {tr_cfm:.4f} | Pri {tr_pri:.4f} | DurF {tr_dur:.4f} | "
                f"ValCFM {vc:.4f} | ValPri {vp:.4f} | ValDurF {vd:.4f} | {elapsed_m:.1f} dk{mark}",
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

    # ==================== UCTAN-UCA COK DILLI TTS DOGRULAMA (SIFIR SES GIRISI!) ====================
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

    pause_id_mins = {
        tok2id["<sp>"]: 8,
        tok2id["<sil>"]: 22,
        tok2id["<breath>"]: 15,
    }

    def ipa_to_speech(ipa_tokens, lang_id: int, spk_id: int, tag: str,
                      cfg_tts: float = 1.5, length_scale: float = 1.0, dur_temp: float = 0.65, pause_scale: float = 1.0):
        ids = np.array([tok2id.get(t, unk_id) for t in ipa_tokens], dtype=np.int64)
        x_t = torch.from_numpy(ids).unsqueeze(0).to(device)
        m100_n, d_list = net_ema.synthesize_motor100(
            x_t, lang_id=lang_id, spk_id=spk_id, pause_id_mins=pause_id_mins,
            steps=24, cfg_scale=cfg_tts, length_scale=length_scale, dur_temp=dur_temp,
            pause_scale=pause_scale, seed=42,
        )
        m100 = np.clip(m100_n * m_std + m_mean, m_lo[:, None], m_hi[:, None])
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

        # Olcumler: F0 medyani ve sure varyansi (CV = std/mean)
        p_out = extract_f0_voicing_energy_female(wav_out, len(wav_out) // HOP_LENGTH)
        v_m = p_out[:, 2] > 0.5
        f0_med = float(np.median(p_out[v_m, 0])) if v_m.any() else 0.0
        ph_durs = [d for d, t in zip(d_list, ipa_tokens) if t not in PAUSE_TOKENS]
        dur_cv = float(np.std(ph_durs) / (np.mean(ph_durs) + 1e-6)) if ph_durs else 0.0
        return vtl_wav, wav_out, f0_med, dur_cv

    # 1) JA Val (gorulmemis metin, akustik durakli)
    ja_val_cid, ja_val_txt, ja_val_ipa, _, ja_val_ref = val0_raw
    _, ja_val_wav, ja_val_f0, ja_val_cv = ipa_to_speech(ja_val_ipa, lang_id=0, spk_id=0, tag="f33_ja_val")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_val_final.wav"), ja_val_wav)

    # 2) JA Custom (nefesli & durakli yeni Japonca cumle)
    ja_custom_txt = "こんにちは、のりこです。今日はとてもいい天気ですね。一緒に楽しく話しましょう。"
    ja_custom_ipa = ["<breath>"] + [t for t in ja_to_ipa_with_wb(ja_custom_txt) if t != WB_MARK] + ["<sil>"]
    _, ja_custom_wav, ja_cust_f0, ja_cust_cv = ipa_to_speech(ja_custom_ipa, lang_id=0, spk_id=0, tag="f33_ja_custom")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_custom_final.wav"), ja_custom_wav)

    # 3) TR Native 1 (tam Turkce alfabe + Noriko spk_id=0!)
    tr1_txt = "Merhaba, ben Noriko. Sana çok güzel bir haber getirdim; bugün hava harika, seninle oturup sıcak bir kahve içmek istiyorum."
    tr1_ipa = ["<breath>"] + [t for t in tr_to_ipa_with_wb(tr1_txt) if t != WB_MARK] + ["<sil>"]
    _, tr1_wav, tr1_f0, tr1_cv = ipa_to_speech(tr1_ipa, lang_id=1, spk_id=0, tag="f33_tr_native1", length_scale=1.02)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_tr_native_final.wav"), tr1_wav)

    # 4) TR Native 2 (o, u, i, g, s, c, l, v + nefes duragi testi, Noriko spk_id=0!)
    tr2_txt = "Yağmur dindikten sonra sahilde yürüyüşe çıktık, rüzgar serin ama gökyüzü tertemizdi."
    tr2_ipa = ["<sil>"] + [t for t in tr_to_ipa_with_wb(tr2_txt) if t != WB_MARK] + ["<sil>"]
    _, tr2_wav, tr2_f0, tr2_cv = ipa_to_speech(tr2_ipa, lang_id=1, spk_id=0, tag="f33_tr_story", length_scale=1.02)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_tr_story_final.wav"), tr2_wav)

    # Whisper-medium ASR degerlendirmesi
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
    tr1_hyp = transcribe(tr1_wav, "tr")
    tr2_hyp = transcribe(tr2_wav, "tr")

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    axes[0].plot(range(1, len(tr_hist) + 1), tr_hist, color="#2563eb", lw=1.8, label="Train Motor CFM")
    axes[0].set_title(f"Faz 3.3 Cok Dilli (JA+TR) + FlowDur (Ep {completed_ep})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CFM Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(va_eps, va_hist, "o-", color="#16a34a", lw=2, label="Val Motor CFM")
    axes[1].set_title(
        f"JA Val CER: {char_error_rate(ja_val_txt, ja_val_hyp)*100:.1f}% | "
        f"TR1 CER: {char_error_rate(tr1_txt, tr1_hyp)*100:.1f}% | "
        f"TR2 CER: {char_error_rate(tr2_txt, tr2_hyp)*100:.1f}%"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val CFM Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "faz3_3_multilingual_tts_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 3.3: Cok Dilli (JA 20h + TR 5h) + 3 Durak (<sp>/<sil>/<breath>) + FlowDuration + Faktorize Spk",
        "gpu": gpu_name,
        "vocab_size": len(vocab),
        "ja_train": len(ja_raw_train),
        "tr_train": len(tr_raw_train),
        "breath_clips_ja": breath_cnt_ja,
        "breath_clips_tr": breath_cnt_tr,
        "epochs_completed": completed_ep,
        "best_val_loss": round(float(best_val), 4),
        "ckpt_name": args.ckpt_name,
        "ja_val_cer_pct": round(char_error_rate(ja_val_txt, ja_val_hyp) * 100.0, 2),
        "ja_val_buzz93_db": round(compute_buzz93_db(ja_val_wav), 2),
        "ja_val_f0_med_hz": round(ja_val_f0, 1),
        "ja_val_dur_cv": round(ja_val_cv, 3),
        "ja_val_hyp": ja_val_hyp,
        "ja_custom_cer_pct": round(char_error_rate(ja_custom_txt, ja_cust_hyp) * 100.0, 2),
        "ja_custom_buzz93_db": round(compute_buzz93_db(ja_custom_wav), 2),
        "ja_custom_f0_med_hz": round(ja_cust_f0, 1),
        "ja_custom_dur_cv": round(ja_cust_cv, 3),
        "ja_custom_hyp": ja_cust_hyp,
        "tr1_ref": tr1_txt,
        "tr1_hyp": tr1_hyp,
        "tr1_cer_pct": round(char_error_rate(tr1_txt, tr1_hyp) * 100.0, 2),
        "tr1_wer_pct": round(word_error_rate(tr1_txt, tr1_hyp) * 100.0, 2),
        "tr1_buzz93_db": round(compute_buzz93_db(tr1_wav), 2),
        "tr1_f0_med_hz": round(tr1_f0, 1),
        "tr1_dur_cv": round(tr1_cv, 3),
        "tr2_ref": tr2_txt,
        "tr2_hyp": tr2_hyp,
        "tr2_cer_pct": round(char_error_rate(tr2_txt, tr2_hyp) * 100.0, 2),
        "tr2_wer_pct": round(word_error_rate(tr2_txt, tr2_hyp) * 100.0, 2),
        "tr2_buzz93_db": round(compute_buzz93_db(tr2_wav), 2),
        "tr2_f0_med_hz": round(tr2_f0, 1),
        "tr2_dur_cv": round(tr2_cv, 3),
        "elapsed_min": round((time.time() - t_train0) / 60.0, 1),
        "timestamp": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "faz3_3_multilingual_tts_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    # GitHub Actions kotasi dolsa bile sonuclari kaybetmemek icin Drive'a da yedekle
    bundle_p = os.path.join(args.work_dir, "faz3_3_tts_media.tar.gz")
    with tarfile.open(bundle_p, "w:gz") as tf:
        for fn in os.listdir(args.out_dir):
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp) and not fn.endswith(".pt"):
                tf.add(fp, arcname=fn)
    gd.upload_file(bundle_p, args.drive_s3, "faz3_3_tts_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/faz3_3_tts_media.tar.gz", flush=True)


if __name__ == "__main__":
    main()
