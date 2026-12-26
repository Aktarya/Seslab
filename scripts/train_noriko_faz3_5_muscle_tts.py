#!/usr/bin/env python3
"""
Seslab Faz 3.5: Turevlenebilir Biyolojik Kas Dinamigi (Kritik Sonumlu 2. Derece Target Approximation)
+ Kadin-Kadin Cok Dilli (Noriko 20h JA + Sila 5h TR) + 4 Bagimsiz Prosodi Bayragi
+ Gercek Konusma Hizi (speaking_rate) + 3 Akustik Durak (<sp>, <sil>, <breath>).

Faz 3.4 -> Faz 3.5 Yeniligi:
  - L1 hiz duzenlilestirmesi (vel_loss) tamamen kaldirildi.
  - Yerine VTL'nin gestural score / Target Approximation fizigiyle ayni turevlenebilir
    kritik sonumlu 2. derece kas katmani (tau_k^2 * x'' + 2*tau_k * x' + x = u) eklendi:
      * Her bir 30 kas kanali kendi ogrenilebilir fizyolojik zaman sabitine (tau_k in [5, 35] ms) sahiptir.
      * Kodlayici parcali-sabit fonem hedeflerini (mu_y), Flow Dekoder ise hedef duzeltmesini (u1) uretir;
        fiziksel kas katmani u1 -> x1 donusumunu yaparak imkansiz ivmeleri ve parazit sicramalarini
        matematiksel olarak engeller, hizli konusmada yukselmenin yarisinda gecisi dogal uretir.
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
from train_noriko_faz3_4_tts import norm_rate, Faz34TTSDataset, collate_f34
from f34_prosody_g2p import (
    PAUSE_TOKENS,
    tr_text_to_f34_with_wb,
    ja_text_to_f34_with_wb,
    inject_pauses_and_measure_rate_f34,
    f34_items_to_arrays,
)


# ==================== TUREVLENEBILIR KRITIK SONUMLU KAS KATMANI ====================
class CriticallyDampedMuscleLayer(nn.Module):
    """
    tau_k^2 * x''(t) + 2*tau_k * x'(t) + x(t) = u(t)
    Nedensel (causal) birim durtu yaniti: h_k(s) = (s / tau_k^2) * exp(-s / tau_k), s >= 0.
    Her bir 30 kas kanali icin ogrenilebilir tau_k in [tau_min_ms, tau_max_ms] kullanir.
    """
    def __init__(
        self,
        n_channels: int = 30,
        sr_hz: float = SR_MOTOR_TTS,
        kernel_len: int = 25,
        tau_min_ms: float = 5.0,
        tau_max_ms: float = 35.0,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.kernel_len = kernel_len
        self.tau_min_ms = float(tau_min_ms)
        self.tau_max_ms = float(tau_max_ms)

        # Fizyolojik baslangic: glottis (0..10) hizli ~10 ms, vokal kanal (11..29) ~18 ms
        init_tau = np.full(n_channels, 18.0, dtype=np.float32)
        init_tau[:11] = 10.0
        p = np.clip((init_tau - self.tau_min_ms) / (self.tau_max_ms - self.tau_min_ms), 0.02, 0.98)
        raw_init = np.log(p / (1.0 - p))
        self.tau_raw = nn.Parameter(torch.from_numpy(raw_init.astype(np.float32)))

        dt_ms = 1000.0 / float(sr_hz)  # 10.0 ms
        # Orta-nokta orneklemesi (s = 5, 15, 25, ... ms); conv1d ters sira bekler -> flip
        s_grid = (torch.arange(kernel_len, dtype=torch.float32) + 0.5) * dt_ms
        self.register_buffer("s_grid_rev", torch.flip(s_grid, dims=[0]).view(1, 1, kernel_len))

    def get_tau_ms(self) -> torch.Tensor:
        return self.tau_min_ms + (self.tau_max_ms - self.tau_min_ms) * torch.sigmoid(self.tau_raw)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: [B, 30, T] (kas hedefleri) -> x: [B, 30, T] (fiziksel yorunge)
        orig_dtype = u.dtype
        tau = self.get_tau_ms().view(self.n_channels, 1, 1)  # [30, 1, 1]
        s = self.s_grid_rev  # [1, 1, K]
        h = (s / (tau * tau)) * torch.exp(-s / tau)
        h = h / (h.sum(dim=-1, keepdim=True) + 1e-8)  # Birim DC kazanc (genlik kaybi yok)

        # Sol kenar tekrar doldurma (baslangicta sifira dusme / sicrama yok)
        u_f = u.float()
        u_pad = F.pad(u_f, (self.kernel_len - 1, 0), mode="replicate")
        x = F.conv1d(u_pad, h, groups=self.n_channels)
        return x.to(orig_dtype)


# ==================== FAZ 3.5 KAS DINAMIKLI COK DILLI TTS ====================
class Faz35MuscleMotorTTS(nn.Module):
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

        # Dagilim koruyan 1D Flow Sure Tahmincisi
        self.dur_pred = FlowDurationPredictor(cond_dim=enc_dim, hid_dim=192, n_layers=4)

        # Turevlenebilir biyolojik kas katmani (Target Approximation)
        self.muscle = CriticallyDampedMuscleLayer(n_channels=30, sr_hz=SR_MOTOR_TTS, kernel_len=25)

        # Hedef (u1) tahmini yapan Flow Dekoderi: u1 = mu_y + delta_u -> x1 = muscle(u1)
        self.time_emb = TimeEmb(dec_dim)
        self.spk_dec_proj = nn.Linear(enc_dim, dec_dim)
        self.rate_dec_proj = nn.Linear(enc_dim, dec_dim)
        self.in_proj = nn.Conv1d(30 + 30 + enc_dim, dec_dim, 1)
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

    def predict_x1_phys(
        self, x_t: torch.Tensor, t: torch.Tensor, mu_y_step: torch.Tensor, mu_y_phys: torch.Tensor,
        h_cond: torch.Tensor, spk_e: torch.Tensor, rate_e: torch.Tensor, y_mask: torch.Tensor,
    ):
        """
        Sinir agi dogrudan kas hedef duzeltmesini (delta_u) uretir;
        toplam hedef u1 = mu_y_step + delta_u, biyolojik kas katmanindan gecirilerek
        fiziksel olarak mumkun 30-motor yorungesine (x1_phys) donusturulur.
        """
        t_e = self.time_emb(t) + self.spk_dec_proj(spk_e) + self.rate_dec_proj(rate_e)
        h = self.in_proj(torch.cat([x_t, mu_y_phys, h_cond], dim=1)) * y_mask
        for blk in self.blocks:
            h = blk(h, t_e) * y_mask
        delta_u = self.out_proj(F.silu(self.out_norm(h))) * y_mask
        u1 = (mu_y_step + delta_u) * y_mask
        x1_phys = self.muscle(u1) * y_mask
        return x1_phys

    @torch.inference_mode()
    def synthesize_motor100(
        self,
        x_ids: torch.Tensor, we_ids: torch.Tensor, long_ids: torch.Tensor,
        acc_ids: torch.Tensor, tone_ids: torch.Tensor,
        lang_id: int, spk_id: int, speaking_rate: float,
        pause_id_mins: dict, steps: int = 24, cfg_scale: float = 1.5,
        length_scale: float = 1.0, dur_temp: float = 0.60, pause_scale: float = 1.0, seed: int = 42,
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
        mu_y_step = mu_x[:, :, idx_t]
        mu_y_phys = self.muscle(mu_y_step)
        h_cond = h_text[:, :, idx_t]
        y_mask = torch.ones((1, 1, T), device=device)

        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((1, 30, T), device=device, generator=gen)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
        z_mu = torch.zeros_like(mu_y_step)
        z_h = torch.zeros_like(h_cond)

        def vel_from_x1(x_cur, t_scalar):
            t_b = torch.full((1,), float(t_scalar), device=device)
            x1_c = self.predict_x1_phys(x_cur, t_b, mu_y_step, mu_y_phys, h_cond, spk_e, rate_e, y_mask)
            if cfg_scale > 1.0:
                x1_u = self.predict_x1_phys(x_cur, t_b, z_mu, z_mu, z_h, spk_e, rate_e, y_mask)
                x1_hat = x1_u + cfg_scale * (x1_c - x1_u)
            else:
                x1_hat = x1_c
            denom = max(1.0 - float(t_scalar), 0.05)
            return (x1_hat - x_cur) / denom, x1_hat

        last_x1 = None
        for i in range(steps):
            t0, t1 = float(ts[i]), float(ts[i + 1])
            dt = t1 - t0
            tm = 0.5 * (t0 + t1)
            v0, x1_0 = vel_from_x1(x, t0)
            xm = x + 0.5 * dt * v0
            vm, x1_m = vel_from_x1(xm, tm)
            x = x + dt * vm
            last_x1 = x1_m

        # Son cikti dogrudan fiziksel kas katmaninin urettigi son x1_hat'tan gelir (sifir artik gurultu!)
        out_phys = last_x1 if last_x1 is not None else x
        return out_phys.squeeze(0).cpu().numpy(), d_list


# ==================== ANA EGITIM & DOGRULAMA ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/f35_tts")
    parser.add_argument("--out-dir", default="/content/f35_tts_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-tr-sila", default="Projeler/Seslab/datasets/dataset-5h-tr-sila-noriko-motor100")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--tr-cache-name", default="tr_sila_5h_noriko_motor100_cache.pt")
    parser.add_argument("--ipa-json", default="noriko_20h_ipa_transcripts.json")
    parser.add_argument("--ckpt-name", default="noriko_tts_f35_muscle_ja_tr.pt")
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
    print(f"=== FAZ 3.5: BIYOLOJIK KAS DINAMIGI (TARGET APPROXIMATION) + JA/TR | GPU: {gpu_name} ===", flush=True)

    mas_lib = _load_mas_lib(args.work_dir)
    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    t_prep = time.time()

    # 1) Sila 5h temiz Turkce onbellegini Drive'dan yukle
    sila_p = os.path.join(args.work_dir, args.tr_cache_name)
    gd.download_file(args.drive_tr_sila, args.tr_cache_name, sila_p)
    tr_records = torch.load(sila_p, map_location="cpu", weights_only=False)

    tr_raw_train, tr_raw_val = [], []
    for idx_r, rec in enumerate(tr_records):
        m100 = rec["motor100_fp16"].astype(np.float32)
        ipa_l = rec["ipa"]
        if len(ipa_l) >= m100.shape[1] - 2 or len(ipa_l) < 5:
            continue
        tup = (
            rec["cid"], ipa_l,
            rec["word_end"].astype(np.int64),
            rec["is_long"].astype(np.int64),
            rec["accent"].astype(np.int64),
            rec["tone"].astype(np.int64),
            m100, norm_rate(float(rec["speaking_rate"])),
        )
        if len(tr_raw_val) < 50 and (idx_r % 50 == 0):
            tr_raw_val.append(tup)
        else:
            tr_raw_train.append(tup)

    # 2) Noriko 20h JA oku + pyopenjtalk pitch-accent + 4 bayrak + gercek speaking_rate
    ipa_p = os.path.join(args.work_dir, args.ipa_json)
    gd.download_file(args.drive_ja, args.ipa_json, ipa_p)
    with open(ipa_p, "r", encoding="utf-8") as f:
        ja_recs = json.load(f)["records"]

    tar_dir = os.path.join(args.work_dir, "tars")
    os.makedirs(tar_dir, exist_ok=True)
    ja_raw_train, ja_raw_val = [], []
    val0_raw = None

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
                    continue

                t_100 = max(12, int(round(mp.shape[0] * (SR_MOTOR_TTS / SR_VTL_DEFAULT))))
                m100 = F.interpolate(
                    torch.from_numpy(mp.T).unsqueeze(0), size=t_100, mode="linear", align_corners=False
                ).squeeze(0).numpy().astype(np.float32)

                ipa_l, we, lg, ac, tn, s_rate, _ = inject_pauses_and_measure_rate_f34(
                    wav24, items_wb, motor100=m100, sr=SR
                )
                if not is_val and (s_rate < 5.0 or s_rate > 26.0 or len(ipa_l) < 5 or len(ipa_l) >= t_100 - 2):
                    continue
                if len(ipa_l) >= t_100 - 2:
                    continue

                tup = (
                    cid, ipa_l, we.astype(np.int64), lg.astype(np.int64),
                    ac.astype(np.int64), tn.astype(np.int64), m100, norm_rate(s_rate),
                )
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
        f"TR (Sila): {len(tr_raw_train)} tr / {len(tr_raw_val)} val | Vocab: {len(vocab)} ({time.time()-t_prep:.1f} sn)",
        flush=True,
    )

    s1 = np.zeros(30, dtype=np.float64)
    s2 = np.zeros(30, dtype=np.float64)
    m_lo = np.full(30, 1e9, dtype=np.float32)
    m_hi = np.full(30, -1e9, dtype=np.float32)
    n_tot = 0
    for tup in ja_raw_train + tr_raw_train:
        m = tup[6]
        s1 += m.sum(axis=1)
        s2 += (m ** 2).sum(axis=1)
        m_lo = np.minimum(m_lo, m.min(axis=1))
        m_hi = np.maximum(m_hi, m.max(axis=1))
        n_tot += m.shape[1]
    m_mean = (s1 / max(n_tot, 1)).astype(np.float32)
    m_std = np.maximum(np.sqrt(np.maximum(s2 / max(n_tot, 1) - m_mean ** 2, 1e-8)), 1e-4).astype(np.float32)

    def encode_items(raw_list, lang_id: int, spk_id: int):
        out = []
        for cid, ipa_l, we, lg, ac, tn, m100, r_n in raw_list:
            ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
            out.append((cid, ids, we, lg, ac, tn, m100, lang_id, spk_id, r_n))
        return out

    train_items = encode_items(ja_raw_train, 0, 0) + encode_items(tr_raw_train, 1, 1)
    val_items = encode_items(ja_raw_val, 0, 0) + encode_items(tr_raw_val, 1, 1)

    tr_loader = DataLoader(
        Faz34TTSDataset(train_items, m_mean, m_std),
        batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=use_cuda,
        collate_fn=collate_f34, drop_last=True,
    )
    va_loader = DataLoader(
        Faz34TTSDataset(val_items, m_mean, m_std),
        batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_f34,
    )

    net_raw = Faz35MuscleMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device)
    net_ema = copy.deepcopy(net_raw).eval()
    opt = torch.optim.AdamW(net_raw.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    n_params = sum(p.numel() for p in net_raw.parameters())
    print(f"[MODEL] Faz35MuscleMotorTTS: {n_params/1e6:.2f}M param | L1 vel_loss YOK (biyolojik kas katmani aktif)", flush=True)

    tr_hist, va_hist, va_eps = [], [], []
    best_val = 1e9
    best_state = None
    t_train0 = time.time()
    completed_ep = 0

    def run_batch(xs, wes, lgs, acs, tns, x_lens, ys, y_lens, lang_ids, spk_ids, rate_ns, model, is_train: bool):
        xs, wes, lgs, acs, tns = xs.to(device), wes.to(device), lgs.to(device), acs.to(device), tns.to(device)
        x_lens, ys, y_lens = x_lens.to(device), ys.to(device), y_lens.to(device)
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
            mu_y_step = torch.bmm(mu_x, attn_t) * y_mask
            mu_y_phys = model.muscle(mu_y_step) * y_mask
            h_cond = torch.bmm(h_text, attn_t) * y_mask

            # Prior kaybi dogrudan fiziksel kas cikisi uzerinden (Target Approximation!)
            prior_loss = (F.l1_loss(mu_y_phys, ys, reduction="none") * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)
            h_dur = (h_text.detach() + rate_e.detach().unsqueeze(2)) * x_mask.unsqueeze(1)
            dur_loss = model.dur_pred.compute_loss(log_dur_gt.float(), h_dur.float(), x_mask.unsqueeze(1).float())

            # x1-Tahminli Flow-Matching (fiziksel kas katmani icinde, L1 vel_loss kaldirildi!)
            t = torch.rand(B, device=device)
            t_b = t.view(B, 1, 1)
            x0 = torch.randn_like(ys)
            x_t = (1.0 - (1.0 - SIGMA_MIN) * t_b) * x0 + t_b * ys

            if is_train:
                drop = (torch.rand(B, 1, 1, device=device) < 0.10).to(mu_y_step.dtype)
                mu_s_in = mu_y_step * (1.0 - drop)
                mu_p_in = mu_y_phys * (1.0 - drop)
                h_in = h_cond * (1.0 - drop)
            else:
                mu_s_in, mu_p_in, h_in = mu_y_step, mu_y_phys, h_cond

            x1_pred = model.predict_x1_phys(x_t, t, mu_s_in, mu_p_in, h_in, spk_e, rate_e, y_mask)
            x1_loss = (((x1_pred - ys) ** 2) * y_mask).sum() / (y_mask.sum() * 30.0 + 1e-6)

            loss = x1_loss + 0.5 * prior_loss + 0.5 * dur_loss
        return loss, float(x1_loss.item()), float(prior_loss.item()), float(dur_loss.item())

    ckpt_local = os.path.join(args.work_dir, args.ckpt_name)

    def save_ckpt(ep_num: int):
        torch.save({
            "version": "faz3_5_muscle_target_approx_ja_tr_female",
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
        sum_x1 = sum_pri = sum_dur = 0.0
        n_b = 0
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss, c_l, p_l, d_l = run_batch(*batch, net_raw, is_train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_raw.parameters(), 1.0)
            opt.step()
            update_ema(net_ema, net_raw, decay=0.9985)
            sum_x1 += c_l; sum_pri += p_l; sum_dur += d_l
            n_b += 1
        sched.step()
        tr_x1 = sum_x1 / max(n_b, 1)
        tr_pri = sum_pri / max(n_b, 1)
        tr_dur = sum_dur / max(n_b, 1)
        tr_hist.append(tr_x1)
        completed_ep = ep

        elapsed_m = (time.time() - t_train0) / 60.0
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or elapsed_m >= args.max_train_min:
            net_ema.eval()
            vc = vp = vd = 0.0
            vn = 0
            with torch.inference_mode():
                for batch in va_loader:
                    _, c_l, p_l, d_l = run_batch(*batch, net_ema, is_train=False)
                    vc += c_l; vp += p_l; vd += d_l
                    vn += 1
            vc /= max(vn, 1); vp /= max(vn, 1); vd /= max(vn, 1)
            v_tot = vc + 0.5 * vp + 0.5 * vd
            va_eps.append(ep)
            va_hist.append(vc)
            mark = ""
            if v_tot < best_val:
                best_val = v_tot
                best_state = {k: v.detach().cpu().clone() for k, v in net_ema.state_dict().items()}
                mark = " *BEST*"
            taus = net_ema.muscle.get_tau_ms().detach().cpu().numpy()
            print(
                f"  F3.5 Ep {ep:3d}/{args.epochs} | TrX1 {tr_x1:.4f} | Pri {tr_pri:.4f} | DurF {tr_dur:.4f} | "
                f"ValX1 {vc:.4f} | ValDurF {vd:.4f} | tau(G/T)={taus[:11].mean():.1f}/{taus[11:].mean():.1f}ms | "
                f"{elapsed_m:.1f} dk{mark}",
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

    # ==================== UCTAN-UCA DOGRULAMA ====================
    if best_state is not None:
        net_ema.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net_ema.eval()
    learned_tau_ms = [round(float(x), 2) for x in net_ema.muscle.get_tau_ms().detach().cpu().numpy()]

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

    def f35_to_speech(ipa_l, we_a, lg_a, ac_a, tn_a, lang_id: int, spk_id: int, speaking_rate: float, tag: str):
        ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
        m100_n, d_list = net_ema.synthesize_motor100(
            torch.from_numpy(ids).unsqueeze(0).to(device),
            torch.from_numpy(we_a).unsqueeze(0).to(device),
            torch.from_numpy(lg_a).unsqueeze(0).to(device),
            torch.from_numpy(ac_a).unsqueeze(0).to(device),
            torch.from_numpy(tn_a).unsqueeze(0).to(device),
            lang_id=lang_id, spk_id=spk_id, speaking_rate=speaking_rate,
            pause_id_mins=pause_id_mins, steps=24, cfg_scale=1.5,
            length_scale=1.0, dur_temp=0.60, pause_scale=1.0, seed=42,
        )
        m100 = np.clip(m100_n * m_std[:, None] + m_mean[:, None], m_lo[:, None], m_hi[:, None])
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
        f0_med = float(np.median(p_out[v_m, 0])) if v_m.any() else 0.0
        ph_durs = [d for d, t in zip(d_list, ipa_l) if t not in PAUSE_TOKENS]
        meas_rate = float(len(ph_durs) / max(sum(ph_durs) / SR_MOTOR_TTS, 0.1)) if ph_durs else 0.0
        return wav_out, f0_med, meas_rate, round(len(wav_out) / float(SR), 2)

    tests = []

    _, ja_val_txt, jv_ipa, jv_we, jv_lg, jv_ac, jv_tn, jv_rate = val0_raw
    w, f0, mr, dur = f35_to_speech(jv_ipa, jv_we, jv_lg, jv_ac, jv_tn, 0, 0, jv_rate, "f35_ja_val")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f35_ja_val.wav"), w)
    tests.append(("noriko_f35_ja_val.wav", "ja", ja_val_txt, w, f0, jv_rate, mr, dur))

    ja_custom_txt = "こんにちは、のりこです。今日はとてもいい天気ですね。一緒に楽しく話しましょう。"
    jc_arrs = f34_items_to_arrays(ja_text_to_f34_with_wb(ja_custom_txt), lead_tok="<breath>", trail_tok="<sil>")
    for r_tag, r_val in [("slow", 11.5), ("norm", 14.5), ("fast", 18.0)]:
        fn = f"noriko_f35_ja_custom_{r_tag}.wav"
        w, f0, mr, dur = f35_to_speech(*jc_arrs, 0, 0, r_val, f"f35_ja_{r_tag}")
        write_wav_24k(os.path.join(args.out_dir, fn), w)
        tests.append((fn, "ja", ja_custom_txt, w, f0, r_val, mr, dur))

    tr1_txt = "Merhaba, ben Noriko. Sana çok güzel bir haber getirdim; bugün hava harika, seninle oturup sıcak bir kahve içmek istiyorum."
    t1_arrs = f34_items_to_arrays(tr_text_to_f34_with_wb(tr1_txt), lead_tok="<breath>", trail_tok="<sil>")
    for s_tag, s_id in [("noriko", 0), ("sila", 1)]:
        fn = f"noriko_f35_tr1_{s_tag}.wav"
        w, f0, mr, dur = f35_to_speech(*t1_arrs, 1, s_id, 14.5, f"f35_tr1_{s_tag}")
        write_wav_24k(os.path.join(args.out_dir, fn), w)
        tests.append((fn, "tr", tr1_txt, w, f0, 14.5, mr, dur))

    tr2_txt = "Bugün hava güzel mi? Yağmur dindikten sonra sahilde yürüyüşe çıktık, rüzgâr serin ama gökyüzü tertemizdi!"
    t2_arrs = f34_items_to_arrays(tr_text_to_f34_with_wb(tr2_txt), lead_tok="<sil>", trail_tok="<sil>")
    w, f0, mr, dur = f35_to_speech(*t2_arrs, 1, 0, 14.0, "f35_tr2_noriko")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f35_tr2_noriko.wav"), w)
    tests.append(("noriko_f35_tr2_noriko.wav", "tr", tr2_txt, w, f0, 14.0, mr, dur))

    net_raw.cpu(); net_ema.cpu(); flow_net.cpu(); bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    results = {}
    for fn, lang, ref_txt, wav, f0, tgt_r, meas_r, dur in tests:
        w16 = resample_poly(wav, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        hyp = w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        results[fn] = {
            "lang": lang,
            "dur_s": dur,
            "target_rate": round(tgt_r, 2),
            "measured_rate": round(meas_r, 2),
            "f0_med_hz": round(f0, 1),
            "buzz93_db": round(compute_buzz93_db(wav), 2),
            "cer_pct": round(char_error_rate(ref_txt, hyp) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, hyp) * 100.0, 2) if lang == "tr" else None,
            "hyp": hyp,
        }

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    axes[0].plot(range(1, len(tr_hist) + 1), tr_hist, color="#2563eb", lw=1.8, label="Train x1 Phys Loss")
    axes[0].set_title(f"Faz 3.5 Biyolojik Kas Dinamigi (Ep {completed_ep})")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("x1 MSE Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(va_eps, va_hist, "o-", color="#16a34a", lw=2, label="Val x1 Phys Loss")
    axes[1].set_title(
        f"JA Cust: {results['noriko_f35_ja_custom_norm.wav']['cer_pct']:.1f}% | "
        f"TR1 Noriko: {results['noriko_f35_tr1_noriko.wav']['cer_pct']:.1f}% | "
        f"TR2 Noriko: {results['noriko_f35_tr2_noriko.wav']['cer_pct']:.1f}%"
    )
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val x1 MSE"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "faz3_5_tts_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 3.5: Biyolojik Kas Dinamigi (Target Approximation) + JA/TR + 4 Bayrak + Gercek Hiz (L1 vel_loss kaldirildi)",
        "gpu": gpu_name,
        "vocab_size": len(vocab),
        "ja_train": len(ja_raw_train),
        "tr_sila_train": len(tr_raw_train),
        "epochs_completed": completed_ep,
        "best_val_loss": round(float(best_val), 4),
        "learned_tau_glottis_mean_ms": round(float(np.mean(learned_tau_ms[:11])), 2),
        "learned_tau_tract_mean_ms": round(float(np.mean(learned_tau_ms[11:])), 2),
        "learned_tau_30_ms": learned_tau_ms,
        "ckpt_name": args.ckpt_name,
        "elapsed_min": round((time.time() - t_train0) / 60.0, 1),
        "tests": results,
    }
    sum_p = os.path.join(args.out_dir, "faz3_5_tts_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    bundle_p = os.path.join(args.work_dir, "faz3_5_tts_media.tar.gz")
    with tarfile.open(bundle_p, "w:gz") as tf:
        for fn in os.listdir(args.out_dir):
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp) and not fn.endswith(".pt"):
                tf.add(fp, arcname=fn)
    gd.upload_file(bundle_p, args.drive_s3, "faz3_5_tts_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/faz3_5_tts_media.tar.gz", flush=True)


if __name__ == "__main__":
    main()
