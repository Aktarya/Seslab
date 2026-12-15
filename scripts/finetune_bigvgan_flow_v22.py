#!/usr/bin/env python3
"""
Seslab Adim 3b: Pretrained BigVGAN v2 (24 kHz, 100-band) Ince Ayari (Flow Matching v2 Mel'leri Uzerinde)
- 1. Asama: Mevcut flow_v2_gen.pt (2280 ep) ile 5 saatlik (601 egitim + 1 dogrulama) veri setinin
            tamamindan 16-adimli Sway Midpoint ODE ile Flow v2 Mel'lerini onbellege alir (~5-8 dk).
- 2. Asama: Pretrained nvidia/bigvgan_v2_24khz_100band_256x (112M) jeneratorunu MPD + MRD
            diskriminatorleri ile ince ayarlar:
            * Ilk 500 adim: Sadece Diskriminator isinmasi (G dondurulur, pretrained agirliklar korunur)
            * 500-1500 adim: Adversarial + Feature Matching agirligi yumusakca 0 -> 1'e cikar
            * %85 Flow v2 Mel + %15 Gercek Mel karisimi (anti-forgetting capasi)
            * Tam FP32 G + clip_grad_norm_(1.0) + NaN korumasi + EMA (0.999)
- 3. Asama: Gorulmemis clip_c4_1064.npz uzerinde Zero-Shot vs Fine-Tuned (CFG 1.0 & 1.25) kiyaslamasi.
"""

import os
import sys
import math
import time
import json
import copy
import random
import shutil
import argparse
import datetime
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR,
    HOP_LENGTH,
    N_MELS,
    FlowMelNet,
    sample_ode_midpoint,
    extract_f0_voicing_energy,
    load_bigvgan_v2,
    download_dataset,
    full_acoustic_report,
    write_wav_24k,
    mr_stft_loss,
)


class GPUSTFTLoss(nn.Module):
    """Hizli cok-cozunurluklu STFT kaybi (ust frekans ve sibilant netligi icin)."""

    def __init__(self, ffts=(512, 1024, 2048)):
        super().__init__()
        self.ffts = ffts
        for n in ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        loss = 0.0
        for n in self.ffts:
            hop = n // 4
            win = getattr(self, f"win_{n}")
            sh = torch.stft(y_hat, n, hop, n, win, return_complex=True).abs()
            sr = torch.stft(y, n, hop, n, win, return_complex=True).abs()
            sc = torch.norm(sr - sh, p="fro", dim=(-2, -1)) / (torch.norm(sr, p="fro", dim=(-2, -1)) + 1e-6)
            lm = F.l1_loss(torch.log(sh + 1e-5), torch.log(sr + 1e-5))
            loss = loss + sc.mean() + lm
        return loss / len(self.ffts)




class AntiCombImpedanceLoss(nn.Module):
    """
    1) Frekans-bagimli fazla-enerji empedansi (dar yol):
       93.75 Hz (24000/256) ve harmonik katlarinda (187.5..562.5 Hz) + <70 Hz
       yalnizca gercek sesten FAZLA uretilen log-genlik enerjisine yuksek direnc uygular.
    2) 256 ile aralarinda asal hop boyutlu (191, 313) STFT kor-nokta kapatıcı.
    """

    def __init__(self, sr: int = SR, n_fft_imp: int = 4096, hop_imp: int = 1024):
        super().__init__()
        self.n_fft_imp = n_fft_imp
        self.hop_imp = hop_imp
        self.register_buffer("win_imp", torch.hann_window(n_fft_imp), persistent=False)

        freqs = torch.linspace(0.0, sr / 2.0, n_fft_imp // 2 + 1)
        w = torch.zeros_like(freqs)
        # Sub-vocal rumble (<70 Hz): dar yol (3.0)
        w = torch.where(freqs < 70.0, torch.full_like(w, 3.0), w)
        # 93.75 Hz harmonik taragi (k=1..6): yumusak Gaussian dar yol
        comb_specs = [
            (93.75, 10.0, 6.0),
            (187.50, 6.0, 6.0),
            (281.25, 3.5, 6.0),
            (375.00, 3.5, 6.0),
            (468.75, 3.5, 6.0),
            (562.50, 3.5, 6.0),
        ]
        for f0, peak_w, sigma in comb_specs:
            g = peak_w * torch.exp(-0.5 * ((freqs - f0) / sigma) ** 2)
            w = torch.maximum(w, g)
        # [1, F, 1] broadcast shape
        self.register_buffer("w_comb", w.view(1, -1, 1), persistent=False)
        self.w_sum = float(w.sum().item()) + 1e-6

        # Asal hop STFT'ler (256 ile aralarinda asal)
        self.coprime_cfgs = [(769, 191), (1531, 313)]
        for n_fft, _ in self.coprime_cfgs:
            self.register_buffer(f"win_cp_{n_fft}", torch.hann_window(n_fft), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor):
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)

        # 1a) Dalga formu fazla-enerji empedansi (ReLU: sadece gercekten fazla olan enerji cezalanir)
        sh_imp = torch.stft(y_hat, self.n_fft_imp, self.hop_imp, self.n_fft_imp, self.win_imp, return_complex=True).abs()
        sr_imp = torch.stft(y, self.n_fft_imp, self.hop_imp, self.n_fft_imp, self.win_imp, return_complex=True).abs()
        excess = F.relu(torch.log(sh_imp + 1e-5) - torch.log(sr_imp + 1e-5))
        loss_imp = (excess * self.w_comb).sum(dim=-2).mean() / self.w_sum

        # 1b) Zarf (|wav|) 93.75 Hz AM/ring-modulasyon empedansi
        env_hat = torch.sqrt(y_hat.pow(2) + 1e-8)
        env_real = torch.sqrt(y.pow(2) + 1e-8)
        env_hat = env_hat - env_hat.mean(dim=-1, keepdim=True)
        env_real = env_real - env_real.mean(dim=-1, keepdim=True)
        eh_imp = torch.stft(env_hat, self.n_fft_imp, self.hop_imp, self.n_fft_imp, self.win_imp, return_complex=True).abs()
        er_imp = torch.stft(env_real, self.n_fft_imp, self.hop_imp, self.n_fft_imp, self.win_imp, return_complex=True).abs()
        env_excess = F.relu(torch.log(eh_imp + 1e-5) - torch.log(er_imp + 1e-5))
        loss_env_imp = (env_excess * self.w_comb).sum(dim=-2).mean() / self.w_sum

        # 2) Asal hop STFT kaybi
        loss_cp = 0.0
        for n_fft, hop in self.coprime_cfgs:
            win = getattr(self, f"win_cp_{n_fft}")
            sh = torch.stft(y_hat, n_fft, hop, n_fft, win, return_complex=True).abs()
            sr_m = torch.stft(y, n_fft, hop, n_fft, win, return_complex=True).abs()
            sc = torch.norm(sr_m - sh, p="fro", dim=(-2, -1)) / (torch.norm(sr_m, p="fro", dim=(-2, -1)) + 1e-6)
            lm = F.l1_loss(torch.log(sh + 1e-5), torch.log(sr_m + 1e-5))
            loss_cp = loss_cp + sc.mean() + lm
        loss_cp = loss_cp / len(self.coprime_cfgs)
        return loss_imp, loss_env_imp, loss_cp


class GPUMelExtractor(nn.Module):
    """BigVGAN v2 ile birebir ayni Slaney/librosa 100-band Mel (GPU uzerinde turevlenebilir)."""

    def __init__(self, h_bv):
        super().__init__()
        import librosa
        mel_basis = librosa.filters.mel(
            sr=h_bv.sampling_rate,
            n_fft=h_bv.n_fft,
            n_mels=h_bv.num_mels,
            fmin=h_bv.fmin,
            fmax=h_bv.fmax,
        )
        self.n_fft = int(h_bv.n_fft)
        self.hop = int(h_bv.hop_size)
        self.win = int(h_bv.win_size)
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float(), persistent=False)
        self.register_buffer("hann_win", torch.hann_window(self.win).float(), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        pad = (self.n_fft - self.hop) // 2
        wav = F.pad(wav.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        spec = torch.stft(
            wav,
            self.n_fft,
            hop_length=self.hop,
            win_length=self.win,
            window=self.hann_win,
            center=False,
            return_complex=True,
        )
        mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
        mel = torch.matmul(self.mel_basis, mag)
        return torch.log(torch.clamp(mel, min=1e-5))


class PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        ch = [1, 32, 128, 256, 512, 512]
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(ch[0], ch[1], (5, 1), (3, 1), padding=(2, 0))),
            spectral_norm(nn.Conv2d(ch[1], ch[2], (5, 1), (3, 1), padding=(2, 0))),
            spectral_norm(nn.Conv2d(ch[2], ch[3], (5, 1), (3, 1), padding=(2, 0))),
            spectral_norm(nn.Conv2d(ch[3], ch[4], (5, 1), (3, 1), padding=(2, 0))),
            spectral_norm(nn.Conv2d(ch[4], ch[5], (5, 1), (1, 1), padding=(2, 0))),
        ])
        self.post = spectral_norm(nn.Conv2d(512, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            t = t + n_pad
        x = x.view(b, c, t // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class SpecDisc(nn.Module):
    def __init__(self, n_fft: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = n_fft // 4
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        self.convs = nn.ModuleList([
            spectral_norm(nn.Conv2d(1, 32, (3, 9), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
            spectral_norm(nn.Conv2d(32, 32, (3, 3), stride=(1, 1), padding=(1, 1))),
        ])
        self.post = spectral_norm(nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        fmap = []
        mag = torch.stft(x.squeeze(1), self.n_fft, self.hop, self.n_fft, self.win, return_complex=True).abs()
        h = torch.log(mag + 1e-5).unsqueeze(1)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class CombinedDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([PeriodDisc(p) for p in (2, 3, 5, 7, 11)])
        self.mrd = nn.ModuleList([SpecDisc(n) for n in (512, 1024, 2048)])

    def forward(self, y: torch.Tensor):
        outs, fmaps = [], []
        for d in self.mpd:
            o, fm = d(y)
            outs.append(o)
            fmaps.append(fm)
        for d in self.mrd:
            o, fm = d(y)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


class VocoderFTDataset(Dataset):
    def __init__(self, items, seg_frames=32, p_real_mel=0.15):
        # items: list of (flow_mel_f16 [100, T], real_mel_f16 [100, T], real_wav_i16 [T*256])
        self.items = items
        self.seg_frames = seg_frames
        self.seg_samples = seg_frames * HOP_LENGTH
        self.p_real_mel = p_real_mel

    def __len__(self):
        return len(self.items) * 4

    def __getitem__(self, idx):
        fm, rm, rw = self.items[idx % len(self.items)]
        T = fm.shape[1]
        if T <= self.seg_frames:
            pad_f = self.seg_frames - T
            mel_src = rm if (random.random() < self.p_real_mel) else fm
            mel = np.pad(mel_src.astype(np.float32), ((0, 0), (0, pad_f)), mode="edge")
            wav = rw.astype(np.float32) / 32768.0
            if len(wav) < self.seg_samples:
                wav = np.pad(wav, (0, self.seg_samples - len(wav)))
            else:
                wav = wav[:self.seg_samples]
        else:
            st = random.randint(0, T - self.seg_frames)
            mel_src = rm if (random.random() < self.p_real_mel) else fm
            mel = mel_src[:, st:st + self.seg_frames].astype(np.float32)
            ws = st * HOP_LENGTH
            wav = rw[ws:ws + self.seg_samples].astype(np.float32) / 32768.0
            if len(wav) < self.seg_samples:
                wav = np.pad(wav, (0, self.seg_samples - len(wav)))
        return torch.from_numpy(mel), torch.from_numpy(wav).unsqueeze(0)


@torch.no_grad()
def update_ema(ema_m: nn.Module, m: nn.Module, decay: float = 0.999):
    for pe, p in zip(ema_m.parameters(), m.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("REPO", "Aktarya/Seslab"))
    parser.add_argument("--dataset-tag", default="dataset-5h-v21")
    parser.add_argument("--flow-ckpt", default="")
    parser.add_argument("--flow-tag", default="flow-bigvgan-v2")
    parser.add_argument("--bigvgan-dir", default="BigVGAN")
    parser.add_argument("--data-dir", default="work_bv_ft_data")
    parser.add_argument("--out-dir", default="out_bv_ft")
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--d-warmup-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seg-frames", type=int, default=32)
    parser.add_argument("--lr-g", type=float, default=2e-5)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--cache-ode-steps", type=int, default=16)
    parser.add_argument("--max-minutes", type=float, default=100.0)
    parser.add_argument("--anti-comb-weight", type=float, default=0.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    n_gpus = torch.cuda.device_count() if use_cuda else 0
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = f"{n_gpus}x {torch.cuda.get_device_name(0)}" if use_cuda else "CPU"
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    t0_all = time.time()
    print(f"Seslab BigVGAN v2 Fine-Tune (Flow v2 Mel) | GPU: {gpu_name} | max_steps={args.max_steps}", flush=True)

    # 1) Pretrained BigVGAN v2 + Dataset + Flow v2 checkpoint indir
    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    bigvgan_model = bigvgan_model.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    npz_files = download_dataset(args.repo, args.dataset_tag, args.data_dir)
    flow_ckpt_path = args.flow_ckpt if args.flow_ckpt else os.path.join(args.data_dir, "flow_mel_gen.pt")
    ck = torch.load(flow_ckpt_path, map_location=device, weights_only=False)
    flow_net = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    flow_net.load_state_dict(ck["model"])
    real_mean = ck["real_mean"].astype(np.float32)
    real_std = ck["real_std"].astype(np.float32)
    vtl_mean = ck["vtl_mean"].astype(np.float32)
    vtl_std = ck["vtl_std"].astype(np.float32)
    c33_mean = ck["c33_mean"].astype(np.float32)
    c33_std = ck["c33_std"].astype(np.float32)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)
    print(f"Flow v2 yuklendi (epoch={ck.get('epochs_completed', '?')}). Mel onbellegi uretiliyor...", flush=True)

    # 2) Tum klipler icin Flow v2 Mel onbellegi uret
    t_cache = time.time()
    val_file = [p for p in npz_files if "1064" in os.path.basename(p)]
    val_file = val_file[0] if val_file else npz_files[-1]

    train_items = []
    val_real_wav = None
    val_mel_cfg10 = None
    val_mel_cfg125 = None

    with torch.inference_mode():
        for idx, fp in enumerate(npz_files):
            d = np.load(fp)
            r16 = d["real_int16"].astype(np.int16)
            v16 = d["vtl_int16"].astype(np.int16)
            m16 = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)

            r_f32 = r16.astype(np.float32) / 32768.0
            v_f32 = v16.astype(np.float32) / 32768.0
            rm_t = get_mel_spec(torch.from_numpy(r_f32).unsqueeze(0), h_bv).squeeze(0).numpy()
            vm_t = get_mel_spec(torch.from_numpy(v_f32).unsqueeze(0), h_bv).squeeze(0).numpy()
            n_fr = min(len(m16), rm_t.shape[-1], vm_t.shape[-1])
            if fp != val_file and n_fr < args.seg_frames + 4:
                continue

            rm_t = rm_t[:, :n_fr].astype(np.float32)
            vm_t = vm_t[:, :n_fr].astype(np.float32)
            f5 = extract_f0_voicing_energy(r_f32[:n_fr * HOP_LENGTH], n_fr)
            c33 = np.concatenate([m16[:n_fr], f5[:, 1:4]], axis=1).T.astype(np.float32)
            cond_np = np.concatenate([(vm_t - vtl_mean) / vtl_std, (c33 - c33_mean) / c33_std], axis=0)
            t_cond = torch.from_numpy(cond_np).unsqueeze(0).to(device)

            if fp == val_file:
                val_real_wav = r_f32[:n_fr * HOP_LENGTH]
                mn10 = sample_ode_midpoint(flow_net, t_cond, steps=32, cfg_scale=1.0, sway_coef=-0.5, seed=42)
                mn125 = sample_ode_midpoint(flow_net, t_cond, steps=32, cfg_scale=1.15, sway_coef=-0.5, seed=42)
                val_mel_cfg10 = (mn10 * t_real_std + t_real_mean).float().cpu()
                val_mel_cfg125 = (mn125 * t_real_std + t_real_mean).float().cpu()
            else:
                mn = sample_ode_midpoint(flow_net, t_cond, steps=args.cache_ode_steps, cfg_scale=1.0, sway_coef=-0.5, seed=idx + 1)
                fm = (mn * t_real_std + t_real_mean).squeeze(0).float().cpu().numpy().astype(np.float16)
                train_items.append((fm, rm_t.astype(np.float16), r16[:n_fr * HOP_LENGTH]))

            if (idx + 1) % 100 == 0 or (idx + 1) == len(npz_files):
                print(f"  Mel onbellek: {idx + 1}/{len(npz_files)} ({(time.time() - t_cache) / 60.0:.1f} dk)", flush=True)

    # Flow modelini GPU'dan tamamen temizle
    del flow_net, ck
    if use_cuda:
        torch.cuda.empty_cache()
    print(f"Mel onbellegi hazir: {len(train_items)} egitim klibi ({(time.time() - t_cache) / 60.0:.2f} dk)", flush=True)

    # 3) Zero-Shot BigVGAN v2 taban cizgisini kaydet
    G_raw = bigvgan_model.to(device).float()
    G_raw.eval()
    with torch.inference_mode():
        zs_wav10 = G_raw(val_mel_cfg10.to(device)).squeeze().float().cpu().numpy()
        zs_wav125 = G_raw(val_mel_cfg125.to(device)).squeeze().float().cpu().numpy()

    L_val = min(len(val_real_wav), len(zs_wav10), len(zs_wav125))
    val_real_wav = val_real_wav[:L_val]
    zs_wav10 = zs_wav10[:L_val]
    zs_wav125 = zs_wav125[:L_val]
    write_wav_24k(os.path.join(args.out_dir, "val_orijinal.wav"), val_real_wav)
    write_wav_24k(os.path.join(args.out_dir, "val_zeroshot_cfg10.wav"), zs_wav10)

    mel_gpu = GPUMelExtractor(h_bv).to(device)
    stft_gpu = GPUSTFTLoss().to(device)
    anti_comb_gpu = AntiCombImpedanceLoss(sr=SR).to(device) if args.anti_comb_weight > 0.0 else None

    @torch.no_grad()
    def eval_generator(g_model, mel_in):
        g_model.eval()
        w = g_model(mel_in.to(device)).squeeze().float().cpu().numpy()[:L_val]
        tw = torch.from_numpy(w).unsqueeze(0).to(device)
        tr = torch.from_numpy(val_real_wav).unsqueeze(0).to(device)
        mg = mel_gpu(tw)
        mr = mel_gpu(tr)
        tm = min(mg.shape[-1], mr.shape[-1])
        m_l1 = float(F.l1_loss(mg[..., :tm], mr[..., :tm]).item())
        s_l = float(mr_stft_loss(tw, tr))
        return w, m_l1, s_l

    _, zs_mel10, zs_stft10 = eval_generator(G_raw, val_mel_cfg10)
    _, zs_mel125, zs_stft125 = eval_generator(G_raw, val_mel_cfg125)
    zs_diag = full_acoustic_report(val_real_wav, zs_wav10)
    print(f"ZERO-SHOT TABAN (CFG=1.0): Mel100={zs_mel10:.4f} | MR-STFT={zs_stft10:.4f} | F0={zs_diag['f0_corr']} ({zs_diag['f0_med_err_hz']} Hz)", flush=True)

    # 4) Fine-Tune Kurulumu: EMA + MPD/MRD + AdamW (Tam FP32 G + guvenli grad clip)
    G_ema = copy.deepcopy(G_raw).eval()
    for p in G_ema.parameters():
        p.requires_grad_(False)

    D_raw = CombinedDiscriminator().to(device)
    G = nn.DataParallel(G_raw) if n_gpus >= 2 else G_raw
    D = nn.DataParallel(D_raw) if n_gpus >= 2 else D_raw

    opt_g = torch.optim.AdamW(G_raw.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D_raw.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(1, args.max_steps - args.d_warmup_steps), eta_min=args.lr_g * 0.1)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.max_steps, eta_min=args.lr_d * 0.1)

    ds = VocoderFTDataset(train_items, seg_frames=args.seg_frames, p_real_mel=0.15)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    hist_steps, hist_mel_tr, hist_stft_tr, hist_d_tr = [], [], [], []
    val_steps, val_mel_hist, val_stft_hist = [0], [zs_mel10], [zs_stft10]
    best_val_score = zs_mel10 + 0.35 * zs_stft10
    best_state = {k: v.detach().cpu().half() for k, v in G_ema.state_dict().items()}
    best_step = 0

    step = 0
    skipped_nan = 0
    t_ft = time.time()
    acc_mel, acc_stft, acc_d, acc_n = 0.0, 0.0, 0.0, 0

    while step < args.max_steps:
        for mel_b, wav_b in loader:
            if step >= args.max_steps:
                break
            if (time.time() - t0_all) / 60.0 >= args.max_minutes:
                print(f"Zaman tavani ({args.max_minutes} dk) doldu, temiz kapanis.", flush=True)
                step = args.max_steps
                break

            step += 1
            mel_b = mel_b.to(device, non_blocking=True)
            wav_b = wav_b.to(device, non_blocking=True)

            # --- 1) Discriminator step ---
            G.eval() if step <= args.d_warmup_steps else G.train()
            D.train()
            with torch.no_grad():
                wav_fake_det = G(mel_b)
                L_b = min(wav_fake_det.shape[-1], wav_b.shape[-1])
                wav_fake_det = wav_fake_det[..., :L_b]
                wav_real = wav_b[..., :L_b]

            real_outs, _ = D(wav_real)
            fake_outs, _ = D(wav_fake_det)
            loss_d = 0.0
            for ro, fo in zip(real_outs, fake_outs):
                loss_d = loss_d + torch.mean((1.0 - ro) ** 2) + torch.mean(fo ** 2)
            loss_d = loss_d / len(real_outs)

            if torch.isfinite(loss_d):
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(D_raw.parameters(), 1.0)
                opt_d.step()
            sched_d.step()

            # --- 2) Generator step (D isinmasindan sonra) ---
            loss_mel_val = 0.0
            loss_stft_val = 0.0
            if step > args.d_warmup_steps:
                G.train()
                D.eval()
                wav_fake = G(mel_b)
                L_b = min(wav_fake.shape[-1], wav_b.shape[-1])
                wav_fake = wav_fake[..., :L_b]
                wav_real = wav_b[..., :L_b]

                mel_fake = mel_gpu(wav_fake)
                mel_real = mel_gpu(wav_real)
                tm = min(mel_fake.shape[-1], mel_real.shape[-1])
                loss_mel = F.l1_loss(mel_fake[..., :tm], mel_real[..., :tm])
                loss_stft = stft_gpu(wav_fake, wav_real)

                # Smooth adversarial ramp: 0 -> 1 over 1000 steps
                adv_w = min(1.0, float(step - args.d_warmup_steps) / 1000.0)
                with torch.no_grad():
                    _, real_fmaps = D(wav_real)
                fake_outs_g, fake_fmaps = D(wav_fake)

                loss_adv = 0.0
                for fo in fake_outs_g:
                    loss_adv = loss_adv + torch.mean((1.0 - fo) ** 2)
                loss_adv = loss_adv / len(fake_outs_g)

                loss_fm = 0.0
                n_fm = 0
                for rf, ff in zip(real_fmaps, fake_fmaps):
                    for r_t, f_t in zip(rf, ff):
                        loss_fm = loss_fm + F.l1_loss(f_t, r_t.detach())
                        n_fm += 1
                loss_fm = loss_fm / max(1, n_fm)

                loss_g = 45.0 * loss_mel + 2.0 * loss_stft + adv_w * (1.0 * loss_adv + 2.0 * loss_fm)
                if anti_comb_gpu is not None:
                    loss_imp, loss_env_imp, loss_cp = anti_comb_gpu(wav_fake, wav_real)
                    loss_g = loss_g + args.anti_comb_weight * (6.0 * loss_imp + 8.0 * loss_env_imp + 1.5 * loss_cp)

                if torch.isfinite(loss_g):
                    opt_g.zero_grad(set_to_none=True)
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(G_raw.parameters(), 1.0)
                    opt_g.step()
                    update_ema(G_ema, G_raw, decay=0.999)
                    loss_mel_val = float(loss_mel.item())
                    loss_stft_val = float(loss_stft.item())
                else:
                    skipped_nan += 1
                    opt_g.zero_grad(set_to_none=True)
                sched_g.step()

            acc_mel += loss_mel_val
            acc_stft += loss_stft_val
            acc_d += float(loss_d.item()) if torch.isfinite(loss_d) else 0.0
            acc_n += 1

            if step in (100, args.d_warmup_steps) or step % 500 == 0:
                hist_steps.append(step)
                hist_mel_tr.append(acc_mel / max(1, acc_n))
                hist_stft_tr.append(acc_stft / max(1, acc_n))
                hist_d_tr.append(acc_d / max(1, acc_n))
                acc_mel = acc_stft = acc_d = 0.0
                acc_n = 0

                if step >= args.d_warmup_steps:
                    _, vm10, vs10 = eval_generator(G_ema, val_mel_cfg10)
                    val_steps.append(step)
                    val_mel_hist.append(vm10)
                    val_stft_hist.append(vs10)
                    score = vm10 + 0.35 * vs10
                    tag = ""
                    if score < best_val_score:
                        best_val_score = score
                        best_step = step
                        best_state = {k: v.detach().cpu().half() for k, v in G_ema.state_dict().items()}
                        tag = " *BEST*"
                    vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
                    el_m = (time.time() - t_ft) / 60.0
                    print(
                        f"Step {step:5d}/{args.max_steps} | D {hist_d_tr[-1]:.3f} | TrMel {hist_mel_tr[-1]:.4f} | "
                        f"ValMel {vm10:.4f} | ValSTFT {vs10:.4f} | VRAM {vram:.2f} GB | {el_m:.1f} dk{tag}",
                        flush=True,
                    )
                else:
                    print(f"Step {step:5d} (D warmup) | D {hist_d_tr[-1]:.3f}", flush=True)

    # 5) En iyi EMA agirliklarini yukle ve final testlerini uret
    print(f"\nFinal degerlendirme: best_step={best_step} (skipped_nan={skipped_nan})", flush=True)
    G_ema.load_state_dict({k: v.float().to(device) for k, v in best_state.items()})
    ft_wav10, ft_mel10, ft_stft10 = eval_generator(G_ema, val_mel_cfg10)
    ft_wav125, ft_mel125, ft_stft125 = eval_generator(G_ema, val_mel_cfg125)

    write_wav_24k(os.path.join(args.out_dir, "val_ft_bigvgan_cfg10.wav"), ft_wav10)
    write_wav_24k(os.path.join(args.out_dir, "val_ft_bigvgan_cfg125.wav"), ft_wav125)

    ft_diag10 = full_acoustic_report(val_real_wav, ft_wav10)
    ft_diag125 = full_acoustic_report(val_real_wav, ft_wav125)

    ckpt_path = os.path.join(args.out_dir, "bigvgan_v2_ft_gen.pt")
    torch.save({
        "generator_fp16": best_state,
        "best_step": best_step,
        "total_steps": step,
        "zeroshot_mel10": round(zs_mel10, 4),
        "zeroshot_stft10": round(zs_stft10, 4),
        "ft_mel10": round(ft_mel10, 4),
        "ft_stft10": round(ft_stft10, 4),
        "ft_mel125": round(ft_mel125, 4),
        "ft_stft125": round(ft_stft125, 4),
    }, ckpt_path)
    ckpt_mb = os.path.getsize(ckpt_path) / (1024 * 1024)

    # 6) Karsilastirma grafigi
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(val_steps, val_mel_hist, marker="o", color="#2563eb", lw=2, label=f"Val Mel100 (ZS {zs_mel10:.4f} -> FT {ft_mel10:.4f})")
    axes[0].axhline(zs_mel10, color="#94a3b8", ls="--", lw=1.2, label="Zero-Shot Taban")
    axes[0].set_title("BigVGAN v2 Ince Ayar: Val Mel100 L1")
    axes[0].set_xlabel("Adim (Step)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(val_steps, val_stft_hist, marker="o", color="#16a34a", lw=2, label=f"Val MR-STFT (ZS {zs_stft10:.4f} -> FT {ft_stft10:.4f})")
    axes[1].axhline(zs_stft10, color="#94a3b8", ls="--", lw=1.2, label="Zero-Shot Taban")
    axes[1].set_title("BigVGAN v2 Ince Ayar: Val MR-STFT")
    axes[1].set_xlabel("Adim (Step)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "bigvgan_ft_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "BigVGAN v2 Fine-Tune (Flow v2 Mel + MPD/MRD + EMA + AntiComb)" if args.anti_comb_weight > 0 else "BigVGAN v2 Fine-Tune (Flow v2 Mel + MPD/MRD + EMA)",
        "anti_comb_weight": args.anti_comb_weight,
        "gpu": gpu_name,
        "peak_vram_gb_per_gpu": round((torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0, 2),
        "total_steps": step,
        "best_step": best_step,
        "skipped_nan": skipped_nan,
        "val_clip": os.path.basename(val_file),
        "zeroshot_cfg10": {"mel100": round(zs_mel10, 4), "mrstft": round(zs_stft10, 4), "diag": zs_diag},
        "ft_cfg10": {"mel100": round(ft_mel10, 4), "mrstft": round(ft_stft10, 4), "diag": ft_diag10},
        "ft_cfg125": {"mel100": round(ft_mel125, 4), "mrstft": round(ft_stft125, 4), "diag": ft_diag125},
        "ckpt_mb": round(ckpt_mb, 2),
        "elapsed_min": round((time.time() - t0_all) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "bigvgan_ft_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== BIGVGAN V2 FINE-TUNE OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
