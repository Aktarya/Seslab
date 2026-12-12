#!/usr/bin/env python3
"""
Seslab Adim 2c: Baloncuk/Titreme Cozumu + Temiz F0 + Kalibre Voicing Kapisi Testi
Hazir egitilmis vtl_surrogate_gen.pt kullanarak yeniden egitim yapmadan 4 varyanti
gercek VTL 2.4.2 ile sentezler ve olcer:
  D1_f0_opt               : Temiz F0 kilitli + duz optimizasyon (Voicing kapisi yok)
  D2_f0_pause_opt         : Temiz F0 kilitli + sadece tam sessiz duraklamada yumusak PR kapisi + opt
  D3_smooth_f0_opt        : Fiziksel alcak geciren filtreli (Gaussian LP) + Temiz F0 + ikincil glottis sabitli opt
  D4_smooth_f0_calgate_opt: D3 + kalibre edilmis nazik sessizlik/unsuz kapisi (sesli kareyi bogmadan)
"""

import argparse
import datetime
import json
import math
import os
import shutil
import sys
import time
import tarfile
import urllib.request
import zipfile

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_v2 import SR, HOP_LENGTH, N_MELS, write_wav_24k
from train_vtl_surrogate_opt import (
    VTLSurrogateNet,
    compute_mel100,
    synth_vtl_geometric,
    evaluate_wav,
)


def download_clip_c4_1064(repo: str, tag: str, data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    for root, _, files in os.walk(data_dir):
        for fn in files:
            if "1064" in fn and fn.endswith(".npz"):
                return os.path.join(root, fn)

    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(url, headers={"User-Agent": "Seslab"})
    with urllib.request.urlopen(req) as r:
        rel = json.loads(r.read().decode())

    assets = rel.get("assets", [])
    target_assets = [a for a in assets if "c4" in a["name"].lower() or "chunk4" in a["name"].lower() or "04" in a["name"].lower()]
    if not target_assets:
        target_assets = assets

    for a in target_assets:
        zp = os.path.join(data_dir, a["name"])
        if not os.path.isfile(zp):
            print(f"Indiriliyor: {a['name']}...", flush=True)
            urllib.request.urlretrieve(a["browser_download_url"], zp)
        if zp.endswith(".zip"):
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    if "1064" in member and member.endswith(".npz"):
                        zf.extract(member, data_dir)
                        return os.path.join(data_dir, member)
        elif zp.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(zp, "r:*") as tf:
                for member in tf.getmembers():
                    if "1064" in member.name and member.name.endswith(".npz"):
                        tf.extract(member, data_dir)
                        return os.path.join(data_dir, member.name)
    raise RuntimeError("clip_c4_1064.npz bulunamadi!")


def inject_clean_f0(motor30_T30: np.ndarray, real_wav: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """Sadece gercek pYIN F0 egrisini ch19'a yazar; hicbir basinc/genlik parametresine dokunmaz."""
    m = motor30_T30.copy().astype(np.float32)
    T = len(m)
    f0_r, voiced_r, _ = librosa.pyin(real_wav, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    k = min(T, len(f0_r))
    f0_r, voiced_r = f0_r[:k], voiced_r[:k]
    valid = voiced_r & np.isfinite(f0_r)
    if valid.sum() > 5:
        idx = np.arange(k)
        f0_interp = np.interp(idx, idx[valid], f0_r[valid]).astype(np.float32)
        # Hafif 30ms medyan/ortalama yumusatma: pYIN'in tek karelik sicramalarini temizler
        f0_smooth = uniform_filter1d(f0_interp, size=3)
        m[:k, 19] = np.clip(f0_smooth, g_lo[0], g_hi[0])
    return m


def apply_soft_pause_gate(motor30_T30: np.ndarray, real_wav: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """Sadece gercekten sessiz duraklamalarda (RMS cok dusukken) PR'yi nazikce kisar; sesli kareye dokunmaz."""
    m = motor30_T30.copy().astype(np.float32)
    T = len(m)
    rms_fr = librosa.feature.rms(y=real_wav, frame_length=1024, hop_length=HOP_LENGTH)[0]
    k = min(T, len(rms_fr))
    rms_s = uniform_filter1d(rms_fr[:k], size=5)
    # 0.003 alti tam sessizlik -> 0, 0.012 ustu konusma -> 1.0 (sesli harflere hic dokunmaz)
    speech_gate = np.clip((rms_s - 0.003) / 0.009, 0.0, 1.0).astype(np.float32)
    m[:k, 20] = np.clip(m[:k, 20] * speech_gate, g_lo[1], g_hi[1])
    return m


def apply_calibrated_voicing_gate(motor30_T30: np.ndarray, real_wav: np.ndarray, g_lo, g_hi) -> np.ndarray:
    """
    Kalibre edilmis nazik Voicing kapisi:
    - Tam sessiz duraklamalarda PR'yi (ch20) sifirlar.
    - Kesin sessiz unsuzlerde (vprob < 0.15) sesli harfleri bogmadan sadece RA'yi (ch25) %25'e ceker
      ve PR'yi korur (ses tellerinin titresme esigini sesli harflerde asla dusurmez).
    """
    m = apply_soft_pause_gate(motor30_T30, real_wav, g_lo, g_hi)
    T = len(m)
    _, _, vprob_r = librosa.pyin(real_wav, fmin=55, fmax=450, sr=SR, hop_length=HOP_LENGTH)
    k = min(T, len(vprob_r))
    vprob_s = uniform_filter1d(np.nan_to_num(vprob_r[:k], nan=0.0).astype(np.float32), size=5)
    # Sadece kesinlikle sessiz (vprob < 0.18) karelerde RA'yi kismak icin cok nazik gecis
    ra_gate = np.clip((vprob_s - 0.05) / 0.20, 0.15, 1.0).astype(np.float32)
    m[:k, 25] = np.clip(m[:k, 25] * ra_gate, g_lo[6], g_hi[6])
    return m


def make_gaussian_kernel(sigma: float, device) -> torch.Tensor:
    radius = int(math.ceil(3.0 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    ker = torch.exp(-0.5 * (x / sigma) ** 2)
    ker = ker / ker.sum()
    return ker.view(1, 1, -1)  # [1, 1, K]


def apply_lowpass_1d(x: torch.Tensor, ker: torch.Tensor) -> torch.Tensor:
    # x: [1, C, T], ker: [1, 1, K]
    C = x.shape[1]
    pad = ker.shape[-1] // 2
    x_pad = F.pad(x, (pad, pad), mode="replicate")
    return F.conv1d(x_pad, ker.expand(C, 1, -1), groups=C)


def optimize_motor30_v2(
    surrogate,
    m_init_30T: np.ndarray,
    target_real_mel_100T: np.ndarray,
    m_mean, m_std, mel_mean, mel_std,
    lo_30, hi_30,
    device,
    steps: int = 500,
    lr: float = 0.03,
    lowpass_sigma: float = 0.0,
    lock_channels=None,
    vel_w: float = 0.08,
    acc_w: float = 0.15,
    anchor_w: float = 0.03,
):
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    t_m_mean = torch.from_numpy(m_mean).unsqueeze(0).to(device)
    t_m_std = torch.from_numpy(m_std).unsqueeze(0).to(device)
    t_mel_mean = torch.from_numpy(mel_mean).unsqueeze(0).to(device)
    t_mel_std = torch.from_numpy(mel_std).unsqueeze(0).to(device)
    t_lo = torch.from_numpy(lo_30).view(1, 30, 1).to(device)
    t_hi = torch.from_numpy(hi_30).view(1, 30, 1).to(device)

    t_init_phys = torch.from_numpy(m_init_30T).unsqueeze(0).to(device)
    t_init_norm = (t_init_phys - t_m_mean) / t_m_std
    t_target_mel = torch.from_numpy(target_real_mel_100T).unsqueeze(0).to(device)

    ker = make_gaussian_kernel(lowpass_sigma, device) if lowpass_sigma > 0 else None

    mask = torch.ones((1, 30, 1), dtype=torch.float32, device=device)
    if lock_channels:
        for ch in lock_channels:
            mask[:, ch, :] = 0.0

    delta = torch.zeros_like(t_init_norm, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    for _ in range(1, steps + 1):
        d_eff = apply_lowpass_1d(delta, ker) if ker is not None else delta
        d_eff = d_eff * mask
        m_norm_raw = t_init_norm + d_eff
        m_phys = torch.clamp(m_norm_raw * t_m_std + t_m_mean, t_lo, t_hi)
        m_norm = (m_phys - t_m_mean) / t_m_std

        pred_mel = surrogate(m_norm) * t_mel_std + t_mel_mean
        loss_mel = F.l1_loss(pred_mel, t_target_mel)
        loss_dmel = 0.30 * F.l1_loss(pred_mel[..., 1:] - pred_mel[..., :-1], t_target_mel[..., 1:] - t_target_mel[..., :-1])

        vel = m_norm[..., 1:] - m_norm[..., :-1]
        acc = vel[..., 1:] - vel[..., :-1]
        loss = loss_mel + loss_dmel + vel_w * vel.pow(2).mean() + acc_w * acc.pow(2).mean() + anchor_w * d_eff.pow(2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        opt.step()
        sched.step()

    with torch.no_grad():
        d_eff = (apply_lowpass_1d(delta, ker) if ker is not None else delta) * mask
        m_final_phys = torch.clamp((t_init_norm + d_eff) * t_m_std + t_m_mean, t_lo, t_hi).squeeze(0).cpu().numpy()
    return m_final_phys.T  # [T, 30]


def param_jitter_score(m_T30: np.ndarray, m_std: np.ndarray) -> float:
    """Normalize edilmis kareler arasi ortalama 2. turev (titreme/ivme siddeti)."""
    m_n = m_T30 / m_std.reshape(1, 30)
    acc = m_n[2:] - 2.0 * m_n[1:-1] + m_n[:-2]
    return round(float(np.sqrt(np.mean(acc ** 2))), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--dataset-tag", default="dataset-5h")
    parser.add_argument("--speaker", default="/content/Seslab/results/antalia_opt.speaker")
    parser.add_argument("--ckpt", default="/content/vtl_surrogate_gen.pt")
    parser.add_argument("--data-dir", default="/content/data")
    parser.add_argument("--out-dir", default="/content/out_smooth")
    parser.add_argument("--opt-steps", type=int, default=500)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0_all = time.time()

    import vocaltractlab_cython as vtl
    shutil.copyfile(os.path.abspath(args.speaker), vtl.DEFAULT_SPEAKER_PATH)
    sr_vtl = float(vtl.get_constants()["sr_internal"])
    t_info = vtl.get_param_info("tract")
    g_info = vtl.get_param_info("glottis")
    t_lo = np.array([float(p["min"]) for p in t_info], dtype=np.float32)
    t_hi = np.array([float(p["max"]) for p in t_info], dtype=np.float32)
    g_lo = np.array([float(p["min"]) for p in g_info], dtype=np.float32)
    g_hi = np.array([float(p["max"]) for p in g_info], dtype=np.float32)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    net = VTLSurrogateNet(in_dim=30, out_dim=N_MELS, dim=384, n_layers=8).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()

    m_mean, m_std = ckpt["m_mean"], ckpt["m_std"]
    mel_mean, mel_std = ckpt["mel_mean"], ckpt["mel_std"]
    lo_30, hi_30 = ckpt["lo_30"], ckpt["hi_30"]

    clip_path = download_clip_c4_1064(args.repo, args.dataset_tag, args.data_dir)
    d = np.load(clip_path)
    real_wav = d["real_int16"].astype(np.float32) / 32768.0
    m_raw = (d["motor30_f16"] if "motor30_f16" in d else d["motor30"]).astype(np.float32)
    mel_basis = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=N_MELS, fmin=0, fmax=12000)
    real_mel = compute_mel100(real_wav, mel_basis)
    n_fr = min(len(m_raw), real_mel.shape[1])
    m_raw = m_raw[:n_fr]
    real_mel = real_mel[:, :n_fr]
    real_wav = real_wav[:n_fr * HOP_LENGTH]
    dur_s = len(real_wav) / float(SR)

    m_f0 = inject_clean_f0(m_raw, real_wav, g_lo, g_hi)
    m_f0_pause = apply_soft_pause_gate(m_f0, real_wav, g_lo, g_hi)
    m_f0_calgate = apply_calibrated_voicing_gate(m_f0, real_wav, g_lo, g_hi)

    # Ikincil glottis kanallari (CA, PL, DP, PS, FL, AS = 23,24,26,27,28,29) + F0 (19)
    lock_f0_only = [19]
    lock_f0_and_sec_glottis = [19, 23, 24, 26, 27, 28, 29]

    t_opt = time.time()
    m_D1 = optimize_motor30_v2(
        net, m_f0.T, real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=args.opt_steps, lr=0.03, lowpass_sigma=0.0, lock_channels=lock_f0_only,
        vel_w=0.08, acc_w=0.15, anchor_w=0.03,
    )
    m_D2 = optimize_motor30_v2(
        net, m_f0_pause.T, real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=args.opt_steps, lr=0.03, lowpass_sigma=0.0, lock_channels=[19, 20],
        vel_w=0.08, acc_w=0.15, anchor_w=0.03,
    )
    # D3: Fiziksel alcak geciren filtre (sigma=2.5 kare ~ 27ms -> ~10-12 Hz kesim) + guclu yumusaklik
    m_D3 = optimize_motor30_v2(
        net, m_f0.T, real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=args.opt_steps, lr=0.035, lowpass_sigma=2.5, lock_channels=lock_f0_and_sec_glottis,
        vel_w=0.25, acc_w=0.60, anchor_w=0.04,
    )
    # D4: D3 + kalibre edilmis nazik sessizlik/unsuz kapisi (PR ve RA yumusak kapi ile korunur)
    m_D4 = optimize_motor30_v2(
        net, m_f0_calgate.T, real_mel, m_mean, m_std, mel_mean, mel_std, lo_30, hi_30, device,
        steps=args.opt_steps, lr=0.035, lowpass_sigma=2.5, lock_channels=lock_f0_and_sec_glottis + [20, 25],
        vel_w=0.25, acc_w=0.60, anchor_w=0.04,
    )
    opt_sec = round(time.time() - t_opt, 1)
    print(f"4 varyant optimizasyonu tamamlandi: {opt_sec} sn", flush=True)

    work_vtl = os.path.join(args.data_dir, "vtl_smooth_work")
    os.makedirs(work_vtl, exist_ok=True)

    variants = [
        ("D1_f0_opt", m_D1),
        ("D2_f0_pause_opt", m_D2),
        ("D3_smooth_f0_opt", m_D3),
        ("D4_smooth_f0_calgate_opt", m_D4),
    ]

    results = {}
    for key, m_arr in variants:
        w = synth_vtl_geometric(m_arr, dur_s, sr_vtl, t_lo, t_hi, g_lo, g_hi, work_vtl, key)
        write_wav_24k(os.path.join(args.out_dir, f"vtl_{key}.wav"), w)
        rep = evaluate_wav(real_wav, w, mel_basis)
        rep["param_jitter"] = param_jitter_score(m_arr, m_std)
        results[key] = rep
        print(
            f"  [{key:24s}] Mel100={rep['mel100_l1']:.4f} | MR-STFT={rep['mrstft']:.4f} | "
            f"F0={rep['f0_corr']} ({rep['f0_med_err_hz']} Hz) | Voiced={rep['gen_voiced']}/{rep['real_voiced']} | "
            f"Jitter={rep['param_jitter']}",
            flush=True,
        )

    raw_jitter = param_jitter_score(m_raw, m_std)
    print(f"  [Referans A_raw jitter   ] Jitter={raw_jitter}", flush=True)

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    names = ["D1: F0+Opt", "D2: F0+Pause", "D3: Smooth+F0", "D4: Smooth+CalGate"]
    mel_v = [results[k]["mel100_l1"] for k, _ in variants]
    stft_v = [results[k]["mrstft"] for k, _ in variants]
    jit_v = [results[k]["param_jitter"] for k, _ in variants]
    f0_v = [results[k]["f0_med_err_hz"] for k, _ in variants]

    x = np.arange(len(names))
    w_b = 0.35
    axes[0].bar(x - w_b / 2, mel_v, width=w_b, color="#2563eb", label="Mel100 L1")
    axes[0].bar(x + w_b / 2, stft_v, width=w_b, color="#16a34a", label="MR-STFT")
    axes[0].axhline(1.5117, color="#2563eb", ls="--", alpha=0.5, label="A_raw Mel (1.51)")
    axes[0].axhline(1.1043, color="#dc2626", ls=":", alpha=0.7, label="C1 Mel (1.10)")
    for i, (mv, sv) in enumerate(zip(mel_v, stft_v)):
        axes[0].text(i - w_b / 2, mv + 0.03, f"{mv:.2f}", ha="center", fontsize=8)
        axes[0].text(i + w_b / 2, sv + 0.03, f"{sv:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12)
    axes[0].set_title("Gercek VTL 2.4.2 Spektral Hata (Dusuk Iyi)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w_b / 2, jit_v, width=w_b, color="#ea580c", label="Param Titreme (Jitter)")
    axes[1].axhline(raw_jitter, color="#ea580c", ls="--", alpha=0.6, label=f"A_raw Jitter ({raw_jitter})")
    ax2 = axes[1].twinx()
    ax2.plot(x, f0_v, color="#7c3aed", marker="o", lw=2, label="F0 Hata (Hz)")
    ax2.set_ylabel("F0 Medyan Hata (Hz)", color="#7c3aed")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12)
    axes[1].set_ylabel("Parametre Titreme (2. Turev RMS)", color="#ea580c")
    axes[1].set_title("Baloncuk/Titreme (Jitter) & F0 Dogrulugu")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "vtl_smooth_opt_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "VTL Smooth Opt + Clean F0 + Calibrated Gate (No Retrain)",
        "opt_sec_4variants": opt_sec,
        "a_raw_param_jitter": raw_jitter,
        "results": results,
        "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "vtl_smooth_opt_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
