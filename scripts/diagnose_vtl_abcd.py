#!/usr/bin/env python3
"""
Seslab Faz 5.0 — VTL Akustik Govde A/B/C/D/E Teshis Testi
Ayni Noriko dogrulama cumlesinin 5 asamasini yan yana uretir ve spektral/akustik olarak olcer:
  A) Gercek Noriko studyo kaydi (tavan referans)
  B) Gercek W3 30-Motor -> Ham VTL (Flow/BigVGAN yok)
  C) Gercek W3 30-Motor -> Ham VTL -> FlowMelNet + BigVGAN (mevcut restorasyon tavani)
  D) Faz 3.4 TTS 30-Motor -> Ham VTL (Flow/BigVGAN yok)
  E) Faz 3.4 TTS 30-Motor -> Ham VTL -> FlowMelNet + BigVGAN (tam uctan uca)
"""

import io
import os
import sys
import json
import time
import tarfile
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gdrive_sync import GDriveClient
from train_flow_bigvgan import (
    SR, HOP_LENGTH, N_MELS,
    FlowMelNet, sample_ode_midpoint, load_bigvgan_v2, write_wav_24k,
)
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    extract_f0_voicing_energy_female,
    compute_buzz93_db,
    char_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import SR_MOTOR_TTS, align_rms
from train_noriko_faz3_4_tts import Faz34MultilingualMotorTTS
from f34_prosody_g2p import (
    ja_text_to_f34_with_wb,
    inject_pauses_and_measure_rate_f34,
)
from demo_faz4_1_modules import synthesize_motor100_clean_pauses


BANDS = [
    ("0-300Hz", 0.0, 300.0),
    ("0.3-1kHz", 300.0, 1000.0),
    ("1-4kHz", 1000.0, 4000.0),
    ("4-8kHz", 4000.0, 8000.0),
    ("8-12kHz", 8000.0, 12000.0),
]


def compute_ltas(wav: np.ndarray, sr: int = SR):
    freqs, psd = welch(wav.astype(np.float64), fs=sr, nperseg=2048, noverlap=1024)
    psd_db = 10.0 * np.log10(psd + 1e-12)
    band_db = {}
    for name, f0, f1 in BANDS:
        m = (freqs >= f0) & (freqs < f1)
        band_db[name] = round(float(10.0 * np.log10(np.mean(psd[m]) + 1e-12)), 2) if np.any(m) else -120.0
    return freqs, psd_db, band_db


def compute_aligned_mel_l1(wav_a: np.ndarray, wav_b: np.ndarray, get_mel_spec, h_bv, device):
    n = min(len(wav_a), len(wav_b))
    with torch.no_grad():
        ma = get_mel_spec(torch.from_numpy(wav_a[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        mb = get_mel_spec(torch.from_numpy(wav_b[:n].astype(np.float32)).unsqueeze(0).to(device), h_bv).squeeze(0)
        t = min(ma.shape[1], mb.shape[1])
        l1 = float(torch.mean(torch.abs(ma[:, :t] - mb[:, :t])).item())
        return round(l1, 4), ma[:, :t].cpu().numpy(), mb[:, :t].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_diag")
    parser.add_argument("--out-dir", default="/content/vtl_diag_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== VTL A/B/C/D/E TESHIS TESTI | DEVICE: {device} ===", flush=True)

    gd = GDriveClient()

    # 1) Gerekli dosyalari indir
    val_tar = os.path.join(args.work_dir, "noriko_init_vtl_val.tar")
    ipa_json = os.path.join(args.work_dir, "noriko_20h_ipa_transcripts.json")
    f34_p = os.path.join(args.work_dir, "noriko_tts_f34_ja_tr_female.pt")
    flow_p = os.path.join(args.work_dir, "noriko_flow_v23_ep500.pt")
    bv_p = os.path.join(args.work_dir, "noriko_bigvgan_v2_ft_dalgazarf.pt")

    gd.download_file(args.drive_ja, "noriko_init_vtl_val.tar", val_tar)
    gd.download_file(args.drive_ja, "noriko_20h_ipa_transcripts.json", ipa_json)
    gd.download_file(args.drive_s3, "noriko_tts_f34_ja_tr_female.pt", f34_p)
    gd.download_file(args.drive_s3, "noriko_flow_v23_ep500.pt", flow_p)
    gd.download_file(args.drive_s3, "noriko_bigvgan_v2_ft_dalgazarf.pt", bv_p)

    with open(ipa_json, "r", encoding="utf-8") as f:
        ja_meta = json.load(f)
    ja_recs = ja_meta["records"] if isinstance(ja_meta, dict) and "records" in ja_meta else ja_meta

    # 2) Ilk uygun Noriko val klibini sec (6-15 sn arasi, net konusan ornek)
    picked = None
    with tarfile.open(val_tar, "r") as tf:
        for mem in tf.getmembers():
            if not mem.name.endswith(".npz"):
                continue
            cid = os.path.splitext(os.path.basename(mem.name))[0]
            rec = ja_recs.get(cid)
            if not rec or not rec.get("ipa"):
                continue
            d = np.load(io.BytesIO(tf.extractfile(mem).read()))
            mp = d["motor30"].astype(np.float32)
            wav24 = d["real_wav"].astype(np.float32) / 32768.0
            dur_s = mp.shape[0] / SR_VTL_DEFAULT
            if 6.0 <= dur_s <= 15.0:
                txt = rec.get("ja_text", "") or rec.get("text", "")
                items_wb = ja_text_to_f34_with_wb(txt, fallback_ipa=rec.get("ipa"))
                if len(items_wb) >= 8:
                    picked = (cid, txt, wav24, mp, items_wb)
                    break

    if picked is None:
        raise RuntimeError("Val tar icinde uygun Noriko klibi bulunamadi!")

    cid, ref_txt, real_wav, real_m400, items_wb = picked
    real_wav = align_rms(real_wav, 0.085)
    print(f"[KLIP SECILDI] cid={cid} | dur={len(real_wav)/SR:.2f}s | txt={ref_txt}", flush=True)

    # 3) FlowMelNet + BigVGAN + Faz 3.4 TTS yukle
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

    ck_tts = torch.load(f34_p, map_location=device, weights_only=False)
    vocab = ck_tts["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id.get("<unk>", 1)
    m_mean = np.asarray(ck_tts["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck_tts["m_std"], dtype=np.float32)
    m_lo = np.asarray(ck_tts["m_lo"], dtype=np.float32)
    m_hi = np.asarray(ck_tts["m_hi"], dtype=np.float32)
    tts = Faz34MultilingualMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device).eval()
    tts.load_state_dict({k: v.to(device) for k, v in ck_tts["model_ema"].items()})
    del ck_tts

    def motor400_to_vtl_and_restored(m400: np.ndarray, tag: str):
        raw_vtl = align_rms(synth_vtl_400hz(m400, args.speaker, args.work_dir, tag), 0.085)
        with torch.no_grad():
            vm = get_mel_spec(torch.from_numpy(raw_vtl).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
        n_fr = vm.shape[1]
        mp_93 = F.interpolate(
            torch.from_numpy(m400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
        ).squeeze(0).numpy()
        pros = extract_f0_voicing_energy_female(raw_vtl, n_fr)
        c33 = np.concatenate([mp_93, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
        cond = np.concatenate([(vm - f_vtl_mean) / f_vtl_std, (c33 - f_c33_mean) / f_c33_std], axis=0)
        with torch.inference_mode():
            pred_n = sample_ode_midpoint(
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device),
                steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42,
            )
            pred_m = pred_n * f_real_std + f_real_mean
            restored = bigvgan_model(pred_m).squeeze().float().cpu().numpy()
        restored = align_rms(restored, 0.085)
        return raw_vtl, restored

    # 4) A, B, C uret (Gercek ses ve Gercek 30-motor)
    print("[ADIM B & C] Gercek 30-motor -> Ham VTL + FlowMelNet/BigVGAN...", flush=True)
    raw_vtl_real, restored_real = motor400_to_vtl_and_restored(real_m400, "diag_real")

    # 5) D, E uret (Faz 3.4 TTS 30-motor)
    print("[ADIM D & E] Faz 3.4 TTS 30-motor -> Ham VTL + FlowMelNet/BigVGAN...", flush=True)
    t_100 = max(12, int(round(real_m400.shape[0] * (SR_MOTOR_TTS / SR_VTL_DEFAULT))))
    m100_real = F.interpolate(
        torch.from_numpy(real_m400.T).unsqueeze(0), size=t_100, mode="linear", align_corners=False
    ).squeeze(0).numpy().astype(np.float32)
    ipa_l, we, lg, ac, tn, s_rate, _ = inject_pauses_and_measure_rate_f34(
        real_wav, items_wb, motor100=m100_real, sr=SR
    )
    ids = np.array([tok2id.get(t, unk_id) for t in ipa_l], dtype=np.int64)
    m100_n, _ = synthesize_motor100_clean_pauses(
        tts,
        torch.from_numpy(ids).unsqueeze(0).to(device),
        torch.from_numpy(we.astype(np.int64)).unsqueeze(0).to(device),
        torch.from_numpy(lg.astype(np.int64)).unsqueeze(0).to(device),
        torch.from_numpy(ac.astype(np.int64)).unsqueeze(0).to(device),
        torch.from_numpy(tn.astype(np.int64)).unsqueeze(0).to(device),
        lang_id=0, spk_id=0, speaking_rate=float(s_rate),
        tok2id=tok2id, steps=24, cfg_scale=1.5, length_scale=1.0, dur_temp=0.55, pause_scale=1.0, seed=42,
    )
    m100_tts = np.clip(m100_n * m_std[:, None] + m_mean[:, None], m_lo[:, None], m_hi[:, None])
    n_400_tts = max(20, int(round(m100_tts.shape[1] * (SR_VTL_DEFAULT / SR_MOTOR_TTS))))
    m400_tts = F.interpolate(
        torch.from_numpy(m100_tts).unsqueeze(0), size=n_400_tts, mode="linear", align_corners=False
    ).squeeze(0).numpy().T
    raw_vtl_tts, restored_tts = motor400_to_vtl_and_restored(m400_tts, "diag_tts")

    stages = [
        ("A_real_noriko", "diag_A_real_noriko.wav", "A: Gercek Noriko", real_wav),
        ("B_real_motor_raw_vtl", "diag_B_real_motor_raw_vtl.wav", "B: Gercek Motor -> Ham VTL", raw_vtl_real),
        ("C_real_motor_restored", "diag_C_real_motor_vtl_flow_bv.wav", "C: Gercek Motor -> VTL+Flow+BV", restored_real),
        ("D_tts_f34_raw_vtl", "diag_D_tts_f34_raw_vtl.wav", "D: TTS F3.4 -> Ham VTL", raw_vtl_tts),
        ("E_tts_f34_restored", "diag_E_tts_f34_vtl_flow_bv.wav", "E: TTS F3.4 -> VTL+Flow+BV", restored_tts),
    ]

    for _, fn, _, w in stages:
        write_wav_24k(os.path.join(args.out_dir, fn), w)

    # 6) Whisper CER + Akustik & Spektral Olcumler
    print("[OLCUM] Whisper medium + LTAS + Buzz93 hesaplaniyor...", flush=True)
    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    from scipy.signal import resample_poly
    results = {}
    ltas_curves = {}
    ref_bands = None

    for key, fn, label, w in stages:
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        out = asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"})
        hyp = (out.get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        p_out = extract_f0_voicing_energy_female(w, max(4, len(w) // HOP_LENGTH))
        vm = p_out[:, 2] > 0.5
        f0v = p_out[vm, 0] if vm.any() else np.array([0.0])
        freqs, psd_db, band_db = compute_ltas(w, sr=SR)
        ltas_curves[key] = (freqs, psd_db, label)
        if ref_bands is None:
            ref_bands = band_db

        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = None
        if key in ("B_real_motor_raw_vtl", "C_real_motor_restored"):
            mel_l1, _, _ = compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)

        results[key] = {
            "wav": fn,
            "label": label,
            "dur_s": round(len(w) / float(SR), 2),
            "f0_med_hz": round(float(np.median(f0v)), 1),
            "f0_std_hz": round(float(np.std(f0v)), 1),
            "buzz93_db": buzz,
            "cer_pct": cer,
            "mel_l1_vs_real": mel_l1,
            "band_db": band_db,
            "delta_band_db_vs_real": delta_bands,
            "hyp": hyp,
        }

    # 7) 4-Panelli Teshis Grafigi
    _, mel_A, mel_B = compute_aligned_mel_l1(real_wav, raw_vtl_real, get_mel_spec, h_bv, device)
    _, _, mel_C = compute_aligned_mel_l1(real_wav, restored_real, get_mel_spec, h_bv, device)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)

    # Panel 1: LTAS (0-12 kHz)
    colors = {
        "A_real_noriko": "#111827",
        "B_real_motor_raw_vtl": "#dc2626",
        "C_real_motor_restored": "#2563eb",
        "E_tts_f34_restored": "#16a34a",
    }
    for k in ["A_real_noriko", "B_real_motor_raw_vtl", "C_real_motor_restored", "E_tts_f34_restored"]:
        fr, pdb, lbl = ltas_curves[k]
        # Hafif gorunurluk icin hareketli ortalama
        kern = np.ones(9) / 9.0
        pdb_s = np.convolve(pdb, kern, mode="same")
        axes[0, 0].plot(fr / 1000.0, pdb_s, label=lbl, color=colors[k], lw=2.0 if k == "A_real_noriko" else 1.6)
    axes[0, 0].set_title("Uzun-Donem Ortalama Spektrum (LTAS, 0-12 kHz)")
    axes[0, 0].set_xlabel("Frekans (kHz)")
    axes[0, 0].set_ylabel("Guc Yogunlugu (dB/Hz)")
    axes[0, 0].set_xlim(0, 12)
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    # Panel 2: Frekans Bandi Farklari (Delta dB vs Real Noriko)
    bnames = [b[0] for b in BANDS]
    x = np.arange(len(bnames))
    w_bar = 0.25
    axes[0, 1].bar(x - w_bar, [results["B_real_motor_raw_vtl"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="B: Ham VTL", color="#dc2626")
    axes[0, 1].bar(x, [results["C_real_motor_restored"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="C: Gercek Motor+Flow+BV", color="#2563eb")
    axes[0, 1].bar(x + w_bar, [results["E_tts_f34_restored"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="E: TTS+Flow+BV", color="#16a34a")
    axes[0, 1].axhline(0.0, color="#111827", lw=1.0)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(bnames)
    axes[0, 1].set_title("Gercek Noriko'ya Gore Bant Enerji Farki (Delta dB)")
    axes[0, 1].set_ylabel("Delta dB (0 = Gercek Noriko)")
    axes[0, 1].grid(axis="y", alpha=0.25)
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Buzz93 & CER Kiyasi (A..E)
    short_lbls = ["A: Real", "B: RawVTL", "C: M+Flow", "D: TTS+VTL", "E: TTS+Flow"]
    keys_all = [s[0] for s in stages]
    buzz_vals = [results[k]["buzz93_db"] for k in keys_all]
    cer_vals = [results[k]["cer_pct"] for k in keys_all]
    ax3 = axes[1, 0]
    x3 = np.arange(len(short_lbls))
    ax3.bar(x3 - 0.18, buzz_vals, 0.35, label="Buzz93 (dB, dusuk=temiz)", color="#7c3aed")
    ax3.axhline(0.0, color="#374151", lw=0.8, ls="--")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(short_lbls, fontsize=8.5)
    ax3.set_ylabel("Buzz93 (dB)", color="#7c3aed")
    ax3_r = ax3.twinx()
    ax3_r.plot(x3 + 0.18, cer_vals, "o-", color="#ea580c", lw=2.0, label="Whisper CER (%)")
    ax3_r.set_ylabel("CER (%)", color="#ea580c")
    ax3.set_title("Asama Bazli Buzz93 (dB) ve Anlasilirlik (CER %)")
    ax3.grid(axis="y", alpha=0.25)

    # Panel 4: Ilk 3.5 sn Mel-Spektrogram Mutlak Fark Haritasi (|A - B| ustte, |A - C| altta)
    n_show = min(mel_A.shape[1], int(3.5 * SR / HOP_LENGTH))
    diff_B = np.abs(mel_A[:, :n_show] - mel_B[:, :n_show])
    diff_C = np.abs(mel_A[:, :n_show] - mel_C[:, :n_show])
    stacked = np.vstack([diff_B, np.zeros((4, n_show)), diff_C])
    im = axes[1, 1].imshow(stacked, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=2.5)
    axes[1, 1].set_title("Ilk 3.5 sn Mel Hatasi: Ust=|Real-HamVTL|, Alt=|Real-FlowBV|")
    axes[1, 1].set_xlabel("Mel Karesi")
    axes[1, 1].set_ylabel("Mel Kanallari (Alt: Flow+BV | Ust: Ham VTL)")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "vtl_abcd_teshis_grafik.png")
    plt.savefig(fig_path, dpi=140)
    plt.close(fig)

    summary = {
        "cid": cid,
        "ref_txt": ref_txt,
        "elapsed_s": round(time.time() - t0, 1),
        "stages": results,
    }
    sum_path = os.path.join(args.out_dir, "vtl_abcd_teshis_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    # 8) Medya paketini Drive'a yukle
    tar_p = os.path.join(args.out_dir, "vtl_abcd_teshis_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in [s[1] for s in stages] + ["vtl_abcd_teshis_grafik.png", "vtl_abcd_teshis_summary.json"]:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd.upload_file(tar_p, args.drive_s3, "vtl_abcd_teshis_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/vtl_abcd_teshis_media.tar.gz", flush=True)
    print("=== VTL A/B/C/D/E TESHIS TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
