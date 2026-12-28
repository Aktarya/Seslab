#!/usr/bin/env python3
"""
Seslab-VTL v0.1 — Ilk C++ Fiziksel Modifikasyon Derleme ve A/B Teshis Testi
Ayni Noriko dogrulama klibi (noriko_val_00001) uzerinde:
  A  : Gercek Noriko studyo kaydi (referans)
  B0 : Eski Ham VTL (stok vocaltractlab-cython, orijinal speaker)
  B1 : Seslab-VTL v0.1 (C++ Yama A+B: yumusak mukozal glottis + 9kHz sibilans/1.2kHz mod)
  B2 : Seslab-VTL v0.1 + Kadin Piriform Kalibrasyonu (length=1.45cm, vol=0.75cm3)
"""

import io
import os
import re
import sys
import json
import time
import shutil
import tarfile
import argparse
import subprocess
import numpy as np
import torch
from scipy.signal import welch, resample_poly

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gdrive_sync import GDriveClient
from train_flow_bigvgan import SR, HOP_LENGTH, load_bigvgan_v2, write_wav_24k
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    extract_f0_voicing_energy_female,
    compute_buzz93_db,
    char_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import align_rms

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
        return round(float(torch.mean(torch.abs(ma[:, :t] - mb[:, :t])).item()), 4)


def patch_vtl_cpp(backend_dir: str):
    """Seslab-VTL v0.1 cerrahi C++ yamalarini uygular."""
    # Yama A: GeometricGlottis.cpp -> yumusak C-infinity mukozal kapanis
    gg_path = os.path.join(backend_dir, "src", "VocalTractLabBackend", "GeometricGlottis.cpp")
    with open(gg_path, "r", encoding="utf-8") as f:
        gg = f.read()
    old_gg = "      if (x < 0.0) { x = 0.0; }"
    new_gg = (
        "      // Seslab-VTL v0.1: yumusak mukozal kapanis (sert kose cizirtisini onler)\n"
        "      const double mucosalEps = 0.008;\n"
        "      x = 0.5 * (x + sqrt(x * x + mucosalEps * mucosalEps)) - 0.5 * mucosalEps;\n"
        "      if (x < 0.0) { x = 0.0; }"
    )
    assert old_gg in gg, "GeometricGlottis.cpp hedef satiri bulunamadi!"
    gg = gg.replace(old_gg, new_gg, 1)
    with open(gg_path, "w", encoding="utf-8") as f:
        f.write(gg)
    print("[YAMA A OK] GeometricGlottis.cpp: yumusak mukozal kapanis (eps=0.008 cm)", flush=True)

    # Yama B: TdsModel.cpp -> kadin sibilans bandi (5kHz -> 9kHz) + hizli aspirasyon modulasyonu
    tds_path = os.path.join(backend_dir, "src", "VocalTractLabBackend", "TdsModel.cpp")
    with open(tds_path, "r", encoding="utf-8") as f:
        tds = f.read()

    old_nc = "const double TdsModel::NOISE_CUTOFF_FREQ = 500.0;"
    new_nc = "const double TdsModel::NOISE_CUTOFF_FREQ = 1200.0; // Seslab-VTL v0.1"
    assert old_nc in tds, "NOISE_CUTOFF_FREQ bulunamadi!"
    tds = tds.replace(old_nc, new_nc, 1)

    old_fr = "        double gain_fricatives = 1.0e-6;\n        double cutoffFreq_fricatives = 5000.0;"
    new_fr = (
        "        double gain_fricatives = 1.45e-6;       // Seslab-VTL v0.1\n"
        "        double cutoffFreq_fricatives = 9000.0;  // Seslab-VTL v0.1 (kadin sibilans bandi)"
    )
    assert old_fr in tds, "cutoffFreq_fricatives bulunamadi!"
    tds = tds.replace(old_fr, new_fr, 1)

    with open(tds_path, "w", encoding="utf-8") as f:
        f.write(tds)
    print("[YAMA B OK] TdsModel.cpp: fricative cutoff 5->9 kHz, gain 1.0->1.45e-6, noise_mod 500->1200 Hz", flush=True)


def make_piriform_tuned_speaker(orig_spk: str, out_spk: str, pf_len: float = 1.45, pf_vol: float = 0.75):
    with open(orig_spk, "r", encoding="utf-8") as f:
        xml = f.read()
    xml_new, n = re.subn(
        r'<piriform_fossa\s+length="[^"]+"\s+volume="[^"]+"\s*/>',
        f'<piriform_fossa length="{pf_len:.4f}" volume="{pf_vol:.4f}" />',
        xml,
        count=1,
    )
    assert n == 1, "speaker XML icinde <piriform_fossa> etiketi bulunamadi!"
    with open(out_spk, "w", encoding="utf-8") as f:
        f.write(xml_new)
    print(f"[SPEAKER OK] Piriform kalibre kopya: length={pf_len} cm, volume={pf_vol} cm3", flush=True)


def run_cmd(cmd, cwd=None):
    print(">>>", cmd, flush=True)
    subprocess.check_call(cmd, shell=True, cwd=cwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_v01")
    parser.add_argument("--out-dir", default="/content/vtl_v01_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--mode", choices=["prepare", "render_new"], required=True)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    state_p = os.path.join(args.work_dir, "v01_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v01_clip_meta.json")

    if args.mode == "prepare":
        print("=== ASAMA 1: VERI INDIR + STOK HAM VTL (B0) SENTEZLE ===", flush=True)
        gd = GDriveClient()
        val_tar = os.path.join(args.work_dir, "noriko_init_vtl_val.tar")
        ipa_json = os.path.join(args.work_dir, "noriko_20h_ipa_transcripts.json")
        gd.download_file(args.drive_ja, "noriko_init_vtl_val.tar", val_tar)
        gd.download_file(args.drive_ja, "noriko_20h_ipa_transcripts.json", ipa_json)

        with open(ipa_json, "r", encoding="utf-8") as f:
            ja_meta = json.load(f)
        ja_recs = ja_meta["records"] if isinstance(ja_meta, dict) and "records" in ja_meta else ja_meta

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
                    picked = (cid, txt, wav24, mp)
                    break

        assert picked is not None, "Uygun Noriko val klibi bulunamadi!"
        cid, ref_txt, real_wav, real_m400 = picked
        real_wav = align_rms(real_wav, 0.085)
        print(f"[KLIP] cid={cid} | dur={len(real_wav)/SR:.2f}s | txt={ref_txt}", flush=True)

        # Stok VTL ile B0 uret
        b0_wav = align_rms(synth_vtl_400hz(real_m400, args.speaker, args.work_dir, "v01_b0_stock"), 0.085)
        np.savez(state_p, real_wav=real_wav, b0_wav=b0_wav, real_m400=real_m400)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt}, f, ensure_ascii=False, indent=2)

        # Simdi vocaltractlab-cython kaynak kodunu cek ve yamala
        src_dir = os.path.join(args.work_dir, "vtl_cython_src")
        if os.path.exists(src_dir):
            shutil.rmtree(src_dir)
        run_cmd(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src_dir}")
        patch_vtl_cpp(os.path.join(src_dir, "VocalTractLabBackend-dev"))
        print("[DERLEME] Seslab-VTL v0.1 C++ + Cython derleniyor...", flush=True)
        run_cmd("pip uninstall -y vocaltractlab-cython || true")
        run_cmd(f"pip install --no-build-isolation --no-deps {src_dir}")
        print("=== ASAMA 1 TAMAMLANDI (SESLAB-VTL v0.1 KURULDU) ===", flush=True)
        return

    # mode == "render_new" (taze Python surecinde yeni derlenen .so yuklenir!)
    print("=== ASAMA 2: SESLAB-VTL v0.1 (B1 & B2) SENTEZ + A/B OLCUM ===", flush=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = np.load(state_p)
    real_wav = st["real_wav"]
    b0_wav = st["b0_wav"]
    real_m400 = st["real_m400"]
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cid, ref_txt = meta["cid"], meta["ref_txt"]

    # B1: Yeni Seslab-VTL v0.1 + Orijinal speaker
    b1_wav = align_rms(synth_vtl_400hz(real_m400, args.speaker, args.work_dir, "v01_b1_cpp"), 0.085)

    # B2: Yeni Seslab-VTL v0.1 + Kadin Piriform kalibrasyonlu speaker
    pf_spk = os.path.join(args.work_dir, "noriko_pf_tuned.speaker")
    make_piriform_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75)
    b2_wav = align_rms(synth_vtl_400hz(real_m400, pf_spk, args.work_dir, "v01_b2_pf"), 0.085)

    stages = [
        ("A_real_noriko", "v01_A_real_noriko.wav", "A: Gercek Noriko", real_wav),
        ("B0_stock_vtl", "v01_B0_stock_vtl.wav", "B0: Eski Ham VTL", b0_wav),
        ("B1_seslab_v01", "v01_B1_seslab_v01_cpp.wav", "B1: Seslab-VTL v0.1 (C++)", b1_wav),
        ("B2_seslab_v01_pf", "v01_B2_seslab_v01_pf.wav", "B2: Seslab-VTL v0.1 + Piriform", b2_wav),
    ]
    for _, fn, _, w in stages:
        write_wav_24k(os.path.join(args.out_dir, fn), w)

    _, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)

    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    results = {}
    ltas_curves = {}
    ref_bands = None
    for key, fn, label, w in stages:
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        out = asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"})
        hyp = (out.get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        freqs, psd_db, band_db = compute_ltas(w, sr=SR)
        ltas_curves[key] = (freqs, psd_db, label)
        if ref_bands is None:
            ref_bands = band_db
        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = 0.0 if key == "A_real_noriko" else compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)
        results[key] = {
            "wav": fn,
            "label": label,
            "buzz93_db": buzz,
            "cer_pct": cer,
            "mel_l1_vs_real": mel_l1,
            "band_db": band_db,
            "delta_band_db_vs_real": delta_bands,
            "hyp": hyp,
        }

    # 2x2 A/B Grafik
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    colors = {
        "A_real_noriko": "#111827",
        "B0_stock_vtl": "#dc2626",
        "B1_seslab_v01": "#2563eb",
        "B2_seslab_v01_pf": "#16a34a",
    }
    for k, _, _, _ in stages:
        fr, pdb, lbl = ltas_curves[k]
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        axes[0, 0].plot(fr / 1000.0, pdb_s, label=lbl, color=colors[k], lw=2.0 if k == "A_real_noriko" else 1.7)
    axes[0, 0].set_title("LTAS (0-12 kHz): Eski VTL vs Seslab-VTL v0.1")
    axes[0, 0].set_xlabel("Frekans (kHz)")
    axes[0, 0].set_ylabel("Guc Yogunlugu (dB/Hz)")
    axes[0, 0].set_xlim(0, 12)
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)

    # Panel 2: 3-10 kHz yakin cekim (6 kHz cukuru + sibilans bandi)
    for k, _, _, _ in stages:
        fr, pdb, lbl = ltas_curves[k]
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        axes[0, 1].plot(fr / 1000.0, pdb_s, label=lbl, color=colors[k], lw=2.0 if k == "A_real_noriko" else 1.7)
    axes[0, 1].set_title("Yakin Cekim (3-10 kHz): 6 kHz Cukuru ve Sibilans")
    axes[0, 1].set_xlabel("Frekans (kHz)")
    axes[0, 1].set_ylabel("dB/Hz")
    axes[0, 1].set_xlim(3, 10)
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Bant Enerji Farklari (Delta dB vs Real)
    bnames = [b[0] for b in BANDS]
    x = np.arange(len(bnames))
    w_bar = 0.25
    axes[1, 0].bar(x - w_bar, [results["B0_stock_vtl"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="B0: Eski VTL", color="#dc2626")
    axes[1, 0].bar(x, [results["B1_seslab_v01"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="B1: v0.1 C++", color="#2563eb")
    axes[1, 0].bar(x + w_bar, [results["B2_seslab_v01_pf"]["delta_band_db_vs_real"][b] for b in bnames], w_bar, label="B2: v0.1+Piriform", color="#16a34a")
    axes[1, 0].axhline(0.0, color="#111827", lw=1.0)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(bnames)
    axes[1, 0].set_title("Gercek Noriko'ya Gore Bant Enerji Farki (Delta dB)")
    axes[1, 0].set_ylabel("Delta dB")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Mel L1 & Buzz93
    lbls = ["B0: Eski", "B1: v0.1 C++", "B2: v0.1+PF"]
    ks = ["B0_stock_vtl", "B1_seslab_v01", "B2_seslab_v01_pf"]
    x4 = np.arange(len(lbls))
    ax4 = axes[1, 1]
    ax4.bar(x4 - 0.18, [results[k]["mel_l1_vs_real"] for k in ks], 0.35, label="Mel L1 (dusuk=iyi)", color="#2563eb")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(lbls)
    ax4.set_ylabel("Mel L1 vs Gercek Noriko", color="#2563eb")
    ax4_r = ax4.twinx()
    ax4_r.plot(x4 + 0.18, [results[k]["buzz93_db"] for k in ks], "o-", color="#7c3aed", lw=2.0, label="Buzz93 (dB)")
    ax4_r.set_ylabel("Buzz93 (dB, dusuk=temiz)", color="#7c3aed")
    ax4.set_title("Ham VTL Kalite Kiyasi (Mel L1 & Buzz93)")
    ax4.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "seslab_vtl_v01_ab_grafik.png")
    plt.savefig(fig_path, dpi=140)
    plt.close(fig)

    summary = {"cid": cid, "ref_txt": ref_txt, "elapsed_s": round(time.time() - t0, 1), "stages": results}
    with open(os.path.join(args.out_dir, "seslab_vtl_v01_ab_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v01_ab_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in [s[1] for s in stages] + ["seslab_vtl_v01_ab_grafik.png", "seslab_vtl_v01_ab_summary.json"]:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v01_ab_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v01_ab_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.1 A/B TESTI TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
