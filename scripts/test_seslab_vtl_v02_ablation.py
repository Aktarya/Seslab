#!/usr/bin/env python3
"""
Seslab-VTL v0.2 — Sistematik Fizik Modulu Ac/Kapa Taramasi (6 Konfigurasyon)
Tek C++ derlemesiyle ortam degiskenleri uzerinden 6 varyanti hizlica kiyaslar:
  S0_stock      : Eski stok VTL (eps=0, theta=0.505, inner=0, transvelar=0, fric=5k, orijinal speaker)
  S1_base_pf    : eps=0.0025, theta=0.505, inner=0, transvelar=0, fric=9k, piriform=1.45/0.75
  S2_theta502   : S1 + THETA=0.502 (5 kHz ustu sayisal sonumu gevsetme)
  S3_inner      : S2 + innerLengthCorrections=1 (3D eklem enduktansi acik)
  S4_transvelar : S2 + transvelarCoupling=1 (transvelar burun kuplaji acik)
  S5_all_on     : S2 + innerLengthCorrections=1 + transvelarCoupling=1 (hepsi acik)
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
from train_flow_bigvgan import SR, load_bigvgan_v2, write_wav_24k
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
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

CONFIGS = [
    (
        "S0_stock", "v02_S0_stock.wav", "S0: Eski Stok VTL", False,
        {"SESLAB_MUCOSAL_EPS": "0.0", "SESLAB_THETA": "0.505", "SESLAB_NOISE_CUTOFF": "500.0",
         "SESLAB_INNER_LEN": "0", "SESLAB_TRANSVELAR": "0", "SESLAB_FRIC_CUTOFF": "5000.0", "SESLAB_FRIC_GAIN": "1.0e-6"},
    ),
    (
        "S1_base_pf", "v02_S1_base_pf.wav", "S1: eps=0.0025 + PF + 9k", True,
        {"SESLAB_MUCOSAL_EPS": "0.0025", "SESLAB_THETA": "0.505", "SESLAB_NOISE_CUTOFF": "1200.0",
         "SESLAB_INNER_LEN": "0", "SESLAB_TRANSVELAR": "0", "SESLAB_FRIC_CUTOFF": "9000.0", "SESLAB_FRIC_GAIN": "1.45e-6"},
    ),
    (
        "S2_theta502", "v02_S2_theta502.wav", "S2: S1 + THETA=0.502", True,
        {"SESLAB_MUCOSAL_EPS": "0.0025", "SESLAB_THETA": "0.502", "SESLAB_NOISE_CUTOFF": "1200.0",
         "SESLAB_INNER_LEN": "0", "SESLAB_TRANSVELAR": "0", "SESLAB_FRIC_CUTOFF": "9000.0", "SESLAB_FRIC_GAIN": "1.45e-6"},
    ),
    (
        "S3_inner", "v02_S3_inner.wav", "S3: S2 + innerLen=1", True,
        {"SESLAB_MUCOSAL_EPS": "0.0025", "SESLAB_THETA": "0.502", "SESLAB_NOISE_CUTOFF": "1200.0",
         "SESLAB_INNER_LEN": "1", "SESLAB_TRANSVELAR": "0", "SESLAB_FRIC_CUTOFF": "9000.0", "SESLAB_FRIC_GAIN": "1.45e-6"},
    ),
    (
        "S4_transvelar", "v02_S4_transvelar.wav", "S4: S2 + transvelar=1", True,
        {"SESLAB_MUCOSAL_EPS": "0.0025", "SESLAB_THETA": "0.502", "SESLAB_NOISE_CUTOFF": "1200.0",
         "SESLAB_INNER_LEN": "0", "SESLAB_TRANSVELAR": "1", "SESLAB_FRIC_CUTOFF": "9000.0", "SESLAB_FRIC_GAIN": "1.45e-6"},
    ),
    (
        "S5_all_on", "v02_S5_all_on.wav", "S5: S2 + inner=1 + transvelar=1", True,
        {"SESLAB_MUCOSAL_EPS": "0.0025", "SESLAB_THETA": "0.502", "SESLAB_NOISE_CUTOFF": "1200.0",
         "SESLAB_INNER_LEN": "1", "SESLAB_TRANSVELAR": "1", "SESLAB_FRIC_CUTOFF": "9000.0", "SESLAB_FRIC_GAIN": "1.45e-6"},
    ),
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


def patch_vtl_runtime_configurable(backend_dir: str):
    """Tek derleme ile env degiskenleri uzerinden tum fizik bayraklarini acip kapatilabilir yapar."""
    # 1) TdsModel.h: THETA, THETA1, NOISE_CUTOFF_FREQ -> static double (non-const)
    tdsh_p = os.path.join(backend_dir, "include", "VocalTractLabBackend", "TdsModel.h")
    with open(tdsh_p, "r", encoding="utf-8") as f:
        tdsh = f.read()
    tdsh = tdsh.replace("static const double THETA;", "static double THETA;", 1)
    tdsh = tdsh.replace("static const double THETA1;", "static double THETA1;", 1)
    tdsh = tdsh.replace("static const double NOISE_CUTOFF_FREQ;", "static double NOISE_CUTOFF_FREQ;", 1)
    with open(tdsh_p, "w", encoding="utf-8") as f:
        f.write(tdsh)

    # 2) TdsModel.cpp: runtime env okuyucu + fricative cutoff/gain
    tdsc_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "TdsModel.cpp")
    with open(tdsc_p, "r", encoding="utf-8") as f:
        tdsc = f.read()
    tdsc = tdsc.replace("#include <random>", "#include <random>\n#include <cstdlib>", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA  = 0.505;", "double TdsModel::THETA  = 0.505;", 1)
    tdsc = tdsc.replace("const double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", "double TdsModel::THETA1 = 1.0 - TdsModel::THETA;", 1)
    tdsc = tdsc.replace("const double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", "double TdsModel::NOISE_CUTOFF_FREQ = 500.0;", 1)

    old_opts = (
        "  options.innerLengthCorrections = false;\n"
        "  options.transvelarCoupling = false;"
    )
    new_opts = (
        "  options.innerLengthCorrections = (std::getenv(\"SESLAB_INNER_LEN\") && std::atoi(std::getenv(\"SESLAB_INNER_LEN\")) != 0);\n"
        "  options.transvelarCoupling = (std::getenv(\"SESLAB_TRANSVELAR\") && std::atoi(std::getenv(\"SESLAB_TRANSVELAR\")) != 0);\n"
        "  if (const char* _th = std::getenv(\"SESLAB_THETA\")) { THETA = std::atof(_th); THETA1 = 1.0 - THETA; }\n"
        "  if (const char* _nc = std::getenv(\"SESLAB_NOISE_CUTOFF\")) { NOISE_CUTOFF_FREQ = std::atof(_nc); }"
    )
    assert old_opts in tdsc, "TdsModel.cpp options blogu bulunamadi!"
    tdsc = tdsc.replace(old_opts, new_opts, 1)

    old_fr = "        double gain_fricatives = 1.0e-6;\n        double cutoffFreq_fricatives = 5000.0;"
    new_fr = (
        "        static double _seslab_fg = std::getenv(\"SESLAB_FRIC_GAIN\") ? std::atof(std::getenv(\"SESLAB_FRIC_GAIN\")) : 1.0e-6;\n"
        "        static double _seslab_fc = std::getenv(\"SESLAB_FRIC_CUTOFF\") ? std::atof(std::getenv(\"SESLAB_FRIC_CUTOFF\")) : 5000.0;\n"
        "        double gain_fricatives = _seslab_fg;\n"
        "        double cutoffFreq_fricatives = _seslab_fc;"
    )
    assert old_fr in tdsc, "TdsModel.cpp fricative blogu bulunamadi!"
    tdsc = tdsc.replace(old_fr, new_fr, 1)
    with open(tdsc_p, "w", encoding="utf-8") as f:
        f.write(tdsc)

    # 3) GeometricGlottis.cpp: runtime SESLAB_MUCOSAL_EPS
    gg_p = os.path.join(backend_dir, "src", "VocalTractLabBackend", "GeometricGlottis.cpp")
    with open(gg_p, "r", encoding="utf-8") as f:
        gg = f.read()
    gg = "#include <cstdlib>\n" + gg
    old_gg = "      if (x < 0.0) { x = 0.0; }"
    new_gg = (
        "      static double _seslab_eps = std::getenv(\"SESLAB_MUCOSAL_EPS\") ? std::atof(std::getenv(\"SESLAB_MUCOSAL_EPS\")) : 0.0;\n"
        "      if (_seslab_eps > 0.0) {\n"
        "        x = 0.5 * (x + sqrt(x * x + _seslab_eps * _seslab_eps)) - 0.5 * _seslab_eps;\n"
        "      }\n"
        "      if (x < 0.0) { x = 0.0; }"
    )
    assert old_gg in gg, "GeometricGlottis.cpp x<0 bulunamadi!"
    gg = gg.replace(old_gg, new_gg, 1)
    with open(gg_p, "w", encoding="utf-8") as f:
        f.write(gg)
    print("[YAMA OK] Seslab-VTL v0.2 runtime-ayarlanabilir C++ yamasi uygulandi.", flush=True)


def make_piriform_tuned_speaker(orig_spk: str, out_spk: str, pf_len: float = 1.45, pf_vol: float = 0.75):
    with open(orig_spk, "r", encoding="utf-8") as f:
        xml = f.read()
    xml_new, n = re.subn(
        r'<piriform_fossa\s+length="[^"]+"\s+volume="[^"]+"\s*/>',
        f'<piriform_fossa length="{pf_len:.4f}" volume="{pf_vol:.4f}" />',
        xml, count=1,
    )
    assert n == 1, "<piriform_fossa> bulunamadi!"
    with open(out_spk, "w", encoding="utf-8") as f:
        f.write(xml_new)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/vtl_v02")
    parser.add_argument("--out-dir", default="/content/vtl_v02_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-ja", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--mode", choices=["build", "render_one", "eval_all"], required=True)
    parser.add_argument("--cfg-key", default="")
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    state_p = os.path.join(args.work_dir, "v02_clip_state.npz")
    meta_p = os.path.join(args.work_dir, "v02_clip_meta.json")
    pf_spk = os.path.join(args.work_dir, "noriko_pf_tuned.speaker")

    if args.mode == "build":
        print("=== ASAMA 1: VERI INDIR + SESLAB-VTL v0.2 DERLE ===", flush=True)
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
                if 6.0 <= (mp.shape[0] / SR_VTL_DEFAULT) <= 15.0:
                    picked = (cid, rec.get("ja_text", "") or rec.get("text", ""), wav24, mp)
                    break
        assert picked is not None
        cid, ref_txt, real_wav, real_m400 = picked
        real_wav = align_rms(real_wav, 0.085)
        np.savez(state_p, real_wav=real_wav, real_m400=real_m400)
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump({"cid": cid, "ref_txt": ref_txt}, f, ensure_ascii=False, indent=2)
        write_wav_24k(os.path.join(args.out_dir, "v02_A_real_noriko.wav"), real_wav)
        make_piriform_tuned_speaker(args.speaker, pf_spk, pf_len=1.45, pf_vol=0.75)

        src_dir = os.path.join(args.work_dir, "vtl_cython_src")
        if os.path.exists(src_dir):
            shutil.rmtree(src_dir)
        subprocess.check_call(f"git clone --depth 1 --recursive https://github.com/paul-krug/vocaltractlab-cython.git {src_dir}", shell=True)
        patch_vtl_runtime_configurable(os.path.join(src_dir, "VocalTractLabBackend-dev"))
        subprocess.check_call("pip uninstall -y vocaltractlab-cython || true", shell=True)
        subprocess.check_call(f"pip install --no-build-isolation --no-deps {src_dir}", shell=True)
        print("=== DERLEME TAMAMLANDI ===", flush=True)
        return

    if args.mode == "render_one":
        cfg = next(c for c in CONFIGS if c[0] == args.cfg_key)
        key, fn, label, use_pf, _ = cfg
        st = np.load(state_p)
        m400 = st["real_m400"]
        spk_p = pf_spk if use_pf else args.speaker
        w = synth_vtl_400hz(m400, spk_p, args.work_dir, f"v02_{key}")
        nan_ok = bool(np.all(np.isfinite(w)))
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = align_rms(w, 0.085)
        np.save(os.path.join(args.work_dir, f"{key}.npy"), w.astype(np.float32))
        write_wav_24k(os.path.join(args.out_dir, fn), w)
        print(f"[RENDER OK] {key} | finite={nan_ok} | peak={np.max(np.abs(w)):.3f}", flush=True)
        return

    # mode == "eval_all"
    print("=== ASAMA 2: 6 KONFIGURASYON SENTEZ + OLCUM ===", flush=True)
    t0 = time.time()
    for key, fn, label, use_pf, env_ov in CONFIGS:
        env = os.environ.copy()
        env.update(env_ov)
        cmd = [
            sys.executable, "-u", __file__,
            "--mode", "render_one", "--cfg-key", key,
            "--work-dir", args.work_dir, "--out-dir", args.out_dir,
            "--speaker", args.speaker,
        ]
        subprocess.check_call(cmd, env=env)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = np.load(state_p)
    real_wav = st["real_wav"]
    with open(meta_p, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cid, ref_txt = meta["cid"], meta["ref_txt"]

    _, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-medium",
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    all_items = [("A_real_noriko", "v02_A_real_noriko.wav", "A: Gercek Noriko", real_wav)]
    for key, fn, label, _, _ in CONFIGS:
        w = np.load(os.path.join(args.work_dir, f"{key}.npy"))
        all_items.append((key, fn, label, w))

    results = {}
    ltas_curves = {}
    ref_bands = None
    for key, fn, label, w in all_items:
        w16 = resample_poly(w.astype(np.float32), 2, 3)
        hyp = (asr(w16, generate_kwargs={"language": "japanese", "task": "transcribe"}).get("text") or "").strip()
        cer = round(char_error_rate(ref_txt, hyp) * 100.0, 2)
        buzz = round(float(compute_buzz93_db(w, sr=SR)), 2)
        freqs, psd_db, band_db = compute_ltas(w, sr=SR)
        ltas_curves[key] = (freqs, psd_db, label)
        if ref_bands is None:
            ref_bands = band_db
        delta_bands = {b: round(band_db[b] - ref_bands[b], 2) for b in band_db}
        mel_l1 = 0.0 if key == "A_real_noriko" else compute_aligned_mel_l1(real_wav, w, get_mel_spec, h_bv, device)
        results[key] = {
            "wav": fn, "label": label, "buzz93_db": buzz, "cer_pct": cer,
            "mel_l1_vs_real": mel_l1, "band_db": band_db, "delta_band_db_vs_real": delta_bands,
        }

    # 2x2 Ablation Grafik
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    palette = {
        "A_real_noriko": "#111827",
        "S0_stock": "#dc2626",
        "S1_base_pf": "#f59e0b",
        "S2_theta502": "#2563eb",
        "S3_inner": "#0891b2",
        "S4_transvelar": "#9333ea",
        "S5_all_on": "#16a34a",
    }
    for key, _, _, _ in all_items:
        fr, pdb, lbl = ltas_curves[key]
        pdb_s = np.convolve(pdb, np.ones(9) / 9.0, mode="same")
        lw = 2.2 if key in ("A_real_noriko", "S0_stock", "S5_all_on") else 1.4
        axes[0, 0].plot(fr / 1000.0, pdb_s, label=lbl, color=palette[key], lw=lw)
        axes[0, 1].plot(fr / 1000.0, pdb_s, label=lbl, color=palette[key], lw=lw)
    axes[0, 0].set_title("LTAS (0-12 kHz): 6-Yonlu Fizik Modulu Taramasi")
    axes[0, 0].set_xlim(0, 12); axes[0, 0].set_xlabel("Frekans (kHz)"); axes[0, 0].set_ylabel("dB/Hz")
    axes[0, 0].grid(alpha=0.25); axes[0, 0].legend(fontsize=7.5)

    axes[0, 1].set_title("Yakin Cekim (3-11 kHz): THETA + innerLen + transvelar")
    axes[0, 1].set_xlim(3, 11); axes[0, 1].set_xlabel("Frekans (kHz)"); axes[0, 1].set_ylabel("dB/Hz")
    axes[0, 1].grid(alpha=0.25); axes[0, 1].legend(fontsize=7.5)

    ks = [c[0] for c in CONFIGS]
    short_l = ["S0:Stok", "S1:PF+9k", "S2:TH.502", "S3:Inner", "S4:Transv", "S5:Hepsi"]
    x = np.arange(len(ks))
    axes[1, 0].bar(x - 0.25, [results[k]["delta_band_db_vs_real"]["1-4kHz"] for k in ks], 0.25, label="1-4 kHz", color="#f59e0b")
    axes[1, 0].bar(x, [results[k]["delta_band_db_vs_real"]["4-8kHz"] for k in ks], 0.25, label="4-8 kHz", color="#2563eb")
    axes[1, 0].bar(x + 0.25, [results[k]["delta_band_db_vs_real"]["8-12kHz"] for k in ks], 0.25, label="8-12 kHz", color="#16a34a")
    axes[1, 0].axhline(0.0, color="#111827", lw=1.0)
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(short_l, fontsize=8.5)
    axes[1, 0].set_title("Gercek Noriko'ya Gore Bant Farklari (Delta dB, 0=En Iyi)")
    axes[1, 0].set_ylabel("Delta dB"); axes[1, 0].grid(axis="y", alpha=0.25); axes[1, 0].legend(fontsize=8)

    ax4 = axes[1, 1]
    ax4.bar(x - 0.18, [results[k]["mel_l1_vs_real"] for k in ks], 0.35, label="Mel L1 (dusuk=iyi)", color="#2563eb")
    ax4.set_xticks(x); ax4.set_xticklabels(short_l, fontsize=8.5)
    ax4.set_ylabel("Mel L1 vs Gercek Noriko", color="#2563eb")
    ax4_r = ax4.twinx()
    ax4_r.plot(x + 0.18, [results[k]["buzz93_db"] for k in ks], "o-", color="#7c3aed", lw=2.0, label="Buzz93 (dB)")
    ax4_r.set_ylabel("Buzz93 (dB, dusuk=temiz)", color="#7c3aed")
    ax4.set_title("Mel L1 ve Buzz93 Kiyasi (S0..S5)")
    ax4.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_p = os.path.join(args.out_dir, "seslab_vtl_v02_ablation_grafik.png")
    plt.savefig(fig_p, dpi=140)
    plt.close(fig)

    summary = {"cid": cid, "ref_txt": ref_txt, "elapsed_s": round(time.time() - t0, 1), "stages": results}
    with open(os.path.join(args.out_dir, "seslab_vtl_v02_ablation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    tar_p = os.path.join(args.out_dir, "seslab_vtl_v02_ablation_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in ["v02_A_real_noriko.wav"] + [c[1] for c in CONFIGS] + ["seslab_vtl_v02_ablation_grafik.png", "seslab_vtl_v02_ablation_summary.json"]:
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd = GDriveClient()
    gd.upload_file(tar_p, args.drive_s3, "seslab_vtl_v02_ablation_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/seslab_vtl_v02_ablation_media.tar.gz", flush=True)
    print("=== SESLAB-VTL v0.2 ABLATION TAMAMLANDI ===", flush=True)


if __name__ == "__main__":
    main()
