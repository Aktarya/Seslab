#!/usr/bin/env python3
"""
Seslab Faz 3.4 — Adim 1:
Anilosan15/Turkish_TTS_Data ('sila' kadin konusmaci) veri setinden kati ses kalitesi
filtresiyle (SNR >= 44 dB, p10 <= -58 dB, %0 kirpilma, F0 160-290 Hz) en temiz ~5 saatlik
cekirdegi secer; kilitli Noriko W3 (400.909 Hz) uzerinden 30-Motor (100 Hz) hedeflerini,
3 akustik duragi (<sp>/<sil>/<breath>), 4 prosodi bayragini (word_end, is_long, accent, tone)
ve gercek konusma hizini (speaking_rate, fonem/sn) cikarip Google Drive'a onbellekler.
"""

import os
import sys
import io
import math
import time
import json
import argparse

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
)
SR_VTL_DEFAULT = 44100.0 / 110.0  # 400.90909090909093 Hz
from f34_prosody_g2p import (
    SR_AUDIO,
    SR_MOTOR_TTS,
    PAUSE_TOKENS,
    tr_text_to_f34_with_wb,
    inject_pauses_and_measure_rate_f34,
)


def estimate_f0_fast(y: np.ndarray, sr: int = SR_AUDIO, fmin: float = 80.0, fmax: float = 420.0):
    """Hizli otokorelasyon tabanli medyan F0 olcumu (Hz)."""
    frame_len = int(sr * 0.04)
    hop = int(sr * 0.02)
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    f0s = []
    nfft = 1 << (2 * frame_len - 1).bit_length()
    for start in range(0, len(y) - frame_len, hop):
        fr = y[start : start + frame_len]
        if float(np.mean(fr * fr)) < 2.25e-4:  # rms < 0.015
            continue
        fr = fr - float(np.mean(fr))
        spec = np.fft.rfft(fr, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        if ac[0] <= 1e-9:
            continue
        seg = ac[min_lag : max_lag + 1] / ac[0]
        if len(seg) == 0:
            continue
        idx = int(np.argmax(seg))
        if float(seg[idx]) > 0.45:
            f0s.append(sr / float(min_lag + idx))
    if len(f0s) < 5:
        return None
    return float(np.median(f0s))


def measure_audio_quality(wav24: np.ndarray, sr: int = SR_AUDIO):
    """Arka plan gurultusu (p10 dB), konusma seviyesi (p90 dB), SNR, kirpilma ve F0 olcer."""
    dur = len(wav24) / float(sr)
    win = int(sr * 0.02)
    hop = int(sr * 0.01)
    n_fr = max(1, (len(wav24) - win) // hop)
    rms_db = np.empty(n_fr, dtype=np.float32)
    for k in range(n_fr):
        s = k * hop
        seg = wav24[s : s + win]
        r = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        rms_db[k] = 20.0 * math.log10(r)
    p10 = float(np.percentile(rms_db, 10))
    p90 = float(np.percentile(rms_db, 90))
    snr = p90 - p10
    clip_pct = float(np.mean(np.abs(wav24) >= 0.995) * 100.0)
    f0_med = estimate_f0_fast(wav24, sr=sr)
    return {
        "dur": dur,
        "p10_db": p10,
        "p90_db": p90,
        "snr_db": snr,
        "clip_pct": clip_pct,
        "f0_med": f0_med,
    }


def resample_to_24k(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR_AUDIO:
        return y.astype(np.float32)
    if sr == 48000:
        return resample_poly(y, 1, 2).astype(np.float32)
    g = math.gcd(int(sr), SR_AUDIO)
    return resample_poly(y, SR_AUDIO // g, int(sr) // g).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/f34_sila_cache")
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-out", default="Projeler/Seslab/datasets/dataset-5h-tr-sila-noriko-motor100")
    parser.add_argument("--cache-name", default="tr_sila_5h_noriko_motor100_cache.pt")
    parser.add_argument("--report-name", default="tr_sila_5h_cache_report.json")
    parser.add_argument("--target-hours", type=float, default=5.0)
    parser.add_argument("--min-snr", type=float, default=44.0)
    parser.add_argument("--max-p10-db", type=float, default=-58.0)
    parser.add_argument("--min-f0", type=float, default=160.0)
    parser.add_argument("--max-f0", type=float, default=290.0)
    parser.add_argument("--max-scan-rows", type=int, default=16000)
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== FAZ 3.4 ADIM 1: SILA 5H TEMIZ TURKCE ONBELLEK CIKARIMI | GPU: {gpu_name} ===", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) Kilitli Noriko W3 (400.909 Hz) indir ve yukle
    w3_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    if not os.path.isfile(w3_p):
        gd.download_file(args.drive_w3, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    ck_w3 = torch.load(w3_p, map_location=device, weights_only=False)
    w3_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device).eval()
    w3_net.load_state_dict(ck_w3["state_dict"])
    w3_mean = np.asarray(ck_w3["m_mean"], dtype=np.float32)
    w3_std = np.asarray(ck_w3["m_std"], dtype=np.float32)
    w3_lo = np.asarray(ck_w3["lo_30"], dtype=np.float32)
    w3_hi = np.asarray(ck_w3["hi_30"], dtype=np.float32)
    sr_vtl_w3 = float(ck_w3.get("sr_vtl", SR_VTL_DEFAULT))
    del ck_w3
    print(f"[W3 OK] Noriko W3 yuklendi (sr_vtl={sr_vtl_w3:.3f} Hz, {time.time()-t0:.1f} sn)", flush=True)

    # 2) HuggingFace streaming ile 'Anilosan15/Turkish_TTS_Data' oku (Audio decode=False -> soundfile)
    from datasets import load_dataset, Audio
    ds = load_dataset("Anilosan15/Turkish_TTS_Data", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    records = []
    total_sec = 0.0
    target_sec = args.target_hours * 3600.0
    scanned = 0
    sila_seen = 0
    reject_reasons = {
        "speaker": 0, "decode": 0, "dur": 0, "clip": 0,
        "noise_snr": 0, "f0": 0, "text_g2p": 0, "rate": 0,
    }

    snr_list, p10_list, f0_list, rate_list, dur_list = [], [], [], [], []
    breath_clips = 0
    phoneme_counts = {}

    with torch.inference_mode():
        for idx, row in enumerate(ds):
            if scanned >= args.max_scan_rows or total_sec >= target_sec:
                break
            scanned += 1

            spk = str(row.get("speaker", "")).strip().lower()
            if spk not in ("sıla", "sila"):
                reject_reasons["speaker"] += 1
                continue
            sila_seen += 1

            txt = str(row.get("text", "")).strip()
            if len(txt) < 12:
                reject_reasons["text_g2p"] += 1
                continue

            # Sesi bellekten coz (torchcodec gerektirmez)
            try:
                au = row["audio"]
                raw_bytes = au.get("bytes")
                if raw_bytes is not None:
                    y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                else:
                    y, sr = sf.read(au["path"], dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
            except Exception:
                reject_reasons["decode"] += 1
                continue

            dur_s = len(y) / float(sr)
            if dur_s < 2.0 or dur_s > 12.0:
                reject_reasons["dur"] += 1
                continue

            wav24 = resample_to_24k(y, sr)
            q = measure_audio_quality(wav24, sr=SR_AUDIO)

            if q["clip_pct"] > 0.001:
                reject_reasons["clip"] += 1
                continue
            if q["snr_db"] < args.min_snr or q["p10_db"] > args.max_p10_db:
                reject_reasons["noise_snr"] += 1
                continue
            if q["f0_med"] is None or q["f0_med"] < args.min_f0 or q["f0_med"] > args.max_f0:
                reject_reasons["f0"] += 1
                continue

            # Turkce G2P + 4 bayrak
            items_wb = tr_text_to_f34_with_wb(txt)
            n_core = sum(1 for it in items_wb if it[0] not in PAUSE_TOKENS and it[0] != "<wb>")
            if n_core < 8:
                reject_reasons["text_g2p"] += 1
                continue

            # Noriko W3 (400.909 Hz -> 100 Hz motor30)
            n_vtl = max(10, int(round(len(wav24) * (sr_vtl_w3 / float(SR_AUDIO)))))
            mel4, rms4 = compute_400hz_audio_feats(wav24, n_vtl, sr_vtl_w3)
            lr4 = ((np.log(rms4.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
            f81 = np.concatenate([mel4.astype(np.float32), lr4], axis=0)  # [81, T_400]
            x = torch.from_numpy(f81).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_n = w3_net(x).squeeze(0).float().cpu().numpy()  # [30, T_400]
            mp400 = np.clip(
                pred_n * w3_std[:, None] + w3_mean[:, None],
                w3_lo[:, None],
                w3_hi[:, None],
            ).T.astype(np.float32)
            t100 = max(12, int(round(mp400.shape[0] * (SR_MOTOR_TTS / sr_vtl_w3))))
            m100 = F.interpolate(
                torch.from_numpy(mp400.T).unsqueeze(0), size=t100, mode="linear", align_corners=False
            ).squeeze(0).numpy().astype(np.float16)  # [30, T_100]

            # Akustik duraklar (<sp>/<sil>/<breath>) + gercek speaking_rate + F0 egimi
            ipa_list, we_arr, long_arr, acc_arr, tone_arr, s_rate, st = inject_pauses_and_measure_rate_f34(
                wav24, items_wb, motor100=m100, sr=SR_AUDIO
            )

            if s_rate < 6.0 or s_rate > 22.0 or len(ipa_list) >= t100 - 2:
                reject_reasons["rate"] += 1
                continue

            records.append({
                "cid": f"sila_{idx:06d}",
                "text": txt,
                "ipa": ipa_list,
                "word_end": we_arr,
                "is_long": long_arr,
                "accent": acc_arr,
                "tone": tone_arr,
                "speaking_rate": round(float(s_rate), 3),
                "dur_s": round(float(dur_s), 3),
                "snr_db": round(float(q["snr_db"]), 2),
                "p10_db": round(float(q["p10_db"]), 2),
                "f0_med": round(float(q["f0_med"]), 1),
                "f0_end_slope_hz": st.get("f0_end_slope_hz", 0.0),
                "motor100_fp16": m100,
            })

            total_sec += dur_s
            snr_list.append(q["snr_db"])
            p10_list.append(q["p10_db"])
            f0_list.append(q["f0_med"])
            rate_list.append(s_rate)
            dur_list.append(dur_s)
            if st.get("n_breath", 0) > 0:
                breath_clips += 1
            for ph in ipa_list:
                phoneme_counts[ph] = phoneme_counts.get(ph, 0) + 1

            if len(records) % 250 == 0:
                print(
                    f"  [ILERLEME] {len(records)} klip | {total_sec/3600.0:.2f}/{args.target_hours:.2f} saat "
                    f"| tarandi={scanned} | medSNR={np.median(snr_list):.1f} dB "
                    f"| medF0={np.median(f0_list):.1f} Hz | medRate={np.median(rate_list):.1f} ph/s "
                    f"| sure={time.time()-t0:.0f} sn",
                    flush=True,
                )

    del w3_net
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if len(records) < 100:
        raise RuntimeError(f"Yetersiz klip toplandi ({len(records)})! Red nedenleri: {reject_reasons}")

    local_cache = os.path.join(args.work_dir, args.cache_name)
    torch.save(records, local_cache)
    cache_mb = os.path.getsize(local_cache) / (1024.0 * 1024.0)

    report = {
        "dataset": "Anilosan15/Turkish_TTS_Data",
        "speaker": "sıla",
        "n_clips": len(records),
        "total_hours": round(total_sec / 3600.0, 3),
        "mean_dur_s": round(float(np.mean(dur_list)), 2),
        "scanned_rows": scanned,
        "sila_rows_seen": sila_seen,
        "reject_reasons": reject_reasons,
        "snr_db_med": round(float(np.median(snr_list)), 2),
        "snr_db_p10": round(float(np.percentile(snr_list, 10)), 2),
        "p10_db_med": round(float(np.median(p10_list)), 2),
        "f0_hz_med": round(float(np.median(f0_list)), 1),
        "f0_hz_p10_p90": [round(float(np.percentile(f0_list, 10)), 1), round(float(np.percentile(f0_list, 90)), 1)],
        "speaking_rate_med": round(float(np.median(rate_list)), 2),
        "speaking_rate_p10_p90": [round(float(np.percentile(rate_list, 10)), 2), round(float(np.percentile(rate_list, 90)), 2)],
        "breath_clips": breath_clips,
        "unique_phonemes": len(phoneme_counts),
        "top_phonemes": sorted(phoneme_counts.items(), key=lambda x: -x[1])[:35],
        "cache_size_mb": round(cache_mb, 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "sample_records": [
            {
                "cid": r["cid"], "text": r["text"],
                "ipa_head": " ".join(r["ipa"][:24]),
                "speaking_rate": r["speaking_rate"],
                "snr_db": r["snr_db"], "f0_med": r["f0_med"],
            }
            for r in records[:3]
        ],
    }

    local_report = os.path.join(args.work_dir, args.report_name)
    with open(local_report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== SILA 5H ONBELLEK OZET RAPORU ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    # Google Drive'a yukle
    gd.upload_file(local_cache, args.drive_out, args.cache_name)
    gd.upload_file(local_report, args.drive_out, args.report_name)
    print(f"[DRIVE OK] {args.drive_out}/{args.cache_name} ({cache_mb:.2f} MB) + {args.report_name} yuklendi!", flush=True)


if __name__ == "__main__":
    main()
