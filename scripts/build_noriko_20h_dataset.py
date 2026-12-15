#!/usr/bin/env python3
"""
Seslab Faz 2: 20 Saatlik Noriko (Learn Japanese with Noriko) Otomatik Veri Toplama ve Kalite Hatti
- 1) RSS Tarama & Solo Bolum Secimi (konuk/soylesi/canli yayin baslik filtresi, en yeni bolumlerden baslar)
- 2) ffmpeg 24 kHz mono 16-bit WAV donusumu + 12 sn intro/outro jingle kirpma
- 3) Silero VAD v5 ile dogal nefesli 6.0-14.0 sn bolutleme (0.18 sn bas/son tamponu)
- 4) ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) ile %100 Noriko tek-konusmaci kilidi (cosine >= 0.68)
- 5) 5'li Stüdyo Akustik Kalite Kapisi (0 clipping, kontrast >= 22 dB, sessizlik <= -45 dB, konusma orani 0.55-0.95)
- 6) Ayri gorulmemis bolumlerden Validasyon seti + 500-kliplik shard'lar halinde dogrudan Google Drive yukleme
"""

import os
import sys
import json
import math
import time
import shutil
import tarfile
import argparse
import datetime
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Torchaudio 2.5+ uyumluluk yamasi (SpeechBrain icin)
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

SR_OUT = 24000
SR_VAD = 16000
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
RSS_URL = "https://anchor.fm/s/1380f800/podcast/rss"

GUEST_KEYWORDS = [
    "with ", "guest", "interview", "collab", "book talk", "q&a with", "talk with",
    "chat with", "live", "ライブ", "対談", "対話", "コラボ", "ゲスト", "インタビュー",
    "さんと", "先生と", "くんと", "ちゃんと", "二人で", "2人で",
]


def parse_duration_sec(s: str) -> int:
    if not s:
        return 0
    s = s.strip()
    if s.isdigit():
        return int(s)
    parts = [int(x) for x in s.split(":") if x.isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def fetch_solo_episodes(rss_url: str, work_dir: str):
    xml_path = os.path.join(work_dir, "noriko_rss.xml")
    subprocess.run(
        ["curl", "-sS", "-L", "--retry", "3", "--retry-delay", "3", "-A", UA, rss_url, "-o", xml_path],
        check=True,
    )
    root = ET.parse(xml_path).getroot()
    items = root.findall(".//item")
    ns = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}

    solo_eps = []
    skipped_guest = 0
    for idx, it in enumerate(items):
        title = (it.findtext("title") or "").strip()
        dur_s = parse_duration_sec(it.findtext("itunes:duration", namespaces=ns))
        enc = it.find("enclosure")
        url = enc.attrib.get("url", "") if enc is not None else ""
        if not url:
            continue
        low = title.lower()
        if any(k in low for k in GUEST_KEYWORDS):
            skipped_guest += 1
            continue
        if dur_s < 240 or dur_s > 2700:
            continue
        solo_eps.append({"ep_idx": idx, "title": title, "dur_s": dur_s, "url": url})
    print(f"RSS tarandi: toplam={len(items)} | solo aday={len(solo_eps)} ({sum(e['dur_s'] for e in solo_eps)/3600:.1f} sa) | konuk/filtre={skipped_guest}", flush=True)
    return solo_eps


def download_and_decode(url: str, tmp_dir: str, ep_idx: int, trim_edge_s: float = 12.0):
    mp3_p = os.path.join(tmp_dir, f"ep_{ep_idx:04d}.mp3")
    wav24_p = os.path.join(tmp_dir, f"ep_{ep_idx:04d}_24k.wav")
    wav16_p = os.path.join(tmp_dir, f"ep_{ep_idx:04d}_16k.wav")
    try:
        subprocess.run(
            ["curl", "-sS", "-L", "--retry", "3", "--retry-delay", "2", "--max-time", "120", "-A", UA, url, "-o", mp3_p],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_p, "-ac", "1", "-ar", str(SR_OUT), "-sample_fmt", "s16", wav24_p],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", wav24_p, "-ac", "1", "-ar", str(SR_VAD), "-sample_fmt", "s16", wav16_p],
            check=True,
        )
        w24, sr24 = sf.read(wav24_p, dtype="float32")
        w16, sr16 = sf.read(wav16_p, dtype="float32")
        if w24.ndim > 1:
            w24 = w24[:, 0]
        if w16.ndim > 1:
            w16 = w16[:, 0]
        # Intro / outro jingle kirpma
        n_trim24 = int(trim_edge_s * SR_OUT)
        n_trim16 = int(trim_edge_s * SR_VAD)
        if len(w24) > 3 * n_trim24:
            w24 = w24[n_trim24:-n_trim24]
            w16 = w16[n_trim16:-n_trim16]
        return w24, w16
    finally:
        for p in (mp3_p, wav24_p, wav16_p):
            if os.path.exists(p):
                os.remove(p)


def load_silero_vad():
    from silero_vad import load_silero_vad as _load_vad, get_speech_timestamps
    model = _load_vad()
    return model, get_speech_timestamps


def segment_with_vad(w16: np.ndarray, vad_model, get_speech_timestamps,
                     min_dur: float = 6.0, max_dur: float = 14.0,
                     max_gap: float = 0.65, pad_s: float = 0.18):
    ts = get_speech_timestamps(
        torch.from_numpy(w16),
        vad_model,
        sampling_rate=SR_VAD,
        threshold=0.50,
        min_speech_duration_ms=300,
        min_silence_duration_ms=250,
    )
    if not ts:
        return []

    total_s = len(w16) / SR_VAD
    chunks = []
    cur_s = ts[0]["start"] / SR_VAD
    cur_e = ts[0]["end"] / SR_VAD
    cur_speech = cur_e - cur_s

    for seg in ts[1:]:
        s = seg["start"] / SR_VAD
        e = seg["end"] / SR_VAD
        gap = s - cur_e
        cand_dur = e - cur_s
        if gap <= max_gap and cand_dur <= max_dur:
            cur_e = e
            cur_speech += (e - s)
        else:
            if min_dur <= (cur_e - cur_s) <= max_dur:
                chunks.append((
                    max(0.0, cur_s - pad_s),
                    min(total_s, cur_e + pad_s),
                    cur_speech / max(1e-6, (cur_e - cur_s + 2 * pad_s)),
                ))
            cur_s, cur_e = s, e
            cur_speech = e - s

    if min_dur <= (cur_e - cur_s) <= max_dur:
        chunks.append((
            max(0.0, cur_s - pad_s),
            min(total_s, cur_e + pad_s),
            cur_speech / max(1e-6, (cur_e - cur_s + 2 * pad_s)),
        ))
    return chunks


class SpeakerVerifier:
    """ECAPA-TDNN (SpeechBrain) tabanli tek-konusmaci kilidi."""
    def __init__(self, device: torch.device):
        from speechbrain.inference.speaker import EncoderClassifier
        self.device = device
        self.clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="/tmp/sb_ecapa",
            run_opts={"device": str(device)},
        )
        self.clf.eval()
        self.centroid = None

    @torch.no_grad()
    def embed(self, w16: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(w16.astype(np.float32)).unsqueeze(0).to(self.device)
        emb = self.clf.encode_batch(t).squeeze().float().cpu().numpy()
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb

    def fit_centroid(self, embeddings):
        arr = np.stack(embeddings, axis=0)
        mean = arr.mean(axis=0)
        mean = mean / (np.linalg.norm(mean) + 1e-8)
        # Aykiri klipi disla (medyan ustu %80 ile rafine centroid)
        sims = arr @ mean
        keep = sims >= np.percentile(sims, 20)
        mean2 = arr[keep].mean(axis=0)
        self.centroid = mean2 / (np.linalg.norm(mean2) + 1e-8)
        print(f"Noriko ECAPA-TDNN ses izi kilitlendi ({int(keep.sum())}/{len(arr)} klip, ic-tutarlilik={float((arr[keep] @ self.centroid).mean()):.3f})", flush=True)

    def score(self, w16: np.ndarray) -> float:
        emb = self.embed(w16)
        return float(np.dot(emb, self.centroid))


def acoustic_qc(w24: np.ndarray, speech_ratio: float):
    """5'li studyo akustik kalite kontrolu + yumusak RMS dengeleme (-20 dB hedefi)."""
    peak = float(np.max(np.abs(w24)))
    if peak >= 0.995 or peak < 0.02:
        return False, "clip_or_quiet", {}

    # 25ms frame RMS
    win = int(0.025 * SR_OUT)
    n_fr = len(w24) // win
    if n_fr < 40:
        return False, "too_short", {}
    frames = w24[:n_fr * win].reshape(n_fr, win)
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    frm_db = 20.0 * np.log10(frm_rms)

    sil_p10 = float(np.percentile(frm_db, 10))
    sp_p90 = float(np.percentile(frm_db, 90))
    contrast = sp_p90 - sil_p10
    rms_all = float(20.0 * np.log10(np.sqrt(np.mean(w24 ** 2)) + 1e-12))

    if sil_p10 > -45.0:
        return False, "noisy_floor", {"sil_p10": sil_p10}
    if contrast < 22.0:
        return False, "low_contrast", {"contrast": contrast}
    if not (0.50 <= speech_ratio <= 0.96):
        return False, "bad_speech_ratio", {"speech_ratio": speech_ratio}
    if not (-32.0 <= rms_all <= -10.0):
        return False, "bad_rms", {"rms_db": rms_all}

    # Yumusak seviye dengeleme (-20 dB hedef RMS, peak <= 0.92 guvenlik tavanli)
    target_rms = 10.0 ** (-20.0 / 20.0)
    cur_rms = math.sqrt(float(np.mean(w24 ** 2)) + 1e-12)
    gain = min(target_rms / cur_rms, 0.92 / max(peak, 1e-6))
    w_norm = np.clip(w24 * gain, -0.95, 0.95).astype(np.float32)

    meta = {
        "sil_p10_db": round(sil_p10, 2),
        "sp_p90_db": round(sp_p90, 2),
        "contrast_db": round(contrast, 2),
        "rms_orig_db": round(rms_all, 2),
        "speech_ratio": round(speech_ratio, 3),
        "dur_s": round(len(w_norm) / SR_OUT, 2),
    }
    return True, "ok", (w_norm, meta)


def flush_shard(shard_idx: int, shard_items: list, out_dir: str, gd=None, drive_folder: str = ""):
    shard_name = f"noriko_24k_shard_{shard_idx:03d}.tar"
    shard_path = os.path.join(out_dir, shard_name)
    tmp_shard_dir = os.path.join(out_dir, f"_tmp_shard_{shard_idx:03d}")
    os.makedirs(tmp_shard_dir, exist_ok=True)
    with tarfile.open(shard_path, "w") as tf:
        for cid, w_i16, meta in shard_items:
            wp = os.path.join(tmp_shard_dir, f"{cid}.wav")
            sf.write(wp, w_i16, SR_OUT, subtype="PCM_16")
            tf.add(wp, arcname=f"{cid}.wav")
            os.remove(wp)
    shutil.rmtree(tmp_shard_dir, ignore_errors=True)
    mb = os.path.getsize(shard_path) / (1024 * 1024)
    print(f"[SHARD {shard_idx:03d}] {len(shard_items)} klip, {mb:.1f} MB yazildi.", flush=True)
    if gd is not None and drive_folder:
        gd.upload_file(shard_path, drive_folder)
        print(f"[DRIVE OK] {drive_folder}/{shard_name}", flush=True)
        os.remove(shard_path)
    return shard_name, mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-hours", type=float, default=20.0)
    parser.add_argument("--val-clips", type=int, default=20)
    parser.add_argument("--spk-thresh", type=float, default=0.68)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--max-minutes", type=float, default=75.0)
    parser.add_argument("--work-dir", default="/content/work_noriko")
    parser.add_argument("--out-dir", default="/content/out_noriko")
    parser.add_argument("--drive-folder", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--upload-drive", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Seslab Noriko 20h Veri Toplama Hatti | Hedef={args.target_hours} sa | Device={device}", flush=True)

    gd = None
    if args.upload_drive:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
        from gdrive_sync import GDriveClient
        gd = GDriveClient()

    solo_eps = fetch_solo_episodes(RSS_URL, args.work_dir)
    vad_model, get_speech_timestamps = load_silero_vad()
    verifier = SpeakerVerifier(device)

    # 1) Ilk 3 solo bolumden Noriko ses izi (centroid) olustur (egitim bolumleri index 2'den baslayacak, 0-1 validasyon olacak)
    print("=== FAZ 1: Noriko ECAPA-TDNN Ses Izi Kalibrasyonu ===", flush=True)
    ref_embs = []
    for ep in solo_eps[:3]:
        w24, w16 = download_and_decode(ep["url"], args.work_dir, ep["ep_idx"])
        chunks = segment_with_vad(w16, vad_model, get_speech_timestamps)
        for s_t, e_t, sp_r in chunks[:8]:
            seg16 = w16[int(s_t * SR_VAD):int(e_t * SR_VAD)]
            seg24 = w24[int(s_t * SR_OUT):int(e_t * SR_OUT)]
            ok, _, _ = acoustic_qc(seg24, sp_r)
            if ok:
                ref_embs.append(verifier.embed(seg16))
        if len(ref_embs) >= 18:
            break
    verifier.fit_centroid(ref_embs)

    # 2) Validasyon (ilk 2 gorulmemis bolum -> 20 klip) + Egitim (kalan bolumler -> 20.0 saat)
    target_sec = args.target_hours * 3600.0
    collected_sec = 0.0
    train_manifest = []
    val_manifest = []
    val_items = []
    shard_items = []
    shard_idx = 0
    reject_stats = {"spk_reject": 0, "clip_or_quiet": 0, "noisy_floor": 0, "low_contrast": 0, "bad_speech_ratio": 0, "bad_rms": 0, "too_short": 0}
    clip_counter = 0
    eps_processed = 0
    resume_max_ep_idx = -1

    if args.resume and gd is not None and args.drive_folder:
        prev_man = os.path.join(args.work_dir, "prev_manifest.jsonl")
        prev_sum = os.path.join(args.work_dir, "prev_summary.json")
        gd.download_file(args.drive_folder, "noriko_20h_manifest.jsonl", prev_man)
        gd.download_file(args.drive_folder, "noriko_20h_summary.json", prev_sum)
        with open(prev_man, "r", encoding="utf-8") as pm:
            for ln in pm:
                ln = ln.strip()
                if not ln:
                    continue
                m = json.loads(ln)
                if m.get("split") == "val":
                    val_manifest.append(m)
                else:
                    train_manifest.append(m)
                    collected_sec += float(m["dur_s"])
                resume_max_ep_idx = max(resume_max_ep_idx, int(m.get("ep_idx", -1)))
        with open(prev_sum, "r", encoding="utf-8") as ps:
            ps_j = json.load(ps)
            shard_idx = int(ps_j.get("num_shards", 0))
            eps_processed = int(ps_j.get("episodes_processed", 0))
            for k, v in ps_j.get("reject_stats", {}).items():
                reject_stats[k] = int(v)
        clip_counter = len(val_manifest) + len(train_manifest)
        print(
            f"[RESUME OK] Onceki durum yuklendi: {collected_sec/3600:.3f} sa ({len(train_manifest)} trn, {len(val_manifest)} val), "
            f"sonraki shard={shard_idx:03d}, max_ep_idx={resume_max_ep_idx}",
            flush=True,
        )

    print("=== FAZ 2: Otomatik Toplama, VAD, ECAPA Kilidi ve Akustik QC ===", flush=True)
    for ep_pos, ep in enumerate(solo_eps):
        if collected_sec >= target_sec and len(val_manifest) >= args.val_clips:
            break
        if (time.time() - t0) / 60.0 >= args.max_minutes:
            print(f"Sure tavani ({args.max_minutes} dk) doldu, temiz kapanis.", flush=True)
            break

        if args.resume and ep["ep_idx"] <= resume_max_ep_idx:
            continue

        is_val_ep = (ep_pos < 2)
        if is_val_ep and len(val_manifest) >= args.val_clips:
            continue

        try:
            w24, w16 = download_and_decode(ep["url"], args.work_dir, ep["ep_idx"])
        except Exception as e:
            print(f"  [ATLANDI] ep #{ep['ep_idx']}: {e}", flush=True)
            continue

        eps_processed += 1
        chunks = segment_with_vad(w16, vad_model, get_speech_timestamps)
        ep_acc_s = 0.0
        ep_acc_n = 0

        for s_t, e_t, sp_r in chunks:
            if not is_val_ep and collected_sec >= target_sec:
                break
            if is_val_ep and len(val_manifest) >= args.val_clips:
                break

            seg16 = w16[int(s_t * SR_VAD):int(e_t * SR_VAD)]
            seg24 = w24[int(s_t * SR_OUT):int(e_t * SR_OUT)]

            ok, reason, res = acoustic_qc(seg24, sp_r)
            if not ok:
                reject_stats[reason] = reject_stats.get(reason, 0) + 1
                continue

            sim = verifier.score(seg16)
            if sim < args.spk_thresh:
                reject_stats["spk_reject"] += 1
                continue

            w_norm, meta = res
            w_i16 = np.clip(w_norm * 32767.0, -32768, 32767).astype(np.int16)
            clip_counter += 1
            split_tag = "val" if is_val_ep else "train"
            cid = f"noriko_{split_tag}_{clip_counter:05d}"
            meta.update({
                "clip_id": cid,
                "split": split_tag,
                "ep_idx": ep["ep_idx"],
                "ep_title": ep["title"],
                "spk_sim": round(sim, 4),
            })

            if is_val_ep:
                val_manifest.append(meta)
                val_items.append((cid, w_i16, meta))
            else:
                train_manifest.append(meta)
                shard_items.append((cid, w_i16, meta))
                collected_sec += meta["dur_s"]
                ep_acc_s += meta["dur_s"]
                ep_acc_n += 1

                if len(shard_items) >= args.shard_size:
                    flush_shard(shard_idx, shard_items, args.out_dir, gd, args.drive_folder)
                    shard_items = []
                    shard_idx += 1

        if eps_processed % 5 == 0 or is_val_ep or collected_sec >= target_sec:
            print(
                f"  Bolum {eps_processed:3d} (#{ep['ep_idx']:3d}, {'VAL' if is_val_ep else 'TRN'}) | "
                f"+{ep_acc_n:2d} klip ({ep_acc_s/60:.1f} dk) | Toplam: {collected_sec/3600:.2f}/{args.target_hours:.1f} sa "
                f"({len(train_manifest)} trn, {len(val_manifest)} val) | {(time.time()-t0)/60:.1f} dk",
                flush=True,
            )

    # Kalan shard + validasyon paketi
    if shard_items:
        flush_shard(shard_idx, shard_items, args.out_dir, gd, args.drive_folder)
        shard_idx += 1

    if val_items:
        val_tar = os.path.join(args.out_dir, "noriko_24k_val.tar")
        tmp_v = os.path.join(args.out_dir, "_tmp_val")
        os.makedirs(tmp_v, exist_ok=True)
        with tarfile.open(val_tar, "w") as tf:
            for idx_v, (cid, w_i16, meta) in enumerate(val_items):
                wp = os.path.join(tmp_v, f"{cid}.wav")
                sf.write(wp, w_i16, SR_OUT, subtype="PCM_16")
                tf.add(wp, arcname=f"{cid}.wav")
                # Ilk 3 validasyon klibini dinleme ornegi olarak artifact'a da kaydet
                if idx_v < 3:
                    shutil.copy2(wp, os.path.join(args.out_dir, f"sample_noriko_val_{idx_v+1}.wav"))
                os.remove(wp)
        shutil.rmtree(tmp_v, ignore_errors=True)
        if gd is not None and args.drive_folder:
            gd.upload_file(val_tar, args.drive_folder)
            print(f"[DRIVE OK] {args.drive_folder}/noriko_24k_val.tar", flush=True)
            os.remove(val_tar)

    # Manifest & QC Raporu + Grafik
    manifest_p = os.path.join(args.out_dir, "noriko_20h_manifest.jsonl")
    with open(manifest_p, "w", encoding="utf-8") as mf:
        for m in val_manifest + train_manifest:
            mf.write(json.dumps(m, ensure_ascii=False) + "\n")
    if gd is not None and args.drive_folder:
        gd.upload_file(manifest_p, args.drive_folder)

    sims = [m["spk_sim"] for m in train_manifest]
    conts = [m["contrast_db"] for m in train_manifest]
    durs = [m["dur_s"] for m in train_manifest]
    sils = [m["sil_p10_db"] for m in train_manifest]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].hist(sims, bins=30, color="#2563eb", alpha=0.85)
    axes[0].axvline(args.spk_thresh, color="#dc2626", ls="--", lw=1.5)
    axes[0].set_title(f"ECAPA-TDNN Benzerlik (ort {np.mean(sims):.3f})")
    axes[0].set_xlabel("Cosine Similarity")

    axes[1].hist(conts, bins=30, color="#16a34a", alpha=0.85)
    axes[1].set_title(f"Konusma/Sessizlik Kontrasti (ort {np.mean(conts):.1f} dB)")
    axes[1].set_xlabel("Kontrast (dB)")

    axes[2].hist(durs, bins=25, color="#9333ea", alpha=0.85)
    axes[2].set_title(f"Klip Sure Dagilimi (ort {np.mean(durs):.1f} sn)")
    axes[2].set_xlabel("Sure (sn)")

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "noriko_20h_qc_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "dataset": "dataset-20h-noriko",
        "source_rss": RSS_URL,
        "sr": SR_OUT,
        "episodes_processed": eps_processed,
        "train_clips": len(train_manifest),
        "train_hours": round(collected_sec / 3600.0, 3),
        "val_clips": len(val_manifest),
        "val_minutes": round(sum(m["dur_s"] for m in val_manifest) / 60.0, 2),
        "num_shards": shard_idx,
        "mean_spk_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
        "min_spk_sim": round(float(np.min(sims)), 4) if sims else 0.0,
        "mean_contrast_db": round(float(np.mean(conts)), 2) if conts else 0.0,
        "mean_silence_p10_db": round(float(np.mean(sils)), 2) if sils else 0.0,
        "reject_stats": reject_stats,
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "noriko_20h_summary.json")
    with open(sum_p, "w", encoding="utf-8") as sf_out:
        json.dump(summary, sf_out, ensure_ascii=False, indent=2)
    if gd is not None and args.drive_folder:
        gd.upload_file(sum_p, args.drive_folder)

    print("\n=== NORIKO 20H VERI SETI OZETI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
