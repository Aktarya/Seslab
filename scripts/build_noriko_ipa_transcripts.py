#!/usr/bin/env python3
"""
Seslab Faz 3.1: 20 Saatlik Noriko Veri Seti Transkript + Evrensel IPA Fonem Etiketleme
- Drive Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz icindeki 6.533 egitim + 20 val klibi okur.
- PyTorch bf16 batched openai/whisper-large-v3-turbo (batch=32) ile tum klipleri Japonca metne cevirir (~6-9 dk).
- pyopenjtalk ile Japonca metinleri aksan/mora/duraklamali fonemlere ve 1-e-1 Evrensel IPA tokenlarina cevirir.
- Tek bir JSON (noriko_20h_ipa_transcripts.json) olarak Drive'a kaydeder; sonraki tum Faz 3 egitimleri bunu kullanir.
"""

import os
import sys
import io
import time
import json
import tarfile
import argparse
import datetime
import numpy as np
import torch
from scipy.signal import resample_poly

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# OpenJTalk -> Evrensel IPA token haritasi (ileride Turkce IPA ile ortak alfabe)
OJT_TO_IPA = {
    "a": "a", "A": "a",
    "i": "i", "I": "i",
    "u": "u", "U": "u",
    "e": "e", "E": "e",
    "o": "o", "O": "o",
    "N": "ɴ",
    "cl": "ʔ",
    "pau": "<pau>",
    "sil": "<pau>",
    "k": "k", "ky": "kʲ",
    "g": "g", "gy": "gʲ",
    "s": "s", "sh": "ɕ",
    "z": "z", "j": "dʑ",
    "t": "t", "ts": "ts", "ch": "tɕ", "ty": "tʲ",
    "d": "d", "dy": "dʲ",
    "n": "n", "ny": "ɲ",
    "h": "h", "hy": "ç", "f": "ɸ",
    "b": "b", "by": "bʲ",
    "p": "p", "py": "pʲ",
    "m": "m", "my": "mʲ",
    "y": "j",
    "r": "ɾ", "ry": "ɾʲ",
    "w": "w",
    "v": "v",
}


def ja_to_ipa_tokens(text: str):
    import pyopenjtalk
    raw = pyopenjtalk.g2p(text, kana=False).strip()
    if not raw:
        return []
    toks = []
    for p in raw.split():
        mapped = OJT_TO_IPA.get(p)
        if mapped:
            if mapped == "<pau>" and toks and toks[-1] == "<pau>":
                continue
            toks.append(mapped)
    return toks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-src", default="Projeler/Seslab/datasets/dataset-20h-noriko-vtl-r2-400hz")
    parser.add_argument("--model-id", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--work-dir", default="/content/work_ipa_noriko")
    parser.add_argument("--out-dir", default="/content/out_ipa_noriko")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if use_cuda else torch.float32)
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"=== FAZ 3.1: NORIKO 20H TRANSKRIPT + IPA ETIKETLEME | GPU: {gpu_name} | {args.model_id} ===", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    proc = WhisperProcessor.from_pretrained(args.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype).to(device).eval()

    tar_names = ["noriko_init_vtl_val.tar"] + [f"noriko_init_vtl_shard_{i:03d}.tar" for i in range(14)]
    records = {}
    vocab_counts = {}
    empty_cnt = 0

    for ti, tname in enumerate(tar_names):
        is_val = (ti == 0)
        tp = os.path.join(args.work_dir, tname)
        gd.download_file(args.drive_src, tname, tp)

        clips = []  # (cid, wav16, dur_s, n_motor)
        with tarfile.open(tp, "r") as tf:
            members = sorted([m for m in tf.getmembers() if m.name.endswith(".npz")], key=lambda x: x.name)
            for m in members:
                cid = os.path.splitext(os.path.basename(m.name))[0]
                d = np.load(io.BytesIO(tf.extractfile(m).read()))
                r24 = d["real_wav"].astype(np.float32) / 32768.0
                n_mot = int(d["motor30"].shape[0])
                dur_s = round(len(r24) / 24000.0, 3)
                w16 = resample_poly(r24, 2, 3).astype(np.float32)
                clips.append((cid, w16, dur_s, n_mot))
        os.remove(tp)

        bs = max(1, args.batch_size)
        for bi in range(0, len(clips), bs):
            chunk = clips[bi:bi + bs]
            wavs = [c[1] for c in chunk]
            inp = proc(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                ids = model.generate(inp, language="ja", task="transcribe", max_new_tokens=160)
            texts = proc.batch_decode(ids, skip_special_tokens=True)
            for (cid, _, dur_s, n_mot), txt in zip(chunk, texts):
                txt = txt.strip()
                ipa = ja_to_ipa_tokens(txt) if txt else []
                if not ipa:
                    empty_cnt += 1
                for tok in ipa:
                    vocab_counts[tok] = vocab_counts.get(tok, 0) + 1
                records[cid] = {
                    "split": "val" if is_val else "train",
                    "dur_s": dur_s,
                    "n_motor_400hz": n_mot,
                    "ja_text": txt,
                    "ipa": ipa,
                }

        print(
            f"  [{ti+1:2d}/{len(tar_names)}] {tname} tamam | toplam={len(records)} klip | "
            f"bos={empty_cnt} | {(time.time()-t0)/60.0:.1f} dk",
            flush=True,
        )

    vocab_sorted = sorted(vocab_counts.keys())
    payload = {
        "version": "noriko_20h_ipa_v1",
        "asr_model": args.model_id,
        "g2p": "pyopenjtalk -> universal_ipa",
        "total_clips": len(records),
        "empty_clips": empty_cnt,
        "vocab": vocab_sorted,
        "vocab_counts": vocab_counts,
        "records": records,
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    out_json = os.path.join(args.out_dir, "noriko_20h_ipa_transcripts.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    gd.upload_file(out_json, args.drive_src)
    mb = os.path.getsize(out_json) / (1024 * 1024)
    print(f"[DRIVE OK] {args.drive_src}/noriko_20h_ipa_transcripts.json ({mb:.2f} MB)", flush=True)

    # Kucuk ozet + 8 ornek satir (Actions artifact icin)
    sample_ids = sorted(records.keys())[:8]
    summary = {
        "gpu": gpu_name,
        "asr_model": args.model_id,
        "total_clips": len(records),
        "empty_clips": empty_cnt,
        "vocab_size": len(vocab_sorted),
        "vocab": vocab_sorted,
        "json_mb": round(mb, 2),
        "samples": {k: records[k] for k in sample_ids},
        "elapsed_min": payload["elapsed_min"],
        "timestamp": payload["timestamp"],
    }
    sum_p = os.path.join(args.out_dir, "step3_ipa_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== FAZ 3.1 IPA ETIKETLEME OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
