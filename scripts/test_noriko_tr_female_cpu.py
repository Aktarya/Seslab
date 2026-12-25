#!/usr/bin/env python3
"""
Seslab Faz 2: Sifir-Atis Turkce Kadin Tinisi Hizli CPU Testi (0.00 CU)
Mevcut Drive modelleri (Tur-1 W3 + Flow Ep 500 + BigVGAN v2 Dalga+Zarf FT) ile
erkek Turkce referans klibini (clip_c4_1064.npz) 3 farkli kadin perde/tini yontemiyle sentezler:
  1) v1_motor_f0   : Ham erkek ses -> Noriko W3 -> motor F0 medyani 250 Hz'e cek -> VTL -> Flow -> BigVGAN FT
  2) v2_giris_shift: Erkek ses (+7 yarim ton pitch_shift) -> Noriko W3 -> VTL -> Flow -> BigVGAN FT
  3) v3_hibrit     : Erkek ses (+5 yarim ton) -> Noriko W3 -> motor F0 medyani 250 Hz -> VTL -> Flow -> BigVGAN FT
Ayrica her biri icin F0 (medyan/p10/p90), spektral merkez (centroid), Buzz93 ve Whisper-medium TR CER/WER olcer.
"""

import os
import sys
import time
import json
import argparse
import datetime
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_flow_bigvgan import (
    SR, HOP_LENGTH, N_MELS,
    FlowMelNet, sample_ode_midpoint, load_bigvgan_v2, write_wav_24k,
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
    download_tr_clip,
)


def measure_pitch_timbre(wav24: np.ndarray, sr: int = SR):
    n_fr = len(wav24) // HOP_LENGTH
    f5 = extract_f0_voicing_energy_female(wav24, n_fr, sr=sr, hop=HOP_LENGTH)
    v = f5[:, 2] > 0.5
    f0 = f5[v, 0]
    win = 960
    pad = win // 2
    xp = np.pad(wav24, (pad, pad + win), mode="reflect")
    idx = np.arange(n_fr)[:, None] * HOP_LENGTH + np.arange(win)[None, :]
    frames = xp[idx]
    if np.any(v):
        mag = np.abs(np.fft.rfft(frames[v] * np.hanning(win), n=2048, axis=1))
        freqs = np.fft.rfftfreq(2048, d=1.0 / sr)
        cent = np.sum(mag * freqs[None, :], axis=1) / (np.sum(mag, axis=1) + 1e-8)
        return {
            "voiced_pct": round(float(v.mean() * 100.0), 1),
            "f0_med_hz": round(float(np.median(f0)), 1),
            "f0_p10_hz": round(float(np.percentile(f0, 10)), 1),
            "f0_p90_hz": round(float(np.percentile(f0, 90)), 1),
            "centroid_hz": round(float(np.median(cent)), 0),
        }
    return {"voiced_pct": 0.0, "f0_med_hz": 0.0, "f0_p10_hz": 0.0, "f0_p90_hz": 0.0, "centroid_hz": 0.0}


def align_rms(yv: np.ndarray, target_rms: float) -> np.ndarray:
    yv = yv * (target_rms / (float(np.sqrt(np.mean(yv ** 2))) + 1e-6))
    pk = float(np.max(np.abs(yv)) + 1e-6)
    return yv * (0.96 / pk) if pk > 0.96 else yv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-w3", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--speaker", default="results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--bigvgan-dir", default="BigVGAN")
    parser.add_argument("--repo", default="Aktarya/Seslab")
    parser.add_argument("--work-dir", default="work_tr_female")
    parser.add_argument("--out-dir", default="out_tr_female")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== NORIKO SIFIR-ATIS TURKCE KADIN TINISI TESTI | Cihaz: {device} ===", flush=True)

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    # 1) Modelleri indir
    w3_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    flow_p = os.path.join(args.work_dir, "noriko_flow_v23_ep500.pt")
    bv_ft_p = os.path.join(args.work_dir, "noriko_bigvgan_v2_ft_dalgazarf.pt")
    gd.download_file(args.drive_w3, "noriko_tensortract_v2_1_400hz.pt", w3_p)
    gd.download_file(args.drive_s3, "noriko_flow_v23_ep500.pt", flow_p)
    gd.download_file(args.drive_s3, "noriko_bigvgan_v2_ft_dalgazarf.pt", bv_ft_p)

    # BigVGAN v2 + Fine-Tuned Dalga+Zarf agirliklari
    bigvgan_model, h_bv, get_mel_spec = load_bigvgan_v2(args.bigvgan_dir, device)
    ck_bv = torch.load(bv_ft_p, map_location=device, weights_only=False)
    bigvgan_model.load_state_dict({k: v.float().to(device) for k, v in ck_bv["generator_fp16"].items()})
    bigvgan_model.eval()
    del ck_bv
    print(f"[OK] BigVGAN v2 Dalga+Zarf FT yuklendi ({(time.time()-t0):.1f} sn)", flush=True)

    # Flow Ep 500
    ck_flow = torch.load(flow_p, map_location=device, weights_only=False)
    flow_net = FlowMelNet(mel_dim=N_MELS, cond_dim=N_MELS + 33, dim=512, n_layers=12).to(device).eval()
    flow_net.load_state_dict(ck_flow["model"])
    real_mean = np.asarray(ck_flow["real_mean"], dtype=np.float32)
    real_std = np.asarray(ck_flow["real_std"], dtype=np.float32)
    vtl_mean = np.asarray(ck_flow["vtl_mean"], dtype=np.float32)
    vtl_std = np.asarray(ck_flow["vtl_std"], dtype=np.float32)
    c33_mean = np.asarray(ck_flow["c33_mean"], dtype=np.float32)
    c33_std = np.asarray(ck_flow["c33_std"], dtype=np.float32)
    t_real_mean = torch.from_numpy(real_mean).unsqueeze(0).to(device)
    t_real_std = torch.from_numpy(real_std).unsqueeze(0).to(device)
    del ck_flow

    # Noriko W3
    ck_w3 = torch.load(w3_p, map_location=device, weights_only=False)
    w3_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device).eval()
    w3_net.load_state_dict(ck_w3["state_dict"])
    w3_mean = np.asarray(ck_w3["m_mean"], dtype=np.float32)
    w3_std = np.asarray(ck_w3["m_std"], dtype=np.float32)
    w3_lo = np.asarray(ck_w3["lo_30"], dtype=np.float32)
    w3_hi = np.asarray(ck_w3["hi_30"], dtype=np.float32)
    sr_vtl_w3 = float(ck_w3.get("sr_vtl", SR_VTL_DEFAULT))
    del ck_w3

    # Turkce test klibi
    tr_npz_p = download_tr_clip(args.repo, "dataset-5h-v21", "clip_c4_1064.npz", os.path.join(args.work_dir, "tr_val"))
    td = np.load(tr_npz_p)
    tr_ref_male = td["real_int16"].astype(np.float32) / 32768.0
    rms_ref_tr = float(np.sqrt(np.mean(tr_ref_male ** 2)) + 1e-6)

    import librosa

    def run_variant(name: str, wav_in: np.ndarray, target_f0_med_hz: float = 0.0):
        t_v = time.time()
        n_vtl = max(10, int(round(len(wav_in) * (sr_vtl_w3 / float(SR)))))
        mel4, rms4 = compute_400hz_audio_feats(wav_in, n_vtl, sr_vtl_w3)
        lr4 = ((np.log(rms4.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
        f81 = np.concatenate([mel4.astype(np.float32), lr4], axis=0)
        with torch.inference_mode():
            mn = w3_net(torch.from_numpy(f81).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
        mp = np.clip(mn * w3_std[:, None] + w3_mean[:, None], w3_lo[:, None], w3_hi[:, None]).T  # [T_400, 30]

        if target_f0_med_hz > 0.0:
            # Sadece aktif (sesli, f0 > 75 Hz) cercevelerin medyanina gore f0 olcekle
            f0_col = mp[:, 0].copy()
            active = f0_col > 75.0
            cur_med = float(np.median(f0_col[active])) if np.any(active) else 170.0
            scale = float(np.clip(target_f0_med_hz / max(cur_med, 60.0), 0.7, 2.2))
            mp[:, 0] = np.clip(f0_col * scale, w3_lo[0], w3_hi[0])
            print(f"  [{name}] motor F0 olcegi: {cur_med:.1f} Hz -> {target_f0_med_hz:.1f} Hz (x{scale:.2f})", flush=True)

        vtl_wav = align_rms(synth_vtl_400hz(mp, args.speaker, args.work_dir, name), rms_ref_tr)
        with torch.no_grad():
            vm = get_mel_spec(torch.from_numpy(vtl_wav).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
        n_fr = vm.shape[1]
        mp_93 = F.interpolate(
            torch.from_numpy(mp.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
        ).squeeze(0).numpy()
        pros = extract_f0_voicing_energy_female(vtl_wav, n_fr)
        c33 = np.concatenate([mp_93, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
        cond = np.concatenate([(vm - vtl_mean) / vtl_std, (c33 - c33_mean) / c33_std], axis=0)

        with torch.inference_mode():
            pred_n = sample_ode_midpoint(
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device), steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42
            )
            pred_m = pred_n * t_real_std + t_real_mean
            wav_out = bigvgan_model(pred_m).squeeze().float().cpu().numpy()

        L = min(len(tr_ref_male), len(wav_out))
        wav_out = wav_out[:L]
        out_p = os.path.join(args.out_dir, f"noriko_tr_kadin_{name}.wav")
        write_wav_24k(out_p, wav_out)
        pt = measure_pitch_timbre(wav_out)
        bz = round(compute_buzz93_db(wav_out), 2)
        print(
            f"  [{name}] tamam ({time.time()-t_v:.1f} sn) | F0 med={pt['f0_med_hz']} Hz "
            f"(p10={pt['f0_p10_hz']}, p90={pt['f0_p90_hz']}) | centroid={pt['centroid_hz']} Hz | Buzz93={bz} dB",
            flush=True,
        )
        return wav_out, pt, bz

    wav_v1, pt_v1, bz_v1 = run_variant("v1_motor_f0_250hz", tr_ref_male, target_f0_med_hz=250.0)

    tr_plus7 = librosa.effects.pitch_shift(tr_ref_male, sr=SR, n_steps=7.0).astype(np.float32)
    wav_v2, pt_v2, bz_v2 = run_variant("v2_giris_plus7st", tr_plus7, target_f0_med_hz=0.0)

    tr_plus5 = librosa.effects.pitch_shift(tr_ref_male, sr=SR, n_steps=5.0).astype(np.float32)
    wav_v3, pt_v3, bz_v3 = run_variant("v3_hibrit_plus5st_250hz", tr_plus5, target_f0_med_hz=250.0)

    # Whisper-small (CPU'da cok hizli ve Turkce'de yuksek dogruluklu) ile ASR kiyaslamasi
    del flow_net, bigvgan_model, w3_net
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device).eval()

    def transcribe_tr(wav24):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language="tr", task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ref_txt = "Şimdi şunları yapacağım. Önce kaydınızı güncelleyeceğim. Sonra size yazılı bir özet göndereceğim. En son da takip bildirimi açacağım. Bunların tamamı en fazla 3 dakika sürecek. Hattayken hepsini bitireceğim."
    t1 = transcribe_tr(wav_v1)
    t2 = transcribe_tr(wav_v2)
    t3 = transcribe_tr(wav_v3)

    summary = {
        "ref_text": ref_txt,
        "v1_motor_f0_250hz": {
            **pt_v1, "buzz93_db": bz_v1,
            "cer_pct": round(char_error_rate(ref_txt, t1) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, t1) * 100.0, 2),
            "text": t1,
        },
        "v2_giris_plus7st": {
            **pt_v2, "buzz93_db": bz_v2,
            "cer_pct": round(char_error_rate(ref_txt, t2) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, t2) * 100.0, 2),
            "text": t2,
        },
        "v3_hibrit_plus5st_250hz": {
            **pt_v3, "buzz93_db": bz_v3,
            "cer_pct": round(char_error_rate(ref_txt, t3) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, t3) * 100.0, 2),
            "text": t3,
        },
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "tr_kadin_tinisi_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== TURKCE KADIN TINISI TEST OZETI ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
