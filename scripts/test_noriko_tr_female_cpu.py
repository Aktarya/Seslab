#!/usr/bin/env python3
"""
Seslab Faz 2: Sifir-Atis Turkce Kadin Tinisi + Dogrudan Metin->Motor (TTS) CPU Testi (0.00 CU)
Mevcut Drive modelleri (Tur-1 W3 + Flow Ep 500 + BigVGAN v2 Dalga+Zarf FT) ile:
  A) Erkek Turkce klip (clip_c4_1064.npz) uzerinde 3 kadin tinisi varyanti:
     1) v1_motor_f0_250hz        : Ham erkek ses -> Noriko W3 -> motor F0 medyani 250 Hz -> VTL -> Flow -> BigVGAN FT
     2) v2_giris_plus7st         : Erkek ses (+7 yarim ton) -> Noriko W3 -> VTL -> Flow -> BigVGAN FT
     3) v3_hibrit_plus5st_250hz  : Erkek ses (+5 yarim ton) -> Noriko W3 -> motor F0 medyani 250 Hz -> VTL -> Flow -> BigVGAN FT
  B) Dogrudan Metin -> VTL Jest Skoru -> 400.909 Hz Motor30 (+3 VTL prosodi = 33 kanal) -> Flow Ep 500 -> BigVGAN FT:
     "Merhaba, ben Noriko. Bugün hava çok güzel, seninle Türkçe konuşuyorum."
"""

import os
import sys
import time
import json
import wave
import shutil
import argparse
import datetime
import subprocess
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
    VTL_HEADER,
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


def synth_text_to_motor30_and_wav(seq, speaker_path: str, work_dir: str, tag: str, f0_lo: float, f0_hi: float):
    """
    SAMPA fonem dizisini VTL jest skoru uzerinden 400.909 Hz motor30 ([glottis(11), tract(19)])
    ve dogal Noriko kadin F0 egrisiyle 24 kHz VTL sesine cevirir.
    """
    import vocaltractlab_cython as vtl
    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    wroot = os.path.join(work_dir, f"vtl_tts_{tag}")
    wdest = os.path.join(wroot, "vocaltractlab_cython")
    shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
    shutil.copyfile(speaker_path, os.path.join(wdest, "resources", "JD3.speaker"))

    seg_p = os.path.join(wroot, f"{tag}.seg")
    ges_p = os.path.join(wroot, f"{tag}.ges")
    mot_p = os.path.join(wroot, f"{tag}.mot")
    with open(seg_p, "w", encoding="utf-8") as f:
        for ph, dur in seq:
            f.write(f"name = {ph}; duration_s = {dur:.4f};\n")

    env = dict(os.environ)
    env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = (
        f"import vocaltractlab_cython as vtl; "
        f"vtl.phoneme_file_to_gesture_file({json.dumps(seg_p)}, {json.dumps(ges_p)}); "
        f"vtl.gesture_file_to_motor_file({json.dumps(ges_p)}, {json.dumps(mot_p)})"
    )
    r = subprocess.run([sys.executable, "-c", cmd], env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"VTL TTS jest/motor hata: {(r.stderr or r.stdout)[-500:]}")

    with open(mot_p, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    # Ilk satir glottis model adi ("Geometric glottis"), ikinci satir n_states
    n_states = int(lines[1])
    g_list, t_list = [], []
    idx = 2
    for _ in range(n_states):
        g_list.append([float(x) for x in lines[idx].split()])
        t_list.append([float(x) for x in lines[idx + 1].split()])
        idx += 2
    g_arr = np.asarray(g_list, dtype=np.float32)  # [T_400, 11]
    t_arr = np.asarray(t_list, dtype=np.float32)  # [T_400, 19]

    # Dogal Noriko kadin F0 prosodi egrisi (265 -> 225 Hz yumusak inis + hafif hece dalgalanmasi)
    t_axis = np.linspace(0.0, 1.0, n_states, dtype=np.float32)
    f0_curve = 262.0 - 38.0 * t_axis + 14.0 * np.sin(2.0 * np.pi * 3.5 * t_axis)
    g_arr[:, 0] = np.clip(f0_curve, max(f0_lo, 120.0), min(f0_hi, 380.0))

    mp = np.concatenate([g_arr, t_arr], axis=1)  # [T_400, 30] ([glottis, tract])
    vtl_wav = synth_vtl_400hz(mp, speaker_path, work_dir, f"{tag}_synth")
    return mp, vtl_wav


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
    print(f"=== NORIKO SIFIR-ATIS TURKCE KADIN TINISI + METIN->MOTOR TESTI | Cihaz: {device} ===", flush=True)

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

    def motor_and_vtl_to_final_wav(mp_400: np.ndarray, vtl_wav: np.ndarray, cfg_scale: float = 1.25):
        with torch.no_grad():
            vm = get_mel_spec(torch.from_numpy(vtl_wav).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
        n_fr = vm.shape[1]
        mp_93 = F.interpolate(
            torch.from_numpy(mp_400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
        ).squeeze(0).numpy()
        # +3 VTL prosody kanali (log_f0, voiced, log_rms) dogrudan vtl_wav'dan cikarilir -> 33 kanal!
        pros = extract_f0_voicing_energy_female(vtl_wav, n_fr)
        c33 = np.concatenate([mp_93, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
        cond = np.concatenate([(vm - vtl_mean) / vtl_std, (c33 - c33_mean) / c33_std], axis=0)
        with torch.inference_mode():
            pred_n = sample_ode_midpoint(
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device), steps=16, cfg_scale=cfg_scale, sway_coef=-0.5, seed=42
            )
            pred_m = pred_n * t_real_std + t_real_mean
            wav_out = bigvgan_model(pred_m).squeeze().float().cpu().numpy()
        return wav_out

    # A) Erkek Turkce klip uzerinde 3 kadin tinisi varyanti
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
        mp = np.clip(mn * w3_std[:, None] + w3_mean[:, None], w3_lo[:, None], w3_hi[:, None]).T

        if target_f0_med_hz > 0.0:
            f0_col = mp[:, 0].copy()
            active = f0_col > 75.0
            cur_med = float(np.median(f0_col[active])) if np.any(active) else 170.0
            scale = float(np.clip(target_f0_med_hz / max(cur_med, 60.0), 0.7, 2.2))
            mp[:, 0] = np.clip(f0_col * scale, w3_lo[0], w3_hi[0])
            print(f"  [{name}] motor F0 olcegi: {cur_med:.1f} Hz -> {target_f0_med_hz:.1f} Hz (x{scale:.2f})", flush=True)

        vtl_wav = align_rms(synth_vtl_400hz(mp, args.speaker, args.work_dir, name), rms_ref_tr)
        wav_out = motor_and_vtl_to_final_wav(mp, vtl_wav, cfg_scale=1.25)[:len(tr_ref_male)]
        write_wav_24k(os.path.join(args.out_dir, f"noriko_tr_kadin_{name}.wav"), wav_out)
        pt = measure_pitch_timbre(wav_out)
        bz = round(compute_buzz93_db(wav_out), 2)
        print(
            f"  [{name}] tamam ({time.time()-t_v:.1f} sn) | F0 med={pt['f0_med_hz']} Hz "
            f"| centroid={pt['centroid_hz']} Hz | Buzz93={bz} dB",
            flush=True,
        )
        return wav_out, pt, bz

    wav_v1, pt_v1, bz_v1 = run_variant("v1_motor_f0_250hz", tr_ref_male, target_f0_med_hz=250.0)

    tr_plus7 = librosa.effects.pitch_shift(tr_ref_male, sr=SR, n_steps=7.0).astype(np.float32)
    wav_v2, pt_v2, bz_v2 = run_variant("v2_giris_plus7st", tr_plus7, target_f0_med_hz=0.0)

    tr_plus5 = librosa.effects.pitch_shift(tr_ref_male, sr=SR, n_steps=5.0).astype(np.float32)
    wav_v3, pt_v3, bz_v3 = run_variant("v3_hibrit_plus5st_250hz", tr_plus5, target_f0_med_hz=250.0)

    # B) Dogrudan Metin -> VTL Jest Skoru -> Motor30 (+3 VTL prosodi) -> Flow Ep 500 -> BigVGAN FT
    # Cumle: "Merhaba, ben Noriko. Bugün hava çok güzel, seninle Türkçe konuşuyorum."
    tts_ref_text = "Merhaba, ben Noriko. Bugün hava çok güzel, seninle Türkçe konuşuyorum."
    tts_seq = [
        ("", 0.10),
        # Merhaba
        ("m", 0.075), ("E", 0.090), ("r", 0.055), ("h", 0.065), ("a", 0.095), ("b", 0.060), ("a", 0.110),
        ("", 0.12),
        # ben
        ("b", 0.060), ("E", 0.085), ("n", 0.070),
        ("", 0.04),
        # Noriko
        ("n", 0.065), ("O", 0.085), ("r", 0.055), ("i", 0.080), ("k", 0.065), ("O", 0.115),
        ("", 0.22),
        # Bugün
        ("b", 0.060), ("u", 0.085), ("g", 0.060), ("y", 0.090), ("n", 0.070),
        ("", 0.04),
        # hava
        ("h", 0.065), ("a", 0.090), ("v", 0.065), ("a", 0.095),
        ("", 0.04),
        # çok
        ("t", 0.055), ("S", 0.070), ("O", 0.090), ("k", 0.070),
        ("", 0.04),
        # güzel
        ("g", 0.060), ("y", 0.085), ("z", 0.065), ("E", 0.090), ("l", 0.085),
        ("", 0.16),
        # seninle
        ("s", 0.075), ("E", 0.080), ("n", 0.060), ("i", 0.080), ("n", 0.065), ("l", 0.060), ("E", 0.095),
        ("", 0.04),
        # Türkçe
        ("t", 0.060), ("y", 0.085), ("r", 0.055), ("k", 0.060), ("t", 0.050), ("S", 0.065), ("E", 0.095),
        ("", 0.04),
        # konuşuyorum
        ("k", 0.065), ("O", 0.080), ("n", 0.060), ("u", 0.080), ("S", 0.075), ("u", 0.075),
        ("j", 0.055), ("O", 0.080), ("r", 0.055), ("u", 0.085), ("m", 0.095),
        ("", 0.14),
    ]
    t_tts = time.time()
    mp_tts, vtl_tts_wav = synth_text_to_motor30_and_wav(
        tts_seq, args.speaker, args.work_dir, "merhaba_noriko", float(w3_lo[0]), float(w3_hi[0])
    )
    vtl_tts_wav = align_rms(vtl_tts_wav, rms_ref_tr)
    wav_tts_final = motor_and_vtl_to_final_wav(mp_tts, vtl_tts_wav, cfg_scale=1.25)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tr_metin_ham_vtl.wav"), vtl_tts_wav)
    write_wav_24k(os.path.join(args.out_dir, "noriko_tr_metin_flow_bigvgan.wav"), wav_tts_final)
    pt_tts = measure_pitch_timbre(wav_tts_final)
    bz_tts = round(compute_buzz93_db(wav_tts_final), 2)
    print(
        f"  [metin->motor TTS] tamam ({time.time()-t_tts:.1f} sn) | F0 med={pt_tts['f0_med_hz']} Hz "
        f"| centroid={pt_tts['centroid_hz']} Hz | Buzz93={bz_tts} dB",
        flush=True,
    )

    # Whisper-small TR ASR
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
    t_tts_vtl = transcribe_tr(vtl_tts_wav)
    t_tts_final = transcribe_tr(wav_tts_final)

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
        "direct_text_to_motor": {
            "ref_text": tts_ref_text,
            **pt_tts, "buzz93_db": bz_tts,
            "vtl_text": t_tts_vtl,
            "final_text": t_tts_final,
            "final_cer_pct": round(char_error_rate(tts_ref_text, t_tts_final) * 100.0, 2),
            "final_wer_pct": round(word_error_rate(tts_ref_text, t_tts_final) * 100.0, 2),
        },
        "elapsed_min": round((time.time() - t0) / 60.0, 1),
        "timestamp": (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    with open(os.path.join(args.out_dir, "tr_kadin_tinisi_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== TURKCE KADIN TINISI + METIN->MOTOR OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
