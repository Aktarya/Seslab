#!/usr/bin/env python3
"""
Seslab Faz 3.3: Ucretsiz CPU (0.00 CU) Hiz / Length-Scale Karsilastirma Testi
- Ayni egitilmis Drive modeli (noriko_tts_f33_multilingual_ja_tr.pt) ile yeniden egitim olmadan
  length_scale ve pause_scale parametrelerinin 30-Motor Flow uzerindeki etkisini gosterir:
    1) noriko_f33_ja_custom_ls115.wav (length_scale=1.15, pause_scale=1.20)
    2) noriko_f33_ja_custom_ls128.wav (length_scale=1.28, pause_scale=1.30)
    3) noriko_f33_ja_val_ls115.wav    (length_scale=1.15, pause_scale=1.20)
- Cikti paketini (faz3_3_speed_test.tar.gz) dogrudan Google Drive'a yukler (0 byte GitHub kotasi).
"""

import os
import sys
import time
import json
import tarfile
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
from train_noriko_step3_1_flow_v23 import (
    SR_VTL_DEFAULT,
    extract_f0_voicing_energy_female,
    compute_buzz93_db,
    char_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import SR_MOTOR_TTS, align_rms
from train_noriko_faz3_3_multilingual_tts import (
    PAUSE_TOKENS,
    WB_MARK,
    ja_to_ipa_with_wb,
    MultilingualMotorTTS,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="work_f33_spd")
    parser.add_argument("--out-dir", default="out_f33_spd")
    parser.add_argument("--bigvgan-dir", default="BigVGAN")
    parser.add_argument("--speaker", default="results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--ckpt-name", default="noriko_tts_f33_multilingual_ja_tr.pt")
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cpu")
    t0 = time.time()

    from gdrive_sync import GDriveClient
    gd = GDriveClient()

    tts_p = os.path.join(args.work_dir, args.ckpt_name)
    flow_p = os.path.join(args.work_dir, "noriko_flow_v23_ep500.pt")
    bv_p = os.path.join(args.work_dir, "noriko_bigvgan_v2_ft_dalgazarf.pt")
    gd.download_file(args.drive_s3, args.ckpt_name, tts_p)
    gd.download_file(args.drive_s3, "noriko_flow_v23_ep500.pt", flow_p)
    gd.download_file(args.drive_s3, "noriko_bigvgan_v2_ft_dalgazarf.pt", bv_p)

    ck_tts = torch.load(tts_p, map_location=device, weights_only=False)
    vocab = ck_tts["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id["<unk>"]
    m_mean = np.asarray(ck_tts["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck_tts["m_std"], dtype=np.float32)
    m_lo = np.asarray(ck_tts["m_lo"], dtype=np.float32)
    m_hi = np.asarray(ck_tts["m_hi"], dtype=np.float32)
    net_ema = MultilingualMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device).eval()
    net_ema.load_state_dict(ck_tts["model_ema"])
    del ck_tts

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

    pause_id_mins = {tok2id["<sp>"]: 8, tok2id["<sil>"]: 22, tok2id["<breath>"]: 15}

    def synth_one(ipa_tokens, tag: str, length_scale: float, pause_scale: float):
        ids = np.array([tok2id.get(t, unk_id) for t in ipa_tokens], dtype=np.int64)
        x_t = torch.from_numpy(ids).unsqueeze(0).to(device)
        m100_n, d_list = net_ema.synthesize_motor100(
            x_t, lang_id=0, spk_id=0, pause_id_mins=pause_id_mins,
            steps=24, cfg_scale=1.5, length_scale=length_scale, dur_temp=0.65,
            pause_scale=pause_scale, seed=42,
        )
        m100 = np.clip(m100_n * m_std[:, None] + m_mean[:, None], m_lo[:, None], m_hi[:, None])
        n_400 = max(20, int(round(m100.shape[1] * (SR_VTL_DEFAULT / SR_MOTOR_TTS))))
        m400 = F.interpolate(
            torch.from_numpy(m100).unsqueeze(0), size=n_400, mode="linear", align_corners=False
        ).squeeze(0).numpy().T
        vtl_wav = align_rms(synth_vtl_400hz(m400, args.speaker, args.work_dir, tag), 0.085)
        with torch.no_grad():
            vm = get_mel_spec(torch.from_numpy(vtl_wav).unsqueeze(0).to(device), h_bv).squeeze(0).cpu().numpy()
        n_fr = vm.shape[1]
        mp_93 = F.interpolate(
            torch.from_numpy(m400.T).unsqueeze(0), size=n_fr, mode="linear", align_corners=False
        ).squeeze(0).numpy()
        pros = extract_f0_voicing_energy_female(vtl_wav, n_fr)
        c33 = np.concatenate([mp_93, pros[:, [1, 2, 3]].T], axis=0).astype(np.float32)
        cond = np.concatenate([(vm - f_vtl_mean) / f_vtl_std, (c33 - f_c33_mean) / f_c33_std], axis=0)
        with torch.inference_mode():
            pred_n = sample_ode_midpoint(
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device), steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42
            )
            pred_m = pred_n * f_real_std + f_real_mean
            wav_out = bigvgan_model(pred_m).squeeze().float().cpu().numpy()
        dur_s = len(wav_out) / float(SR)
        buzz = compute_buzz93_db(wav_out)
        print(f"  [OK] {tag}: dur={dur_s:.2f}s | Buzz93={buzz:.2f} dB", flush=True)
        return wav_out, dur_s, buzz

    ja_custom_txt = "こんにちは、のりこです。今日はとてもいい天気ですね。一緒に楽しく話しましょう。"
    ja_custom_ipa = ["<breath>"] + [t for t in ja_to_ipa_with_wb(ja_custom_txt) if t != WB_MARK] + ["<sil>"]

    ja_val_txt = "第1弾のテーマ、コーヒーかお酒かというエピソードを聞いてもらえたかな。今日は運動について話します。第2弾、運動が好きか嫌いか。"
    ja_val_ipa = ["<sil>"] + [t for t in ja_to_ipa_with_wb(ja_val_txt) if t != WB_MARK] + ["<sil>"]

    w_c115, d_c115, b_c115 = synth_one(ja_custom_ipa, "ja_custom_ls115", 1.15, 1.20)
    w_c128, d_c128, b_c128 = synth_one(ja_custom_ipa, "ja_custom_ls128", 1.28, 1.30)
    w_v115, d_v115, b_v115 = synth_one(ja_val_ipa, "ja_val_ls115", 1.15, 1.20)

    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_custom_ls115.wav"), w_c115)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_custom_ls128.wav"), w_c128)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_val_ls115.wav"), w_v115)

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").eval()

    def asr_ja(wav24):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = w_mod.generate(inp, language="ja", task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    h_c115 = asr_ja(w_c115)
    h_c128 = asr_ja(w_c128)
    h_v115 = asr_ja(w_v115)

    summary = {
        "ja_custom_ls115": {"dur_s": round(d_c115, 2), "buzz93_db": round(b_c115, 2), "cer_pct": round(char_error_rate(ja_custom_txt, h_c115)*100, 2), "hyp": h_c115},
        "ja_custom_ls128": {"dur_s": round(d_c128, 2), "buzz93_db": round(b_c128, 2), "cer_pct": round(char_error_rate(ja_custom_txt, h_c128)*100, 2), "hyp": h_c128},
        "ja_val_ls115": {"dur_s": round(d_v115, 2), "buzz93_db": round(b_v115, 2), "cer_pct": round(char_error_rate(ja_val_txt, h_v115)*100, 2), "hyp": h_v115},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "faz3_3_speed_test_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    bundle_p = os.path.join(args.work_dir, "faz3_3_speed_test.tar.gz")
    with tarfile.open(bundle_p, "w:gz") as tf:
        for fn in sorted(os.listdir(args.out_dir)):
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd.upload_file(bundle_p, args.drive_s3, "faz3_3_speed_test.tar.gz")
    print(f"[DRIVE OK] {args.drive_s3}/faz3_3_speed_test.tar.gz", flush=True)


if __name__ == "__main__":
    main()
