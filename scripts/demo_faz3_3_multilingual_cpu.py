#!/usr/bin/env python3
"""
Seslab Faz 3.3: Ucretsiz CPU (0.00 CU) Uctan-Uca Cok Dilli TTS Demosu
- Drive'daki egitilmis noriko_tts_f33_multilingual_ja_tr.pt (Ep 55 BEST EMA) + Flow Ep 500 + BigVGAN FT ile
  SIFIR SES GIRISI kullanarak 4 uctan-uca TTS demosu uretir (tumu spk_id=0 Noriko kadin tinisi!):
    1) noriko_f33_ja_val_final.wav    (Japonca val cumlesi, noktalama + durakli)
    2) noriko_f33_ja_custom_final.wav (Yeni Japonca cumle, <breath> + <sp> + <sil>)
    3) noriko_f33_tr_native_final.wav (Tam Turkce alfabe + <breath>/<sp>/<sil>, spk=0 Noriko)
    4) noriko_f33_tr_story_final.wav  (o, u, i, g, s, c, l, v Turkce test cumlesi, spk=0 Noriko)
- Cikti paketini (faz3_3_tts_media.tar.gz) dogrudan Google Drive'a yukler (GitHub kotasini 0 byte kullanir).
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
    word_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import SR_MOTOR_TTS, align_rms
from train_noriko_faz3_3_multilingual_tts import (
    PAUSE_TOKENS,
    WB_MARK,
    tr_to_ipa_with_wb,
    ja_to_ipa_with_wb,
    MultilingualMotorTTS,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="work_f33_cpu")
    parser.add_argument("--out-dir", default="out_f33_cpu")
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
    print(f"[DRIVE OK] 3 model indirildi ({time.time()-t0:.1f} sn)", flush=True)

    # 1) Faz 3.3 MultilingualMotorTTS
    ck_tts = torch.load(tts_p, map_location=device, weights_only=False)
    vocab = ck_tts["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id["<unk>"]
    m_mean = np.asarray(ck_tts["m_mean"], dtype=np.float32)  # [30]
    m_std = np.asarray(ck_tts["m_std"], dtype=np.float32)    # [30]
    m_lo = np.asarray(ck_tts["m_lo"], dtype=np.float32)      # [30]
    m_hi = np.asarray(ck_tts["m_hi"], dtype=np.float32)      # [30]
    net_ema = MultilingualMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device).eval()
    net_ema.load_state_dict(ck_tts["model_ema"])
    best_val = float(ck_tts.get("best_val", 0.0))
    ep_saved = int(ck_tts.get("epoch", 0))
    del ck_tts

    # 2) Flow Ep 500 + BigVGAN FT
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
    print(f"[MODELLER OK] Ep {ep_saved} best_val={best_val:.4f} ({time.time()-t0:.1f} sn)", flush=True)

    pause_id_mins = {
        tok2id["<sp>"]: 8,
        tok2id["<sil>"]: 22,
        tok2id["<breath>"]: 15,
    }

    def ipa_to_speech(ipa_tokens, lang_id: int, spk_id: int, tag: str,
                      cfg_tts: float = 1.5, length_scale: float = 1.0, dur_temp: float = 0.65, pause_scale: float = 1.0):
        t_s = time.time()
        ids = np.array([tok2id.get(t, unk_id) for t in ipa_tokens], dtype=np.int64)
        x_t = torch.from_numpy(ids).unsqueeze(0).to(device)
        m100_n, d_list = net_ema.synthesize_motor100(
            x_t, lang_id=lang_id, spk_id=spk_id, pause_id_mins=pause_id_mins,
            steps=24, cfg_scale=cfg_tts, length_scale=length_scale, dur_temp=dur_temp,
            pause_scale=pause_scale, seed=42,
        )
        # DUZELTME: [30, T] ile [30, 1] broadcast!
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

        p_out = extract_f0_voicing_energy_female(wav_out, len(wav_out) // HOP_LENGTH)
        v_m = p_out[:, 2] > 0.5
        f0_med = float(np.median(p_out[v_m, 0])) if v_m.any() else 0.0
        ph_durs = [d for d, t in zip(d_list, ipa_tokens) if t not in PAUSE_TOKENS]
        dur_cv = float(np.std(ph_durs) / (np.mean(ph_durs) + 1e-6)) if ph_durs else 0.0
        print(f"  [OK] {tag}: {len(wav_out)/SR:.2f} sn | F0={f0_med:.1f} Hz | DurCV={dur_cv:.3f} ({time.time()-t_s:.1f} sn)", flush=True)
        return wav_out, f0_med, dur_cv

    # 4 Uctan-Uca TTS Testi
    ja_val_txt = "第1弾のテーマ、コーヒーかお酒かというエピソードを聞いてもらえたかな。今日は運動について話します。第2弾、運動が好きか嫌いか。"
    ja_val_ipa = ["<sil>"] + [t for t in ja_to_ipa_with_wb(ja_val_txt) if t != WB_MARK] + ["<sil>"]
    ja_val_wav, ja_val_f0, ja_val_cv = ipa_to_speech(ja_val_ipa, lang_id=0, spk_id=0, tag="f33_ja_val")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_val_final.wav"), ja_val_wav)

    ja_custom_txt = "こんにちは、のりこです。今日はとてもいい天気ですね。一緒に楽しく話しましょう。"
    ja_custom_ipa = ["<breath>"] + [t for t in ja_to_ipa_with_wb(ja_custom_txt) if t != WB_MARK] + ["<sil>"]
    ja_custom_wav, ja_cust_f0, ja_cust_cv = ipa_to_speech(ja_custom_ipa, lang_id=0, spk_id=0, tag="f33_ja_custom")
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_ja_custom_final.wav"), ja_custom_wav)

    tr1_txt = "Merhaba, ben Noriko. Sana çok güzel bir haber getirdim; bugün hava harika, seninle oturup sıcak bir kahve içmek istiyorum."
    tr1_ipa = ["<breath>"] + [t for t in tr_to_ipa_with_wb(tr1_txt) if t != WB_MARK] + ["<sil>"]
    tr1_wav, tr1_f0, tr1_cv = ipa_to_speech(tr1_ipa, lang_id=1, spk_id=0, tag="f33_tr_native", length_scale=1.02)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_tr_native_final.wav"), tr1_wav)

    tr2_txt = "Yağmur dindikten sonra sahilde yürüyüşe çıktık, rüzgar serin ama gökyüzü tertemizdi."
    tr2_ipa = ["<sil>"] + [t for t in tr_to_ipa_with_wb(tr2_txt) if t != WB_MARK] + ["<sil>"]
    tr2_wav, tr2_f0, tr2_cv = ipa_to_speech(tr2_ipa, lang_id=1, spk_id=0, tag="f33_tr_story", length_scale=1.02)
    write_wav_24k(os.path.join(args.out_dir, "noriko_f33_tr_story_final.wav"), tr2_wav)

    # Whisper-small ASR (CPU'da hizli)
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").eval()

    def transcribe(wav24, lang: str):
        w16 = resample_poly(wav24, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        return w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

    ja_val_hyp = transcribe(ja_val_wav, "ja")
    ja_cust_hyp = transcribe(ja_custom_wav, "ja")
    tr1_hyp = transcribe(tr1_wav, "tr")
    tr2_hyp = transcribe(tr2_wav, "tr")

    summary = {
        "version": "Faz 3.3 CPU Demo (0.00 CU): Cok Dilli (JA+TR) + 3 Durak + FlowDuration + Faktorize Spk",
        "ckpt_epoch": ep_saved,
        "best_val_loss": round(best_val, 4),
        "ja_val_ref": ja_val_txt,
        "ja_val_hyp": ja_val_hyp,
        "ja_val_cer_pct": round(char_error_rate(ja_val_txt, ja_val_hyp) * 100.0, 2),
        "ja_val_buzz93_db": round(compute_buzz93_db(ja_val_wav), 2),
        "ja_val_f0_med_hz": round(ja_val_f0, 1),
        "ja_val_dur_cv": round(ja_val_cv, 3),
        "ja_custom_ref": ja_custom_txt,
        "ja_custom_hyp": ja_cust_hyp,
        "ja_custom_cer_pct": round(char_error_rate(ja_custom_txt, ja_cust_hyp) * 100.0, 2),
        "ja_custom_buzz93_db": round(compute_buzz93_db(ja_custom_wav), 2),
        "ja_custom_f0_med_hz": round(ja_cust_f0, 1),
        "ja_custom_dur_cv": round(ja_cust_cv, 3),
        "tr1_ref": tr1_txt,
        "tr1_hyp": tr1_hyp,
        "tr1_cer_pct": round(char_error_rate(tr1_txt, tr1_hyp) * 100.0, 2),
        "tr1_wer_pct": round(word_error_rate(tr1_txt, tr1_hyp) * 100.0, 2),
        "tr1_buzz93_db": round(compute_buzz93_db(tr1_wav), 2),
        "tr1_f0_med_hz": round(tr1_f0, 1),
        "tr1_dur_cv": round(tr1_cv, 3),
        "tr2_ref": tr2_txt,
        "tr2_hyp": tr2_hyp,
        "tr2_cer_pct": round(char_error_rate(tr2_txt, tr2_hyp) * 100.0, 2),
        "tr2_wer_pct": round(word_error_rate(tr2_txt, tr2_hyp) * 100.0, 2),
        "tr2_buzz93_db": round(compute_buzz93_db(tr2_wav), 2),
        "tr2_f0_med_hz": round(tr2_f0, 1),
        "tr2_dur_cv": round(tr2_cv, 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "faz3_3_multilingual_tts_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    # Dogrudan Google Drive'a yukle (GitHub Actions storage %100 dolu olsa da sorunsuz!)
    bundle_p = os.path.join(args.work_dir, "faz3_3_tts_media.tar.gz")
    with tarfile.open(bundle_p, "w:gz") as tf:
        for fn in sorted(os.listdir(args.out_dir)):
            fp = os.path.join(args.out_dir, fn)
            if os.path.isfile(fp):
                tf.add(fp, arcname=fn)
    gd.upload_file(bundle_p, args.drive_s3, "faz3_3_tts_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/faz3_3_tts_media.tar.gz ({os.path.getsize(bundle_p)/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
