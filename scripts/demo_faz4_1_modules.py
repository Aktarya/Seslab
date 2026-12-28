#!/usr/bin/env python3
"""
Seslab Faz 4.1 v2 — Sifir Egitimli Tak-Cikar Parametre Degistirici Moduller Demo & Olcumu
(Temiz baslangic/bitis durak siniri + <sil>/<sp> sessizlik kapisi + OOD-guvenli dozaj).
"""

import os
import sys
import json
import time
import tarfile
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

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
    word_error_rate,
    synth_vtl_400hz,
)
from train_noriko_step3_tts_motor import SR_MOTOR_TTS, align_rms
from train_noriko_faz3_4_tts import Faz34MultilingualMotorTTS, norm_rate
from f34_prosody_g2p import (
    PAUSE_TOKENS,
    tr_text_to_f34_with_wb,
    ja_text_to_f34_with_wb,
    f34_items_to_arrays,
)
from f4_style_modules import MODULE_REGISTRY, resolve_vtl_param_indices


@torch.inference_mode()
def synthesize_motor100_clean_pauses(
    tts: Faz34MultilingualMotorTTS,
    x_ids: torch.Tensor, we_ids: torch.Tensor, long_ids: torch.Tensor,
    acc_ids: torch.Tensor, tone_ids: torch.Tensor,
    lang_id: int, spk_id: int, speaking_rate: float,
    tok2id: dict, steps: int = 24, cfg_scale: float = 1.5,
    length_scale: float = 1.0, dur_temp: float = 0.55, pause_scale: float = 1.0, seed: int = 42,
):
    """
    Faz 3.4 TTS sentezinin baslangic/bitis ve ic duraklarini sinirli/temiz tutan
    cikarim sarmalayicisi (baslangic beklemesini 0.08 sn ile sinirlar).
    """
    device = x_ids.device
    L = x_ids.shape[1]
    x_lens = torch.tensor([L], device=device, dtype=torch.long)
    l_t = torch.tensor([lang_id], device=device, dtype=torch.long)
    s_t = torch.tensor([spk_id], device=device, dtype=torch.long)
    r_t = torch.tensor([norm_rate(speaking_rate)], device=device, dtype=torch.float32)

    h_text, mu_x, x_mask, spk_e, rate_e = tts.encode_text(
        x_ids, we_ids, long_ids, acc_ids, tone_ids, x_lens, l_t, s_t, r_t
    )
    h_dur = (h_text + rate_e.unsqueeze(2)) * x_mask.unsqueeze(1)
    log_dur = tts.dur_pred.sample(h_dur, x_mask.unsqueeze(1), steps=8, temp=dur_temp, seed=seed)
    raw_dur = (torch.exp(torch.clamp(log_dur, 0.0, 5.2)) - 1.0) * length_scale

    sp_id = tok2id.get("<sp>", -1)
    sil_id = tok2id.get("<sil>", -1)
    br_id = tok2id.get("<breath>", -1)
    pause_ids = {sp_id, sil_id, br_id}

    d_list = []
    ids_list = x_ids[0].tolist()
    for idx, tid in enumerate(ids_list):
        d_val = float(raw_dur[0, idx].item())
        if idx == 0 and tid in pause_ids:
            # Baslangic boslugunu kesinlikle 0.06 - 0.10 sn bandinda tut!
            d_val = float(np.clip(d_val, 6.0, 10.0))
        elif idx == L - 1 and tid in pause_ids:
            # Bitis boslugunu 0.12 - 0.18 sn bandinda tut
            d_val = float(np.clip(d_val, 12.0, 18.0))
        elif tid == sp_id:
            d_val = float(np.clip(d_val * pause_scale, 8.0, 22.0))
        elif tid == sil_id:
            d_val = float(np.clip(d_val * pause_scale, 20.0, 42.0))
        elif tid == br_id:
            d_val = float(np.clip(d_val * pause_scale, 14.0, 32.0))
        d_list.append(max(1, int(round(d_val))))

    T = sum(d_list)
    idx_map = []
    for l_i, d_i in enumerate(d_list):
        idx_map.extend([l_i] * d_i)
    idx_t = torch.tensor(idx_map, device=device, dtype=torch.long)
    mu_y = mu_x[:, :, idx_t]
    h_cond = h_text[:, :, idx_t]
    y_mask = torch.ones((1, 1, T), device=device)

    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, 30, T), device=device, generator=gen)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    z_mu = torch.zeros_like(mu_y)
    z_h = torch.zeros_like(h_cond)

    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        tm = 0.5 * (t0 + t1)
        t0_b = torch.full((1,), float(t0), device=device)
        tm_b = torch.full((1,), float(tm), device=device)

        vc0 = tts.decode_vel(x, t0_b, mu_y, h_cond, spk_e, rate_e, y_mask)
        if cfg_scale > 1.0:
            vu0 = tts.decode_vel(x, t0_b, z_mu, z_h, spk_e, rate_e, y_mask)
            v0 = vu0 + cfg_scale * (vc0 - vu0)
        else:
            v0 = vc0
        xm = x + 0.5 * dt * v0

        vcm = tts.decode_vel(xm, tm_b, mu_y, h_cond, spk_e, rate_e, y_mask)
        if cfg_scale > 1.0:
            vum = tts.decode_vel(xm, tm_b, z_mu, z_h, spk_e, rate_e, y_mask)
            vm = vum + cfg_scale * (vcm - vum)
        else:
            vm = vcm
        x = x + dt * vm

    return x.squeeze(0).cpu().numpy(), d_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/content/f41_demo")
    parser.add_argument("--out-dir", default="/content/f41_demo_out")
    parser.add_argument("--bigvgan-dir", default="/content/BigVGAN")
    parser.add_argument("--speaker", default="/content/Seslab/results/noriko_w02_r2_classic_opt.speaker")
    parser.add_argument("--drive-s3", default="Projeler/Seslab/models/step3-noriko-20h-flow-bigvgan")
    parser.add_argument("--f34-ckpt", default="noriko_tts_f34_ja_tr_female.pt")
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== SESLAB FAZ 4.1 v2 MODUL DEMO | Cihaz: {gpu_name} ===", flush=True)

    import vocaltractlab_cython as vtl
    pidx = resolve_vtl_param_indices(vtl)
    print(f"VTL Param Indeksleri: {pidx}", flush=True)

    gd = GDriveClient()
    f34_p = os.path.join(args.work_dir, args.f34_ckpt)
    flow_p = os.path.join(args.work_dir, "noriko_flow_v23_ep500.pt")
    bv_p = os.path.join(args.work_dir, "noriko_bigvgan_v2_ft_dalgazarf.pt")

    gd.download_file(args.drive_s3, args.f34_ckpt, f34_p)
    gd.download_file(args.drive_s3, "noriko_flow_v23_ep500.pt", flow_p)
    gd.download_file(args.drive_s3, "noriko_bigvgan_v2_ft_dalgazarf.pt", bv_p)

    ck_f34 = torch.load(f34_p, map_location=device, weights_only=False)
    vocab = ck_f34["vocab"]
    tok2id = {t: i for i, t in enumerate(vocab)}
    unk_id = tok2id.get("<unk>", 1)
    m_mean = np.asarray(ck_f34["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck_f34["m_std"], dtype=np.float32)
    m_lo = np.asarray(ck_f34["m_lo"], dtype=np.float32)
    m_hi = np.asarray(ck_f34["m_hi"], dtype=np.float32)

    tts = Faz34MultilingualMotorTTS(vocab_size=len(vocab), n_langs=2, n_spks=2).to(device).eval()
    tts.load_state_dict({k: v.to(device) for k, v in ck_f34["model_ema"].items()})
    del ck_f34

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

    def synth_with_module(base_arrs, lang_id: int, spk_id: int, mod_name: str, tag: str):
        mod = MODULE_REGISTRY[mod_name]
        pre = mod.pre_tts(*base_arrs, base_rate=14.5)
        ids = np.array([tok2id.get(t, unk_id) for t in pre.ipa_l], dtype=np.int64)

        m100_n, d_list = synthesize_motor100_clean_pauses(
            tts,
            torch.from_numpy(ids).unsqueeze(0).to(device),
            torch.from_numpy(pre.we_a).unsqueeze(0).to(device),
            torch.from_numpy(pre.lg_a).unsqueeze(0).to(device),
            torch.from_numpy(pre.ac_a).unsqueeze(0).to(device),
            torch.from_numpy(pre.tn_a).unsqueeze(0).to(device),
            lang_id=lang_id, spk_id=spk_id, speaking_rate=pre.speaking_rate,
            tok2id=tok2id, steps=24, cfg_scale=1.5,
            length_scale=pre.length_scale, dur_temp=pre.dur_temp,
            pause_scale=pre.pause_scale, seed=42,
        )
        m100_raw = np.clip(m100_n * m_std[:, None] + m_mean[:, None], m_lo[:, None], m_hi[:, None])
        m100 = mod.post_tts_motor(m100_raw, d_list, pre.ipa_l, pidx, m_mean, m_std, m_lo, m_hi)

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
                flow_net, torch.from_numpy(cond).unsqueeze(0).to(device),
                steps=16, cfg_scale=1.25, sway_coef=-0.5, seed=42
            )
            pred_m = pred_n * f_real_std + f_real_mean
            wav_out = bigvgan_model(pred_m).squeeze().float().cpu().numpy()

        p_out = extract_f0_voicing_energy_female(wav_out, len(wav_out) // HOP_LENGTH)
        v_m = p_out[:, 2] > 0.5
        f0_vals = p_out[v_m, 0] if v_m.any() else np.array([0.0])
        f0_med = float(np.median(f0_vals))
        f0_std = float(np.std(f0_vals))
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(wav_out ** 2)) + 1e-8))
        ph_durs = [d for d, t in zip(d_list, pre.ipa_l) if t not in PAUSE_TOKENS]
        meas_rate = float(len(ph_durs) / max(sum(ph_durs) / SR_MOTOR_TTS, 0.1)) if ph_durs else 0.0
        dur_s = round(len(wav_out) / float(SR), 2)
        lead_s = round(d_list[0] / float(SR_MOTOR_TTS), 2) if d_list else 0.0
        return wav_out, m100, f0_med, f0_std, rms_db, meas_rate, dur_s, lead_s

    tr_txt = "Bugün önemli bir konuyu konuşacağız. Önce derin bir nefes al, sonra dikkatlice dinle; her şey düşündüğünden çok daha basit."
    ja_txt = "こんにちは、のりこです。今日はとても大切な話をします。ゆっくり聞いてくださいね。"

    # Temiz kisa giris: <sp> (0.06 - 0.10 sn sinirli)
    tr_arrs = f34_items_to_arrays(tr_text_to_f34_with_wb(tr_txt), lead_tok="<sp>", trail_tok="<sil>")
    ja_arrs = f34_items_to_arrays(ja_text_to_f34_with_wb(ja_txt), lead_tok="<sp>", trail_tok="<sil>")

    mod_order = ["neutral", "didactic", "cheerful", "calm_sad"]
    cases = [
        ("tr", 1, 0, tr_txt, tr_arrs),
        ("ja", 0, 0, ja_txt, ja_arrs),
    ]

    synthesized = []
    tr_motors = {}
    for lang, lang_id, spk_id, txt, arrs in cases:
        for mod_name in mod_order:
            fn = f"f41v2_{lang}_{mod_name}.wav"
            print(f"Sentezleniyor: {fn} ...", flush=True)
            wav, m100, f0_med, f0_std, rms_db, mr, dur_s, lead_s = synth_with_module(
                arrs, lang_id, spk_id, mod_name, f"f41v2_{lang}_{mod_name}"
            )
            write_wav_24k(os.path.join(args.out_dir, fn), wav)
            synthesized.append((fn, lang, mod_name, txt, wav, f0_med, f0_std, rms_db, mr, dur_s, lead_s))
            if lang == "tr":
                tr_motors[mod_name] = m100

    tts.cpu(); flow_net.cpu(); bigvgan_model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    w_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
    w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium").to(device).eval()

    results = {}
    for fn, lang, mod_name, ref_txt, wav, f0_med, f0_std, rms_db, mr, dur_s, lead_s in synthesized:
        w16 = resample_poly(wav, 2, 3).astype(np.float32)
        inp = w_proc(w16, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = w_mod.generate(inp, language=lang, task="transcribe", max_new_tokens=160)
        hyp = w_proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        results[fn] = {
            "lang": lang,
            "module": mod_name,
            "dur_s": dur_s,
            "lead_s": lead_s,
            "measured_rate": round(mr, 2),
            "f0_med_hz": round(f0_med, 1),
            "f0_std_hz": round(f0_std, 1),
            "rms_db": round(rms_db, 2),
            "buzz93_db": round(compute_buzz93_db(wav), 2),
            "cer_pct": round(char_error_rate(ref_txt, hyp) * 100.0, 2),
            "wer_pct": round(word_error_rate(ref_txt, hyp) * 100.0, 2) if lang == "tr" else None,
            "hyp": hyp,
        }

    colors = {"neutral": "#475569", "didactic": "#2563eb", "cheerful": "#ea580c", "calm_sad": "#7c3aed"}
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6))

    ax = axes[0, 0]
    f0_i = pidx.get("f0", 0)
    xb_i = pidx.get("xb", 2)
    for m_nm in mod_order:
        m = tr_motors[m_nm]
        t_ax = np.arange(m.shape[1]) / float(SR_MOTOR_TTS)
        ax.plot(t_ax, m[f0_i], label=m_nm, color=colors[m_nm], lw=1.4, alpha=0.88)
    ax.set_title("Faz 4.1 v2 — TR Motor F0 Yorungeleri (Hz)")
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("F0 (Hz)"); ax.legend(); ax.grid(alpha=0.28)

    ax = axes[0, 1]
    for m_nm in mod_order:
        m = tr_motors[m_nm]
        t_ax = np.arange(m.shape[1]) / float(SR_MOTOR_TTS)
        ax.plot(t_ax, m[xb_i], label=f"{m_nm} (xb)", color=colors[m_nm], lw=1.3, alpha=0.88)
    ax.set_title("Faz 4.1 v2 — TR Glottis Acikligi (xb, OOD-Guvenli)")
    ax.set_xlabel("Zaman (sn)"); ax.set_ylabel("xb"); ax.legend(); ax.grid(alpha=0.28)

    ax = axes[1, 0]
    x_pos = np.arange(len(mod_order))
    tr_f0 = [results[f"f41v2_tr_{m}.wav"]["f0_med_hz"] for m in mod_order]
    ja_f0 = [results[f"f41v2_ja_{m}.wav"]["f0_med_hz"] for m in mod_order]
    tr_std = [results[f"f41v2_tr_{m}.wav"]["f0_std_hz"] for m in mod_order]
    ja_std = [results[f"f41v2_ja_{m}.wav"]["f0_std_hz"] for m in mod_order]
    ax.bar(x_pos - 0.18, tr_f0, width=0.34, yerr=tr_std, capsize=4, label="TR (Noriko)", color="#2563eb", alpha=0.85)
    ax.bar(x_pos + 0.18, ja_f0, width=0.34, yerr=ja_std, capsize=4, label="JA (Noriko)", color="#16a34a", alpha=0.85)
    ax.set_xticks(x_pos); ax.set_xticklabels(mod_order)
    ax.set_title("Cikti F0 Medyan ± Std (Hz)")
    ax.set_ylabel("F0 (Hz)"); ax.legend(); ax.grid(axis="y", alpha=0.28)

    ax = axes[1, 1]
    tr_bz = [results[f"f41v2_tr_{m}.wav"]["buzz93_db"] for m in mod_order]
    ja_bz = [results[f"f41v2_ja_{m}.wav"]["buzz93_db"] for m in mod_order]
    ax.bar(x_pos - 0.18, tr_bz, width=0.34, label="TR Buzz93 (dB)", color="#dc2626", alpha=0.82)
    ax.bar(x_pos + 0.18, ja_bz, width=0.34, label="JA Buzz93 (dB)", color="#0d9488", alpha=0.82)
    ax.axhline(0.0, color="black", lw=0.8, ls="--")
    ax.set_xticks(x_pos); ax.set_xticklabels(mod_order)
    ax.set_title("Buzz93 Temizlik (dB — Dusuk/Negatif = Temiz)")
    ax.set_ylabel("Buzz93 (dB)"); ax.legend(); ax.grid(axis="y", alpha=0.28)

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "faz4_1_v2_modules_grafik.png"), dpi=140)
    plt.close(fig)

    summary = {
        "version": "Faz 4.1 v2: Temiz Baslangic/Sessizlik Kapisi + OOD-Guvenli Stil Modulleri (Faz 3.4)",
        "gpu": gpu_name,
        "param_indices": pidx,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "tests": results,
    }
    sum_p = os.path.join(args.out_dir, "faz4_1_v2_modules_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    tar_p = os.path.join(args.work_dir, "faz4_1_v2_modules_demo_media.tar.gz")
    with tarfile.open(tar_p, "w:gz") as tf:
        for fn in sorted(os.listdir(args.out_dir)):
            tf.add(os.path.join(args.out_dir, fn), arcname=fn)
    gd.upload_file(tar_p, args.drive_s3, "faz4_1_v2_modules_demo_media.tar.gz")
    print(f"[DRIVE MEDYA OK] {args.drive_s3}/faz4_1_v2_modules_demo_media.tar.gz", flush=True)


if __name__ == "__main__":
    main()
