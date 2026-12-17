#!/usr/bin/env python3
"""
Faz 2 Adim 1 (Tur 2-B Klasik 17-Parametre Ortak Yontem):
- Ilk noriko_w02_opt.speaker'i urettigimiz klasik 17-parametre ortak IPOP-CMA-ES + klasik akustik kayip
  (0.35 Mel100 + 0.25 Shape + 0.25 MFCC + 0.15 HighMel) yontemi,
- AMA baslangic noktasi: results/noriko_w02_opt.speaker
- VE motorlar: Yeni 20 saatlik NorikoTensorTract400Hz (400.9090909 Hz)
- Baslangic ve bitiste WavLM-SV konusmaci kimligi de olculur (Parcali A->B1->B2->C ile elma-elma kiyas icin).
- Eski noriko_w02_opt.speaker ASLA ezilmez; sonuc noriko_w02_r2_classic_opt.speaker olarak kaydedilir.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

optuna.logging.set_verbosity(optuna.logging.WARNING)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from step1_noriko_round2_w3_opt import (
    ALL_17_KEYS,
    MEL_BASIS_100,
    PARAM_BOUNDS_R2,
    SR,
    WavLMSpeakerVerifier,
    build_speaker_xml,
    denorm_keys,
    download_calibration_clips,
    load_wav_24k,
    norm01_keys,
    prepare_w3_motor_clip,
    read_base_glottis_center,
)
from train_noriko_step2_w3_400hz import NorikoTensorTract400Hz


def classic_acoustic_loss(clip_info: dict, syn_y: np.ndarray) -> float:
    L = min(len(clip_info["ref_y"]), len(syn_y))
    if L < 2048:
        return 999.0
    sy = syn_y[:L]
    mx = float(np.max(np.abs(sy)))
    if mx < 1e-5 or not np.isfinite(mx):
        return 999.0
    sy = sy / mx * 0.92
    S_pow = (np.abs(librosa.stft(sy, n_fft=1024, hop_length=256, window="hann")) ** 2) + 1e-10
    sm = librosa.power_to_db(MEL_BASIS_100 @ S_pow, ref=1.0)
    rm = clip_info["ref_bundle"]["mel_db"]
    T = min(rm.shape[1], sm.shape[1])
    rm_t, sm_t = rm[:, :T], sm[:, :T]
    mel_l1 = float(np.mean(np.abs(rm_t - sm_t)))
    rm_shape = rm_t - np.mean(rm_t, axis=0, keepdims=True)
    sm_shape = sm_t - np.mean(sm_t, axis=0, keepdims=True)
    shape_l1 = float(np.mean(np.abs(rm_shape - sm_shape)))
    s_mfcc = librosa.feature.mfcc(S=sm_t, n_mfcc=14)[1:]
    mfcc_l1 = float(np.mean(np.abs(clip_info["ref_bundle"]["mfcc"][:, :T] - s_mfcc)))
    hi_l1 = float(np.mean(np.abs(rm_t[60:, :] - sm_t[60:, :])))
    return 0.35 * mel_l1 + 0.25 * shape_l1 + 0.25 * mfcc_l1 + 0.15 * hi_l1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-dataset-folder", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-w3-folder", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-dst-folder", default="Projeler/Seslab/models/step1-noriko-w02-r2-classic")
    parser.add_argument("--base-speaker", default="/content/Seslab/results/noriko_w02_opt.speaker")
    parser.add_argument("--n-trials", type=int, default=800)
    parser.add_argument("--fast-clips", type=int, default=8)
    parser.add_argument("--full-clips", type=int, default=16)
    parser.add_argument("--val-clips", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=2.5)
    parser.add_argument("--max-minutes", type=float, default=65.0)
    parser.add_argument("--work-dir", default="/content/work_step1_r2c")
    parser.add_argument("--out-dir", default="/content/out_step1_r2c")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    import vocaltractlab_cython as vtl
    from gdrive_sync import GDriveClient

    n_cpu = os.cpu_count() or 4
    n_workers = min(8, max(2, n_cpu))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ADIM 1 TUR-2 KLASIK 17p (noriko_w02_opt + W3 400.909Hz) | CPU={n_cpu}, workers={n_workers}, dev={device} ===", flush=True)

    with open(args.base_speaker, "r", encoding="utf-8") as f:
        base_spk_xml = f.read()
    base_center = read_base_glottis_center(base_spk_xml)
    print(f"Taban: {os.path.basename(args.base_speaker)} | RT={base_center['RT']:.4f}, RL={base_center['RL']:.4f}, RF0={base_center['RF0']:.2f}, CL={base_center['CL']:.4f}", flush=True)

    gd = GDriveClient()
    train_wavs, val_wavs = download_calibration_clips(gd, args.drive_dataset_folder, args.work_dir, args.full_clips, args.val_clips)

    w3_ckpt_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3_folder, "noriko_tensortract_v2_1_400hz.pt", w3_ckpt_p)
    ck = torch.load(w3_ckpt_p, map_location=device, weights_only=False)
    inv_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device)
    inv_net.load_state_dict(ck["state_dict"])
    inv_net.eval()
    sr_vtl = float(ck["sr_vtl"])

    mot_dir = os.path.join(args.work_dir, "motors_w3")
    os.makedirs(mot_dir, exist_ok=True)
    train_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"trn_{i:02d}.txt"), args.clip_sec) for i, wp in enumerate(train_wavs)]
    val_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"val_{i:02d}.txt"), 6.0 if i == 0 else args.clip_sec) for i, wp in enumerate(val_wavs)]
    del inv_net, ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sv_model = WavLMSpeakerVerifier(device)
    ref_trn_embs = sv_model.embed_batch_24k([c["ref_y"] for c in train_clips])
    ref_val_embs = sv_model.embed_batch_24k([c["ref_y"] for c in val_clips])
    for i, c in enumerate(train_clips):
        c["ref_sv_emb"] = ref_trn_embs[i]
    for i, c in enumerate(val_clips):
        c["ref_sv_emb"] = ref_val_embs[i]

    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_dirs = []
    worker_locks = [threading.Lock() for _ in range(n_workers)]
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        worker_dirs.append((wroot, os.path.join(wdest, "resources", "JD3.speaker")))

    def synth_wavs_parallel(spk_xml_path: str, clips_list: list) -> list:
        chunks = [[] for _ in range(min(n_workers, len(clips_list)))]
        for idx_c, ci in enumerate(clips_list):
            chunks[idx_c % len(chunks)].append((idx_c, ci))

        def _run(tup):
            wid, sub = tup
            with worker_locks[wid]:
                wroot, wspk = worker_dirs[wid]
                shutil.copyfile(spk_xml_path, wspk)
                env = dict(os.environ)
                env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                pairs, tmp_wavs = [], []
                for idx_c, ci in sub:
                    wout = os.path.join(args.work_dir, f"w{wid}_c{idx_c}_{threading.get_ident()}.wav")
                    pairs.append((ci["mot_path"], wout))
                    tmp_wavs.append((idx_c, wout))
                py_code = "import vocaltractlab_cython as vtl\n" + "\n".join(
                    f"vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})" for m, w in pairs
                )
                try:
                    r_sub = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, timeout=240)
                    if r_sub.returncode != 0:
                        raise RuntimeError(f"VTL synth hata ({r_sub.returncode}): {(r_sub.stderr or r_sub.stdout)[-400:]}")
                    return [(idx_c, load_wav_24k(w)) for idx_c, w in tmp_wavs]
                finally:
                    for _, w in tmp_wavs:
                        if os.path.exists(w):
                            os.remove(w)

        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            nested = list(ex.map(_run, [(i, ch) for i, ch in enumerate(chunks)]))
        out = [None] * len(clips_list)
        for grp in nested:
            for idx_c, y24 in grp:
                out[idx_c] = y24
        return out

    def eval_classic(spk_xml_path: str, clips_list: list, with_sv: bool = False):
        wavs = synth_wavs_parallel(spk_xml_path, clips_list)
        loss = float(np.mean([classic_acoustic_loss(ci, sy) for ci, sy in zip(clips_list, wavs)]))
        if not with_sv:
            return loss, None
        norm_wavs = []
        for ci, sy in zip(clips_list, wavs):
            L = min(len(ci["ref_y"]), len(sy))
            s_cut = sy[:L] if L >= 2048 else np.zeros_like(ci["ref_y"])
            mx = float(np.max(np.abs(s_cut)) + 1e-6)
            norm_wavs.append((s_cut / mx * 0.92).astype(np.float32))
        syn_embs = sv_model.embed_batch_24k(norm_wavs)
        ref_embs = torch.stack([ci["ref_sv_emb"] for ci in clips_list], dim=0)
        sv_cos = float(F.cosine_similarity(syn_embs, ref_embs, dim=-1).mean().item())
        return loss, sv_cos

    def synth_single_wav(spk_xml_path: str, mot_path: str, out_wav24_path: str):
        wroot, wspk = worker_dirs[0]
        with worker_locks[0]:
            shutil.copyfile(spk_xml_path, wspk)
            env = dict(os.environ)
            env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            tmp44 = out_wav24_path.replace(".wav", "_44k.wav")
            py_code = f"import vocaltractlab_cython as vtl\nvtl.motor_file_to_audio_file({json.dumps(mot_path)}, {json.dumps(tmp44)})\n"
            subprocess.run([sys.executable, "-c", py_code], env=env, check=True, timeout=180)
            y24 = load_wav_24k(tmp44)
            y24 = y24 / (np.max(np.abs(y24)) + 1e-6) * 0.92
            sf.write(out_wav24_path, y24, SR, subtype="PCM_16")
            if os.path.exists(tmp44):
                os.remove(tmp44)

    base_spk_p = os.path.join(args.work_dir, "base_noriko_w02_opt.speaker")
    build_speaker_xml(base_spk_xml, base_spk_p, base_center)
    base_fast, _ = eval_classic(base_spk_p, train_clips[:args.fast_clips], with_sv=False)
    base_full, base_full_sv = eval_classic(base_spk_p, train_clips, with_sv=True)
    base_val, base_val_sv = eval_classic(base_spk_p, val_clips, with_sv=True)
    print(f"[BASLANGIC KLASIK] fast8={base_fast:.4f} | full16={base_full:.4f} (SV={base_full_sv:.4f}) | val4={base_val:.4f} (SV={base_val_sv:.4f})", flush=True)

    x0_u = norm01_keys(base_center, ALL_17_KEYS)
    sampler = optuna.samplers.CmaEsSampler(x0=x0_u, sigma0=0.14, restart_strategy="ipop", inc_popsize=2, seed=2027)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(x0_u)

    best_fast = base_fast
    best_full = base_full
    best_phys = dict(base_center)
    hist_trials, hist_fast, hist_best = [], [], []
    deadline = t0 + args.max_minutes * 60.0

    def objective(trial):
        nonlocal best_fast, best_full, best_phys
        if time.perf_counter() > deadline:
            study.stop()
            return best_fast
        u = {k: trial.suggest_float(k, 0.0, 1.0) for k in ALL_17_KEYS}
        p = denorm_keys(u, ALL_17_KEYS)
        spk_p = os.path.join(args.work_dir, f"trial_{trial.number}.speaker")
        try:
            build_speaker_xml(base_spk_xml, spk_p, p)
            lf, _ = eval_classic(spk_p, train_clips[:args.fast_clips], with_sv=False)
            # Sadece gercekten yeni en iyi fast8 bulundugunda full16 sentezle (3x hizli!)
            if lf < best_fast:
                best_fast = lf
                lfull, _ = eval_classic(spk_p, train_clips, with_sv=False)
                if lfull < best_full:
                    best_full = lfull
                    best_phys = dict(p)
                    print(
                        f"  [KLASIK EN IYI #{trial.number:3d}] fast8={lf:.4f} | full16={lfull:.4f} "
                        f"(fark={base_full - lfull:+.4f}) | {(time.perf_counter()-t0)/60:.1f} dk",
                        flush=True,
                    )
            hist_trials.append(trial.number)
            hist_fast.append(lf)
            hist_best.append(best_fast)
            if (trial.number + 1) % 50 == 0:
                print(f"  Klasik {trial.number+1}/{args.n_trials} | best_fast={best_fast:.4f} | best_full={best_full:.4f} | {(time.perf_counter()-t0)/60:.1f} dk", flush=True)
            return lf
        finally:
            if os.path.exists(spk_p):
                os.remove(spk_p)

    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    final_spk_p = os.path.join(args.out_dir, "noriko_w02_r2_classic_opt.speaker")
    build_speaker_xml(base_spk_xml, final_spk_p, best_phys)
    final_full, final_full_sv = eval_classic(final_spk_p, train_clips, with_sv=True)
    final_val, final_val_sv = eval_classic(final_spk_p, val_clips, with_sv=True)
    elapsed_min = (time.perf_counter() - t0) / 60.0

    param_deltas_pct = {k: round(((best_phys[k] - base_center[k]) / (abs(base_center[k]) + 1e-9)) * 100.0, 2) for k in ALL_17_KEYS}
    max_abs = max(abs(x) for x in param_deltas_pct.values())
    mean_abs = float(np.mean([abs(x) for x in param_deltas_pct.values()]))

    val0 = val_clips[0]
    shutil.copyfile(val0["ref_wav"], os.path.join(args.out_dir, "noriko_r2c_ref_val.wav"))
    synth_single_wav(base_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2c_base_w02opt.wav"))
    synth_single_wav(final_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2c_after_opt.wav"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(hist_trials, hist_fast, ".", alpha=0.22, color="#94a3b8", ms=3, label="Deneme (fast8)")
    axes[0].plot(hist_trials, hist_best, "-", color="#2563eb", lw=2.2, label=f"En Iyi fast8 ({best_fast:.4f})")
    axes[0].axhline(base_fast, color="#ef4444", ls="--", lw=1.4, label=f"Baslangic ({base_fast:.4f})")
    axes[0].set_title(f"Tur 2 Klasik 17p | full16: {base_full:.3f}->{final_full:.3f} | valSV: {base_val_sv:.3f}->{final_val_sv:.3f}")
    axes[0].set_xlabel("Deneme")
    axes[0].set_ylabel("Klasik Akustik Kayip")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    vals = [param_deltas_pct[k] for k in ALL_17_KEYS]
    colors = ["#16a34a" if abs(v) < 3.0 else "#f59e0b" if abs(v) < 7.0 else "#dc2626" for v in vals]
    axes[1].barh(ALL_17_KEYS[::-1], vals[::-1], color=colors[::-1])
    axes[1].axvline(0, color="#334155", lw=1)
    axes[1].set_title(f"17 Parametre Degisimi (%) | Ort: {mean_abs:.1f}% | Maks: {max_abs:.1f}%")
    axes[1].set_xlabel("Degisim (%)")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    graf_p = os.path.join(args.out_dir, "step1_noriko_r2_classic_grafik.png")
    plt.savefig(graf_p, dpi=140)
    plt.close(fig)

    summary = {
        "method": "classic_17p_joint",
        "base_speaker": os.path.basename(args.base_speaker),
        "motor_model": "noriko_tensortract_v2_1_400hz.pt",
        "sr_vtl": sr_vtl,
        "trials_completed": len(hist_trials),
        "elapsed_min": round(elapsed_min, 1),
        "base_full16": round(base_full, 4),
        "final_full16": round(final_full, 4),
        "improvement_full16": round(base_full - final_full, 4),
        "base_val4": round(base_val, 4),
        "final_val4": round(final_val, 4),
        "improvement_val4": round(base_val - final_val, 4),
        "base_full_sv": round(base_full_sv, 4),
        "final_full_sv": round(final_full_sv, 4),
        "base_val_sv": round(base_val_sv, 4),
        "final_val_sv": round(final_val_sv, 4),
        "mean_abs_param_delta_pct": round(mean_abs, 2),
        "max_abs_param_delta_pct": round(max_abs, 2),
        "param_deltas_pct": param_deltas_pct,
        "best_params": {k: round(v, 4) for k, v in best_phys.items()},
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step1_noriko_r2_classic_anatomy.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    gd.upload_file(final_spk_p, args.drive_dst_folder)
    gd.upload_file(sum_p, args.drive_dst_folder)
    gd.upload_file(graf_p, args.drive_dst_folder)
    print("\n=== ADIM 1 TUR-2 KLASIK 17p OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
