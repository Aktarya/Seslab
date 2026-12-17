#!/usr/bin/env python3
"""
Faz 2 Adim 1 (Tur 2 Cross-Check): Noriko Yeni 400.909 Hz W3 Motorlariyla
Mevcut noriko_w02_opt.speaker Anatomisinin İnce Ayar / Kararlilik Testi.
- Baslangic noktasi: results/noriko_w02_opt.speaker (W02 degil!)
- Motor parametreleri: Yeni 20 saatlik NorikoTensorTract400Hz (noriko_tensortract_v2_1_400hz.pt) @ 400.9090909 Hz
- F0 kilidi YOK (W3 modelinin kendi ogrendigi dogal kadin F0)
- Eski noriko_w02_opt.speaker ASLA ezilmez; sonuc noriko_w02_round2_opt.speaker olarak kaydedilir.
"""
import argparse
import datetime
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import wave
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import soundfile as sf
import torch

optuna.logging.set_verbosity(optuna.logging.WARNING)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from step1_noriko_anatomy_opt import (
    SR,
    VTL_HEADER,
    build_speaker_xml,
    clip_acoustic_loss,
    download_calibration_clips,
    load_wav_24k,
)
from train_noriko_step2_w3_400hz import (
    NorikoTensorTract400Hz,
    compute_400hz_audio_feats,
)

# Mevcut noriko_w02_opt.speaker etrafinda kontrollu ince ayar araligi (+/- %15 geometri)
PARAM_BOUNDS_R2 = {
    "RT": (0.20, 0.55),
    "RL": (0.65, 1.35),
    "RF0": (150.0, 280.0),
    "CL": (0.10, 0.45),
    "palate_x": (0.85, 1.15),
    "palate_z": (0.85, 1.15),
    "palate_h": (0.85, 1.15),
    "palate_angle": (0.88, 1.12),
    "jaw_x": (0.85, 1.15),
    "jaw_h": (0.85, 1.15),
    "teeth_h": (0.85, 1.15),
    "pharynx_depth": (0.85, 1.15),
    "pharynx_y": (0.86, 1.14),
    "larynx_scale": (0.85, 1.15),
    "epiglottis_scale": (0.85, 1.15),
    "tongue_scale": (0.86, 1.14),
    "cavity_scale": (0.86, 1.14),
}


def denorm_r2(u_dict):
    return {k: lo + u_dict[k] * (hi - lo) for k, (lo, hi) in PARAM_BOUNDS_R2.items()}


def norm01_r2(p_dict):
    return {k: float(np.clip((p_dict[k] - lo) / (hi - lo), 0.0, 1.0)) for k, (lo, hi) in PARAM_BOUNDS_R2.items()}


def read_base_glottis_center(base_spk_xml: str) -> dict:
    center = {k: 1.0 for k in PARAM_BOUNDS_R2}
    center.update({"RT": 0.2917, "RL": 0.8302, "RF0": 182.97, "CL": 0.3378})
    root = ET.fromstring(base_spk_xml)
    for gm in root.findall(".//glottis_model"):
        if gm.attrib.get("type") == "Geometric glottis":
            for pm in gm.findall("./static_params/param"):
                nm = pm.attrib.get("name")
                if nm in ("RT", "RL", "RF0", "CL") and "neutral" in pm.attrib:
                    center[nm] = float(pm.attrib["neutral"])
    return center


def prepare_w3_motor_clip(inv_net, ck, device, wav_path: str, out_mot_path: str, max_sec: float):
    y, sr_in = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y[:, 0]
    if sr_in != SR:
        y = librosa.resample(y, orig_sr=sr_in, target_sr=SR)
    target_n = int(max_sec * SR)
    if len(y) > target_n:
        st = (len(y) - target_n) // 2
        y = y[st:st + target_n]
    y = y / (np.max(np.abs(y)) + 1e-6) * 0.92
    trim_wav = out_mot_path.replace(".txt", "_ref.wav")
    sf.write(trim_wav, y, SR, subtype="PCM_16")

    sr_vtl = float(ck["sr_vtl"])
    n_vtl = max(20, int(round(len(y) * sr_vtl / SR)))
    mel_400, rms_400 = compute_400hz_audio_feats(y, n_vtl, sr_vtl)
    log_rms = ((np.log(rms_400.astype(np.float32) + 1e-4) + 4.5) / 2.0)[None, :]
    feat81 = np.concatenate([mel_400.astype(np.float32), log_rms], axis=0)
    tf81 = torch.from_numpy(feat81).unsqueeze(0).to(device)

    m_mean = np.asarray(ck["m_mean"], dtype=np.float32)
    m_std = np.asarray(ck["m_std"], dtype=np.float32)
    lo_30 = np.asarray(ck["lo_30"], dtype=np.float32)
    hi_30 = np.asarray(ck["hi_30"], dtype=np.float32)

    with torch.inference_mode():
        mn = inv_net(tf81).squeeze(0).cpu().numpy()  # (30, T_400)
    mp = np.clip(mn * m_std[:, None] + m_mean[:, None], lo_30[:, None], hi_30[:, None]).T  # (T_400, 30)
    g_mat = mp[:, :11]
    t_mat = mp[:, 11:]

    with open(out_mot_path, "w", encoding="utf-8") as f:
        f.write(VTL_HEADER)
        f.write("Geometric glottis\n")
        f.write(f"{mp.shape[0]}\n")
        for i in range(mp.shape[0]):
            f.write(" ".join(f"{v:.5g}" for v in g_mat[i]) + "\n")
            f.write(" ".join(f"{v:.5g}" for v in t_mat[i]) + "\n")

    med_f0 = float(np.median(g_mat[:, 0][g_mat[:, 1] > 2000.0])) if np.any(g_mat[:, 1] > 2000.0) else float(np.median(g_mat[:, 0]))
    ref_mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, n_mels=100, fmin=0, fmax=12000))
    ref_mfcc = librosa.feature.mfcc(S=ref_mel, n_mfcc=14)[1:]
    return {
        "mot_path": out_mot_path,
        "ref_wav": trim_wav,
        "ref_y": y,
        "ref_mel": ref_mel,
        "ref_mfcc": ref_mfcc,
        "med_f0_hz": med_f0,
        "dur_s": len(y) / SR,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-dataset-folder", default="Projeler/Seslab/datasets/dataset-20h-noriko")
    parser.add_argument("--drive-w3-folder", default="Projeler/Seslab/models/step2-noriko-w3-400hz")
    parser.add_argument("--drive-dst-folder", default="Projeler/Seslab/models/step1-noriko-w02-round2-17p")
    parser.add_argument("--base-speaker", default="/content/Seslab/results/noriko_w02_opt.speaker")
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--fast-clips", type=int, default=8)
    parser.add_argument("--full-clips", type=int, default=16)
    parser.add_argument("--val-clips", type=int, default=4)
    parser.add_argument("--clip-sec", type=float, default=2.5)
    parser.add_argument("--max-minutes", type=float, default=60.0)
    parser.add_argument("--work-dir", default="/content/work_step1_r2")
    parser.add_argument("--out-dir", default="/content/out_step1_noriko_r2")
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    import vocaltractlab_cython as vtl
    from gdrive_sync import GDriveClient

    n_cpu = os.cpu_count() or 4
    n_workers = min(8, max(2, n_cpu))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ADIM 1 TUR-2 CROSS-CHECK (noriko_w02_opt + W3 400.909Hz) | CPU={n_cpu}, workers={n_workers}, dev={device} ===", flush=True)

    if not os.path.isfile(args.base_speaker):
        raise FileNotFoundError(f"Taban speaker dosyasi bulunamadi: {args.base_speaker}")
    with open(args.base_speaker, "r", encoding="utf-8") as f:
        base_spk_xml = f.read()
    base_center_phys = read_base_glottis_center(base_spk_xml)
    print(f"Taban anatomi: {args.base_speaker} | Glottis baslangic: RT={base_center_phys['RT']:.4f}, RL={base_center_phys['RL']:.4f}, RF0={base_center_phys['RF0']:.2f}, CL={base_center_phys['CL']:.4f}", flush=True)

    gd = GDriveClient()
    train_wavs, val_wavs = download_calibration_clips(gd, args.drive_dataset_folder, args.work_dir, args.full_clips, args.val_clips)

    w3_ckpt_p = os.path.join(args.work_dir, "noriko_tensortract_v2_1_400hz.pt")
    gd.download_file(args.drive_w3_folder, "noriko_tensortract_v2_1_400hz.pt", w3_ckpt_p)
    ck = torch.load(w3_ckpt_p, map_location=device, weights_only=False)
    inv_net = NorikoTensorTract400Hz(in_ch=81, hid=320, out_ch=30).to(device)
    inv_net.load_state_dict(ck["state_dict"])
    inv_net.eval()
    sr_vtl = float(ck["sr_vtl"])
    print(f"W3 400Hz motor modeli yuklendi (sr_vtl={sr_vtl:.4f} Hz, step={1000.0/sr_vtl:.5f} ms)", flush=True)

    mot_dir = os.path.join(args.work_dir, "motors_w3")
    os.makedirs(mot_dir, exist_ok=True)
    train_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"trn_{i:02d}.txt"), args.clip_sec) for i, wp in enumerate(train_wavs)]
    val_clips = [prepare_w3_motor_clip(inv_net, ck, device, wp, os.path.join(mot_dir, f"val_{i:02d}.txt"), 6.0 if i == 0 else args.clip_sec) for i, wp in enumerate(val_wavs)]
    del inv_net, ck
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    med_f0_all = float(np.median([c["med_f0_hz"] for c in train_clips]))
    print(f"W3 motorlari hazir ({len(train_clips)} egitim + {len(val_clips)} val, medyan F0={med_f0_all:.1f} Hz, {(time.perf_counter()-t0)/60:.1f} dk)", flush=True)

    pkg_src = os.path.dirname(os.path.abspath(vtl.__file__))
    worker_dirs = []
    worker_locks = [threading.Lock() for _ in range(n_workers)]
    for w in range(n_workers):
        wroot = os.path.join(args.work_dir, f"wpkg_{w}")
        wdest = os.path.join(wroot, "vocaltractlab_cython")
        shutil.copytree(pkg_src, wdest, dirs_exist_ok=True)
        worker_dirs.append((wroot, os.path.join(wdest, "resources", "JD3.speaker")))

    def synth_batch_worker(wid: int, spk_xml_path: str, clips_list: list) -> float:
        wroot, wspk = worker_dirs[wid]
        shutil.copyfile(spk_xml_path, wspk)
        env = dict(os.environ)
        env["PYTHONPATH"] = wroot + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        pairs, tmp_wavs = [], []
        for idx_c, ci in enumerate(clips_list):
            wout = os.path.join(args.work_dir, f"w{wid}_c{idx_c}_{threading.get_ident()}.wav")
            pairs.append((ci["mot_path"], wout))
            tmp_wavs.append(wout)
        py_code = "import vocaltractlab_cython as vtl\n" + "\n".join(f"vtl.motor_file_to_audio_file({json.dumps(m)}, {json.dumps(w)})" for m, w in pairs)
        try:
            r_sub = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True, timeout=240)
            if r_sub.returncode != 0:
                raise RuntimeError(f"VTL synth hata ({r_sub.returncode}): {(r_sub.stderr or r_sub.stdout)[-400:]}")
            return float(np.mean([clip_acoustic_loss(ci, load_wav_24k(w)) for ci, w in zip(clips_list, tmp_wavs)]))
        finally:
            for w in tmp_wavs:
                if os.path.exists(w):
                    os.remove(w)

    def synth_batch_parallel(spk_xml_path: str, clips_list: list) -> float:
        chunks = [[] for _ in range(min(n_workers, len(clips_list)))]
        for idx_c, ci in enumerate(clips_list):
            chunks[idx_c % len(chunks)].append(ci)
        def _run(tup):
            wid, sub = tup
            with worker_locks[wid]:
                return synth_batch_worker(wid, spk_xml_path, sub), len(sub)
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            res = list(ex.map(_run, [(i, ch) for i, ch in enumerate(chunks)]))
        return float(sum(l * n for l, n in res) / sum(n for _, n in res))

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

    # Baslangic olcumu (noriko_w02_opt.speaker + yeni W3 400Hz motorlari)
    base_spk_p = os.path.join(args.work_dir, "base_noriko_w02_opt.speaker")
    build_speaker_xml(base_spk_xml, base_spk_p, base_center_phys)
    base_fast = synth_batch_parallel(base_spk_p, train_clips[:args.fast_clips])
    base_full = synth_batch_parallel(base_spk_p, train_clips)
    base_val = synth_batch_parallel(base_spk_p, val_clips)
    print(f"[BASLANGIC noriko_w02_opt + W3 400Hz] fast8={base_fast:.4f} | full16={base_full:.4f} | val4={base_val:.4f}", flush=True)

    # IPOP-CMA-ES ince ayar aramasi
    x0_u = norm01_r2(base_center_phys)
    sampler = optuna.samplers.CmaEsSampler(x0=x0_u, sigma0=0.14, restart_strategy="ipop", inc_popsize=2, seed=2027)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(x0_u)

    best_fast = base_fast
    best_full = base_full
    best_phys = dict(base_center_phys)
    hist_trials, hist_fast, hist_best = [], [], []
    deadline = t0 + args.max_minutes * 60.0

    def objective(trial):
        nonlocal best_fast, best_full, best_phys
        if time.perf_counter() > deadline:
            study.stop()
            return best_fast
        u = {k: trial.suggest_float(k, 0.0, 1.0) for k in PARAM_BOUNDS_R2}
        p = denorm_r2(u)
        spk_p = os.path.join(args.work_dir, f"trial_{trial.number}.speaker")
        try:
            build_speaker_xml(base_spk_xml, spk_p, p)
            l_fast = synth_batch_parallel(spk_p, train_clips[:args.fast_clips])
            if l_fast < best_fast + 0.06:
                l_full = synth_batch_parallel(spk_p, train_clips)
                if l_full < best_full:
                    best_full = l_full
                    best_phys = dict(p)
                    print(
                        f"  [YENI EN IYI Tur {trial.number:4d}] fast8={l_fast:.4f} | full16={l_full:.4f} "
                        f"(fark={base_full - l_full:+.4f}) | RT={p['RT']:.3f} RL={p['RL']:.3f} RF0={p['RF0']:.1f} "
                        f"phD={p['pharynx_depth']:.3f} cav={p['cavity_scale']:.3f} | {(time.perf_counter()-t0)/60:.1f} dk",
                        flush=True,
                    )
            if l_fast < best_fast:
                best_fast = l_fast
            hist_trials.append(trial.number)
            hist_fast.append(l_fast)
            hist_best.append(best_fast)
            if (trial.number + 1) % 50 == 0:
                print(f"  Ilerleme: {trial.number+1}/{args.n_trials} | best_fast8={best_fast:.4f} | best_full16={best_full:.4f} | {(time.perf_counter()-t0)/60:.1f} dk", flush=True)
            return l_fast
        finally:
            if os.path.exists(spk_p):
                os.remove(spk_p)

    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)

    final_spk_p = os.path.join(args.out_dir, "noriko_w02_round2_opt.speaker")
    build_speaker_xml(base_spk_xml, final_spk_p, best_phys)
    best_val = synth_batch_parallel(final_spk_p, val_clips)
    elapsed_min = (time.perf_counter() - t0) / 60.0

    # Parametre degisim yuzdeleri
    param_deltas_pct = {}
    for k in PARAM_BOUNDS_R2:
        b = base_center_phys[k]
        v = best_phys[k]
        pct = ((v - b) / (abs(b) + 1e-9)) * 100.0
        param_deltas_pct[k] = round(pct, 2)
    max_abs_delta_pct = max(abs(x) for x in param_deltas_pct.values())
    mean_abs_delta_pct = float(np.mean([abs(x) for x in param_deltas_pct.values()]))

    # Dogrulama sesleri
    val0 = val_clips[0]
    shutil.copyfile(val0["ref_wav"], os.path.join(args.out_dir, "noriko_r2_ref_val.wav"))
    synth_single_wav(base_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2_base_w02opt.wav"))
    synth_single_wav(final_spk_p, val0["mot_path"], os.path.join(args.out_dir, "noriko_r2_after_opt.wav"))

    # Grafik
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(hist_trials, hist_fast, ".", alpha=0.22, color="#94a3b8", ms=3, label="Deneme (fast8)")
    axes[0].plot(hist_trials, hist_best, "-", color="#2563eb", lw=2.2, label=f"En Iyi fast8 ({best_fast:.4f})")
    axes[0].axhline(base_fast, color="#ef4444", ls="--", lw=1.4, label=f"Baslangic noriko_w02_opt ({base_fast:.4f})")
    axes[0].set_title(f"Tur 2 Anatomi Kontrolu (W3 400.9Hz) | full16: {base_full:.4f} -> {best_full:.4f}")
    axes[0].set_xlabel("Deneme")
    axes[0].set_ylabel("Akustik Kayip")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    keys = list(PARAM_BOUNDS_R2.keys())
    vals = [param_deltas_pct[k] for k in keys]
    colors = ["#16a34a" if abs(v) < 3.0 else "#f59e0b" if abs(v) < 7.0 else "#dc2626" for v in vals]
    axes[1].barh(keys[::-1], vals[::-1], color=colors[::-1])
    axes[1].axvline(0, color="#334155", lw=1)
    axes[1].set_title(f"17 Parametre Degisim Orani (%) | Ort: {mean_abs_delta_pct:.1f}% | Maks: {max_abs_delta_pct:.1f}%")
    axes[1].set_xlabel("Degisim (%)")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    graf_p = os.path.join(args.out_dir, "step1_noriko_w02_round2_grafik.png")
    plt.savefig(graf_p, dpi=140)
    plt.close(fig)

    summary = {
        "base_speaker": os.path.basename(args.base_speaker),
        "motor_model": "noriko_tensortract_v2_1_400hz.pt",
        "sr_vtl": sr_vtl,
        "trials_completed": len(hist_trials),
        "elapsed_min": round(elapsed_min, 1),
        "base_fast8": round(base_fast, 4),
        "best_fast8": round(best_fast, 4),
        "base_full16": round(base_full, 4),
        "best_full16": round(best_full, 4),
        "improvement_full16": round(base_full - best_full, 4),
        "base_val4": round(base_val, 4),
        "best_val4": round(best_val, 4),
        "improvement_val4": round(base_val - best_val, 4),
        "mean_abs_param_delta_pct": round(mean_abs_delta_pct, 2),
        "max_abs_param_delta_pct": round(max_abs_delta_pct, 2),
        "param_deltas_pct": param_deltas_pct,
        "best_params": {k: round(v, 4) for k, v in best_phys.items()},
        "timestamp": (datetime.datetime.utcnow() + datetime.timedelta(hours=3)).strftime("%H:%M:%S (TR)"),
    }
    sum_p = os.path.join(args.out_dir, "step1_noriko_w02_round2_anatomy.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    gd.upload_file(final_spk_p, args.drive_dst_folder)
    gd.upload_file(sum_p, args.drive_dst_folder)
    gd.upload_file(graf_p, args.drive_dst_folder)
    print("\n=== ADIM 1 TUR-2 CROSS-CHECK OZET ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
