#!/usr/bin/env python3
"""
Seslab Faz 4.1 v2 — Tak-Cikar (Plug-in) Parametre Degistirici Moduller
(Pre-TTS Prozodi/Ritim Katmani + Post-TTS 30'luk Fiziksel Motor Katmani
 + Temiz Sessizlik Kapisi & FlowMelNet OOD-Guvenli Kalibrasyon).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from scipy.ndimage import gaussian_filter1d

PAUSE_TOKENS = {"<sp>", "<sil>", "<breath>"}
SILENT_PAUSE_TOKENS = {"<sp>", "<sil>"}


@dataclass
class PreTTSResult:
    ipa_l: List[str]
    we_a: np.ndarray
    lg_a: np.ndarray
    ac_a: np.ndarray
    tn_a: np.ndarray
    speaking_rate: float
    pause_scale: float = 1.0
    length_scale: float = 1.0
    dur_temp: float = 0.55


def resolve_vtl_param_indices(vtl_mod=None) -> Dict[str, Optional[int]]:
    """
    VocalTractLab 11 glottis (0..10) + 19 tract (11..29) parametre adlarini
    dogrudan kutuphaneden okuyup standart isimlere esler.
    """
    idx_map: Dict[str, int] = {}
    if vtl_mod is not None:
        try:
            g_info = vtl_mod.get_param_info("glottis")
            t_info = vtl_mod.get_param_info("tract")

            def _extract_names(info):
                if isinstance(info, dict):
                    return list(info.keys())
                if isinstance(info, (list, tuple)) and info:
                    if isinstance(info[0], dict):
                        return [str(p.get("name", "")) for p in info]
                    if isinstance(info[0], (list, tuple)):
                        return [str(x) for x in info[0]]
                return [str(x) for x in info]

            g_names = _extract_names(g_info)
            t_names = _extract_names(t_info)
            for i, nm in enumerate(g_names):
                idx_map[f"G:{nm.upper()}"] = i
                idx_map[nm.upper()] = i
            for i, nm in enumerate(t_names):
                idx_map[f"T:{nm.upper()}"] = 11 + i
                idx_map[nm.upper()] = 11 + i
        except Exception:
            pass

    def _find(candidates: List[str], default: Optional[int]) -> Optional[int]:
        for c in candidates:
            cu = c.upper()
            if cu in idx_map:
                return idx_map[cu]
            for k, v in idx_map.items():
                if cu in k:
                    return v
        return default

    return {
        "f0": _find(["F0", "FUNDAMENTAL_FREQUENCY"], 0),
        "pr": _find(["PRESSURE", "SUBGLOTTAL_PRESSURE", "PR"], 1),
        "xb": _find(["X_BOTTOM", "LOWER_DISPLACEMENT", "XB"], 2),
        "xt": _find(["X_TOP", "UPPER_DISPLACEMENT", "XT"], 3),
        "asp": _find(["ASPIRATION", "ASPIRATION_STRENGTH"], 10),
        "hx": _find(["T:HX", "HX"], 11),
        "hy": _find(["T:HY", "HY"], 12),
        "ja": _find(["T:JA", "JA"], 14),
        "lp": _find(["T:LP", "LP"], 15),
        "ld": _find(["T:LD", "LD"], 16),
        "vo": _find(["T:VO", "VO"], 18),
    }


def _smooth_mask(mask: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    if mask.size <= 3:
        return mask.astype(np.float32)
    return np.clip(gaussian_filter1d(mask.astype(np.float32), sigma=sigma), 0.0, 1.0)


def _safe_clamp_channel(
    ch: np.ndarray, idx: int, m_mean: np.ndarray, m_std: np.ndarray,
    m_lo: np.ndarray, m_hi: np.ndarray, z_lim: float = 2.2,
) -> np.ndarray:
    """FlowMelNet OOD (dagilim disi) bozulmasini onlemek icin guvenli zarf."""
    lo_safe = max(float(m_lo[idx]), float(m_mean[idx] - z_lim * m_std[idx]))
    hi_safe = min(float(m_hi[idx]), float(m_mean[idx] + z_lim * m_std[idx]))
    if lo_safe >= hi_safe:
        lo_safe, hi_safe = float(m_lo[idx]), float(m_hi[idx])
    return np.clip(ch, lo_safe, hi_safe)


def apply_clean_silence_gate(
    m100: np.ndarray, d_list: List[int], ipa_l: List[str],
    pidx: Dict[str, Optional[int]], m_lo: np.ndarray,
) -> np.ndarray:
    """
    <sil> ve <sp> karelerinde akciger basincini (pr) yumusak bir gecisle temiz
    sessizlik tabanina ceker; VTL mikro-titresiminin FlowMelNet tarafindan
    garip nefes/cizirdamaya donusturulmesini engeller.
    """
    m = m100.copy()
    T = m.shape[1]
    pr_i = pidx.get("pr", 1)
    sil_mask = np.zeros(T, dtype=np.float32)
    pos = 0
    for tok, dur in zip(ipa_l, d_list):
        end = min(T, pos + int(dur))
        if tok in SILENT_PAUSE_TOKENS and end > pos:
            # Kenarlarda 2 karelik (20 ms) gecis payi birak ki unsuz acilisi kesilmesin
            inner_s = pos + (0 if pos == 0 else 2)
            inner_e = end - (0 if end == T else 2)
            if inner_e > inner_s:
                sil_mask[inner_s:inner_e] = 1.0
        pos = end
    if np.any(sil_mask > 0.0):
        gate = _smooth_mask(sil_mask, sigma=1.5)
        pr_floor = float(m_lo[pr_i])
        m[pr_i] = m[pr_i] * (1.0 - gate) + pr_floor * gate
    return m


class StyleModule:
    """Tum parametre degistirici modullerin ortak arayuzu."""
    name: str = "neutral"
    description: str = "Standart Faz 3.4 referans cikisi (temiz sessizlik kapisi ile)"

    def pre_tts(
        self,
        ipa_l: List[str], we_a: np.ndarray, lg_a: np.ndarray,
        ac_a: np.ndarray, tn_a: np.ndarray, base_rate: float = 14.5,
    ) -> PreTTSResult:
        return PreTTSResult(
            ipa_l=list(ipa_l),
            we_a=we_a.copy(),
            lg_a=lg_a.copy(),
            ac_a=ac_a.copy(),
            tn_a=tn_a.copy(),
            speaking_rate=float(base_rate),
            pause_scale=1.0,
            length_scale=1.0,
            dur_temp=0.55,
        )

    def post_tts_motor(
        self,
        m100: np.ndarray,
        d_list: List[int],
        ipa_l: List[str],
        pidx: Dict[str, Optional[int]],
        m_mean: np.ndarray,
        m_std: np.ndarray,
        m_lo: np.ndarray,
        m_hi: np.ndarray,
    ) -> np.ndarray:
        return apply_clean_silence_gate(m100, d_list, ipa_l, pidx, m_lo)


class NeutralModule(StyleModule):
    name = "neutral"
    description = "Notr referans (Faz 3.4 + temiz sessizlik kapisi)"


class DidacticModule(StyleModule):
    """
    Didaktik / Ogretici Konusma Modulu (v2 kalibreli):
    - Pre-TTS: Dengeli yavas tempo (12.2 ph/s, length_scale=1.0), durak olcegi 1.20x,
      ilk 2 kelimeden sonra uzun (>=7 fonem) anahtar kelimelerden once kisa <sp>.
    - Post-TTS: Net F0 inis-cikisi (varyans x1.20), kararli akciger basinci (+5%),
      hafif cene acikligi vurgusu (JA varyans x1.08) + temiz sessizlik kapisi.
    """
    name = "didactic"
    description = "Didaktik / ogretici (v2: ilk kelime korunur + dengeli tempo + net F0/basinc)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        out_ipa, out_we, out_lg, out_ac, out_tn = [], [], [], [], []
        words_spans = []
        cur_start = None
        for i, tok in enumerate(ipa_l):
            if tok in PAUSE_TOKENS:
                if cur_start is not None:
                    words_spans.append((cur_start, i - 1))
                    cur_start = None
            else:
                if cur_start is None:
                    cur_start = i
                if int(we_a[i]) == 1:
                    words_spans.append((cur_start, i))
                    cur_start = None
        if cur_start is not None:
            words_spans.append((cur_start, len(ipa_l) - 1))

        # Ilk 2 kelimeye asla <sp> ekleme; yalnizca cumle icindeki uzun anahtar kelimelerden once (seyrek)
        pre_pause_starts = set()
        long_cnt = 0
        for w_idx, (s_i, e_i) in enumerate(words_spans):
            wlen = e_i - s_i + 1
            if w_idx >= 2 and s_i >= 10 and wlen >= 7 and ipa_l[s_i - 1] not in PAUSE_TOKENS:
                long_cnt += 1
                if long_cnt % 2 == 1:
                    pre_pause_starts.add(s_i)

        for i, tok in enumerate(ipa_l):
            if i in pre_pause_starts:
                out_ipa.append("<sp>")
                out_we.append(0)
                out_lg.append(0)
                out_ac.append(0)
                out_tn.append(int(tn_a[i]))
            out_ipa.append(tok)
            out_we.append(int(we_a[i]))
            out_lg.append(int(lg_a[i]))
            out_ac.append(int(ac_a[i]))
            out_tn.append(int(tn_a[i]))

        return PreTTSResult(
            ipa_l=out_ipa,
            we_a=np.array(out_we, dtype=np.int64),
            lg_a=np.array(out_lg, dtype=np.int64),
            ac_a=np.array(out_ac, dtype=np.int64),
            tn_a=np.array(out_tn, dtype=np.int64),
            speaking_rate=min(base_rate, 12.2),
            pause_scale=1.20,
            length_scale=1.0,
            dur_temp=0.45,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = apply_clean_silence_gate(m100, d_list, ipa_l, pidx, m_lo)
        f0_i, pr_i, ja_i = pidx.get("f0", 0), pidx.get("pr", 1), pidx.get("ja")
        pr_thr = float(m_mean[pr_i] - 0.30 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=2.5)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_mod = f0_med + 1.20 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_mod - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.3)

            m[pr_i] = m[pr_i] * (1.0 + 0.05 * voiced)
            m[pr_i] = _safe_clamp_channel(m[pr_i], pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

        if ja_i is not None and 11 <= ja_i < 30:
            ja_med = float(np.median(m[ja_i]))
            m[ja_i] = ja_med + 1.08 * (m[ja_i] - ja_med)
            m[ja_i] = _safe_clamp_channel(m[ja_i], ja_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

        return apply_clean_silence_gate(m, d_list, ipa_l, pidx, m_lo)


class CheerfulModule(StyleModule):
    """
    Canli / Neseli Konusma Modulu (v2 OOD-guvenli kalibreli):
    - Pre-TTS: Canli tempo (15.8 ph/s), seri duraklar (0.85x).
    - Post-TTS: Yuksek ve dinamik F0 (ortalama x1.08, varyans x1.30),
      dengeli canli basinc (+7%), cok hafif glottis parlakligi (xb -0.10 std)
      ve yumusak gulumseme dudak kaymasi (LP -0.18 std, LD +0.15 std).
    """
    name = "cheerful"
    description = "Canli / neseli (v2: OOD-guvenli yuksek F0 + canli basinc + hafif gulumseme)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        return PreTTSResult(
            ipa_l=list(ipa_l),
            we_a=we_a.copy(),
            lg_a=lg_a.copy(),
            ac_a=ac_a.copy(),
            tn_a=tn_a.copy(),
            speaking_rate=max(base_rate, 15.8),
            pause_scale=0.85,
            length_scale=0.97,
            dur_temp=0.60,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = apply_clean_silence_gate(m100, d_list, ipa_l, pidx, m_lo)
        f0_i = pidx.get("f0", 0)
        pr_i = pidx.get("pr", 1)
        xb_i = pidx.get("xb", 2)
        lp_i = pidx.get("lp")
        ld_i = pidx.get("ld")

        pr_thr = float(m_mean[pr_i] - 0.30 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=2.5)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_target = f0_med * 1.08 + 1.30 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_target - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.3)

            m[pr_i] = m[pr_i] * (1.0 + 0.07 * voiced)
            m[pr_i] = _safe_clamp_channel(m[pr_i], pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

            if xb_i is not None:
                m[xb_i] = m[xb_i] - voiced * (0.10 * float(m_std[xb_i]))
                m[xb_i] = _safe_clamp_channel(m[xb_i], xb_i, m_mean, m_std, m_lo, m_hi, z_lim=1.8)

        if lp_i is not None and 11 <= lp_i < 30:
            m[lp_i] = m[lp_i] - voiced * (0.18 * float(m_std[lp_i]))
            m[lp_i] = _safe_clamp_channel(m[lp_i], lp_i, m_mean, m_std, m_lo, m_hi, z_lim=2.0)
        if ld_i is not None and 11 <= ld_i < 30:
            m[ld_i] = m[ld_i] + voiced * (0.15 * float(m_std[ld_i]))
            m[ld_i] = _safe_clamp_channel(m[ld_i], ld_i, m_mean, m_std, m_lo, m_hi, z_lim=2.0)

        return apply_clean_silence_gate(m, d_list, ipa_l, pidx, m_lo)


class CalmSadModule(StyleModule):
    """
    Sakin / Yumusak-Uzgun Konusma Modulu (v2 OOD-guvenli kalibreli):
    - Pre-TTS: Yavas tempo (12.0 ph/s, length_scale=1.03), dengeli duraklar (1.20x).
      (Basta ekstra <breath> yerine temiz kisa giris.)
    - Post-TTS: Dusuk ve daralmis F0 (ortalama x0.93, varyans x0.65),
      yumusatilmis basinc (-10%), FlowMelNet'i bozmayan hafif glottis gevsemesi
      (xb +0.24 std, xt +0.16 std).
    """
    name = "calm_sad"
    description = "Sakin / yumusak-uzgun (v2: temiz giris + dar/alcak F0 + OOD-guvenli yumusak glottis)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        return PreTTSResult(
            ipa_l=list(ipa_l),
            we_a=we_a.copy(),
            lg_a=lg_a.copy(),
            ac_a=ac_a.copy(),
            tn_a=tn_a.copy(),
            speaking_rate=min(base_rate, 12.0),
            pause_scale=1.20,
            length_scale=1.03,
            dur_temp=0.50,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = apply_clean_silence_gate(m100, d_list, ipa_l, pidx, m_lo)
        f0_i = pidx.get("f0", 0)
        pr_i = pidx.get("pr", 1)
        xb_i = pidx.get("xb", 2)
        xt_i = pidx.get("xt", 3)

        pr_thr = float(m_mean[pr_i] - 0.30 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=3.0)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_target = f0_med * 0.93 + 0.65 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_target - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

            m[pr_i] = m[pr_i] * (1.0 - 0.10 * voiced)
            m[pr_i] = _safe_clamp_channel(m[pr_i], pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

            if xb_i is not None:
                m[xb_i] = m[xb_i] + voiced * (0.24 * float(m_std[xb_i]))
                m[xb_i] = _safe_clamp_channel(m[xb_i], xb_i, m_mean, m_std, m_lo, m_hi, z_lim=1.8)
            if xt_i is not None:
                m[xt_i] = m[xt_i] + voiced * (0.16 * float(m_std[xt_i]))
                m[xt_i] = _safe_clamp_channel(m[xt_i], xt_i, m_mean, m_std, m_lo, m_hi, z_lim=1.8)

        return apply_clean_silence_gate(m, d_list, ipa_l, pidx, m_lo)


MODULE_REGISTRY: Dict[str, StyleModule] = {
    "neutral": NeutralModule(),
    "didactic": DidacticModule(),
    "cheerful": CheerfulModule(),
    "calm_sad": CalmSadModule(),
}
