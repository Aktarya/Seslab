#!/usr/bin/env python3
"""
Seslab Faz 4.1 — Tak-Cikar (Plug-in) Parametre Degistirici Moduller
(Pre-TTS Prozodi/Ritim Katmani + Post-TTS 30'luk Fiziksel Motor Katmani)

Kara kutu olmayan 30 parametreli biyomimetik TTS hattinda sifir yeniden egitimle
duygu ve anlatim stilleri (didaktik, canli/neseli, sakin/uzgun) uretmek icin
iki katmanli moduler kontrol motoru.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter1d

PAUSE_TOKENS = {"<sp>", "<sil>", "<breath>"}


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
    dur_temp: float = 0.60


def resolve_vtl_param_indices(vtl_mod=None) -> Dict[str, int]:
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
        "hy": _find(["T:HY", "HY"], 11),
        "hx": _find(["T:HX", "HX"], 12),
        "ja": _find(["T:JA", "JA"], 13),
        "lp": _find(["T:LP", "LP"], 14),
        "ld": _find(["T:LD", "LD"], 15),
        "vo": _find(["T:VO", "VO"], 17),
    }


def _smooth_mask(mask: np.ndarray, sigma: float = 2.5) -> np.ndarray:
    if mask.size <= 3:
        return mask.astype(np.float32)
    return np.clip(gaussian_filter1d(mask.astype(np.float32), sigma=sigma), 0.0, 1.0)


def _safe_clamp_channel(
    ch: np.ndarray, idx: int, m_mean: np.ndarray, m_std: np.ndarray,
    m_lo: np.ndarray, m_hi: np.ndarray, z_lim: float = 2.6,
) -> np.ndarray:
    """FlowMelNet OOD (dagilim disi) bozulmasini onlemek icin guvenli zarf."""
    lo_safe = max(float(m_lo[idx]), float(m_mean[idx] - z_lim * m_std[idx]))
    hi_safe = min(float(m_hi[idx]), float(m_mean[idx] + z_lim * m_std[idx]))
    if lo_safe >= hi_safe:
        lo_safe, hi_safe = float(m_lo[idx]), float(m_hi[idx])
    return np.clip(ch, lo_safe, hi_safe)


class StyleModule:
    """Tum parametre degistirici modullerin ortak arayuzu."""
    name: str = "neutral"
    description: str = "Standart Faz 3.4 referans cikisi (mudahalesiz)"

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
            dur_temp=0.60,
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
        return m100.copy()


class NeutralModule(StyleModule):
    name = "neutral"
    description = "Notr referans (Faz 3.4 ham cikti)"


class DidacticModule(StyleModule):
    """
    Didaktik / Ogretici Konusma Modulu:
    - Pre-TTS: Kontrollu yavas tempo (11.8 ph/s), uzatilmis duraklar, uzun/onemli
      kelimelerden once kisa <sp> mikro-bekleme, vurgulu hecelerde net vurgu.
    - Post-TTS: Net F0 inis-cikisi (varyans x1.18), kararli akciger basinci (+6%),
      hafif acilmis cene (JA +0.22 std) ile tane tane artikulasyon.
    """
    name = "didactic"
    description = "Didaktik / ogretici (mikro-durak + yavas tempo + belirgin vurgu ve net artikulasyon)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        out_ipa, out_we, out_lg, out_ac, out_tn = [], [], [], [], []
        # Kelime sinirlarini takip ederek uzun (>=5 fonem) icerik kelimelerinden once <sp> koy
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

        # Sadece en belirgin uzun kelimelerin basini sec (her 3. uzun kelime max, dogal kalsin)
        pre_pause_starts = set()
        long_cnt = 0
        for s_i, e_i in words_spans:
            wlen = e_i - s_i + 1
            if wlen >= 6 and s_i > 2 and ipa_l[s_i - 1] not in PAUSE_TOKENS:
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
            speaking_rate=min(base_rate, 11.8),
            pause_scale=1.35,
            length_scale=1.05,
            dur_temp=0.45,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = m100.copy()
        f0_i, pr_i, ja_i = pidx.get("f0", 0), pidx.get("pr", 1), pidx.get("ja")
        pr_thr = float(m_mean[pr_i] - 0.35 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=2.5)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_mod = f0_med + 1.18 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_mod - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.5)

            pr_boost = m[pr_i] * (1.0 + 0.06 * voiced)
            m[pr_i] = _safe_clamp_channel(pr_boost, pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.4)

        if ja_i is not None and 11 <= ja_i < 30:
            # Cene acikligi (JA): negatif veya pozitif yon VTL'de JA daha buyuk = daha kapali / kucuk = daha acik olabilir;
            # kucuk guvenli olcekli genisletme (ortalamadan varyans x1.10) yon hatasiz netlik verir
            ja_med = float(np.median(m[ja_i]))
            m[ja_i] = ja_med + 1.10 * (m[ja_i] - ja_med)
            m[ja_i] = _safe_clamp_channel(m[ja_i], ja_i, m_mean, m_std, m_lo, m_hi, z_lim=2.4)

        return m


class CheerfulModule(StyleModule):
    """
    Canli / Neseli Konusma Modulu:
    - Pre-TTS: Canli tempo (15.8 ph/s), biraz daha sikisik duraklar (0.85x).
    - Post-TTS: Daha yuksek ve dinamik F0 (ortalama x1.07, varyans x1.32),
      enerjik akciger basinci (+10%), daha parlak/sikisik glottis (xb -0.18 std),
      hafif dudak yayilmasi/gulumseme (LP -0.25 std, LD +0.20 std).
    """
    name = "cheerful"
    description = "Canli / neseli (yuksek ve genis F0 + enerjik basinc + hafif gulumseme artikulasyonu)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        return PreTTSResult(
            ipa_l=list(ipa_l),
            we_a=we_a.copy(),
            lg_a=lg_a.copy(),
            ac_a=ac_a.copy(),
            tn_a=tn_a.copy(),
            speaking_rate=max(base_rate, 15.8),
            pause_scale=0.85,
            length_scale=0.96,
            dur_temp=0.65,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = m100.copy()
        f0_i = pidx.get("f0", 0)
        pr_i = pidx.get("pr", 1)
        xb_i = pidx.get("xb", 2)
        lp_i = pidx.get("lp")
        ld_i = pidx.get("ld")

        pr_thr = float(m_mean[pr_i] - 0.35 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=2.5)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_target = f0_med * 1.07 + 1.32 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_target - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.5)

            m[pr_i] = m[pr_i] * (1.0 + 0.10 * voiced)
            m[pr_i] = _safe_clamp_channel(m[pr_i], pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.4)

            if xb_i is not None:
                m[xb_i] = m[xb_i] - voiced * (0.18 * float(m_std[xb_i]))
                m[xb_i] = _safe_clamp_channel(m[xb_i], xb_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

        # Gulumseme: LP (lip protrusion) hafif geri, LD (lip distance) hafif acik
        if lp_i is not None and 11 <= lp_i < 30:
            m[lp_i] = m[lp_i] - voiced * (0.25 * float(m_std[lp_i]))
            m[lp_i] = _safe_clamp_channel(m[lp_i], lp_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)
        if ld_i is not None and 11 <= ld_i < 30:
            m[ld_i] = m[ld_i] + voiced * (0.20 * float(m_std[ld_i]))
            m[ld_i] = _safe_clamp_channel(m[ld_i], ld_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

        return m


class CalmSadModule(StyleModule):
    """
    Sakin / Yumusak-Uzgun Konusma Modulu:
    - Pre-TTS: Yavas, dusunceli tempo (11.5 ph/s), uzun duraklar (1.40x), nefesli giris.
    - Post-TTS: Hafif dusuk ve daralmis F0 (ortalama x0.93, varyans x0.68),
      dusurulmus akciger basinci (-14%), artirilmis glottis acikligi (xb/xt +0.42 std)
      ile yumusak, hafif nefesli ve duygusal tını.
    """
    name = "calm_sad"
    description = "Sakin / yumusak-uzgun (yavas tempo + dar/alcak F0 + dusuk basinc + hafif nefesli glottis)"

    def pre_tts(self, ipa_l, we_a, lg_a, ac_a, tn_a, base_rate=14.5):
        out_ipa = list(ipa_l)
        if out_ipa and out_ipa[0] == "<sil>":
            out_ipa[0] = "<breath>"
        return PreTTSResult(
            ipa_l=out_ipa,
            we_a=we_a.copy(),
            lg_a=lg_a.copy(),
            ac_a=ac_a.copy(),
            tn_a=tn_a.copy(),
            speaking_rate=min(base_rate, 11.5),
            pause_scale=1.40,
            length_scale=1.08,
            dur_temp=0.55,
        )

    def post_tts_motor(self, m100, d_list, ipa_l, pidx, m_mean, m_std, m_lo, m_hi):
        m = m100.copy()
        f0_i = pidx.get("f0", 0)
        pr_i = pidx.get("pr", 1)
        xb_i = pidx.get("xb", 2)
        xt_i = pidx.get("xt", 3)

        pr_thr = float(m_mean[pr_i] - 0.35 * m_std[pr_i])
        voiced = _smooth_mask((m[pr_i] > pr_thr).astype(np.float32), sigma=3.0)

        if np.any(voiced > 0.3):
            f0_med = float(np.median(m[f0_i][voiced > 0.5])) if np.any(voiced > 0.5) else float(m_mean[f0_i])
            f0_target = f0_med * 0.93 + 0.68 * (m[f0_i] - f0_med)
            m[f0_i] = m[f0_i] + voiced * (f0_target - m[f0_i])
            m[f0_i] = _safe_clamp_channel(m[f0_i], f0_i, m_mean, m_std, m_lo, m_hi, z_lim=2.4)

            m[pr_i] = m[pr_i] * (1.0 - 0.14 * voiced)
            m[pr_i] = _safe_clamp_channel(m[pr_i], pr_i, m_mean, m_std, m_lo, m_hi, z_lim=2.4)

            if xb_i is not None:
                m[xb_i] = m[xb_i] + voiced * (0.42 * float(m_std[xb_i]))
                m[xb_i] = _safe_clamp_channel(m[xb_i], xb_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)
            if xt_i is not None:
                m[xt_i] = m[xt_i] + voiced * (0.30 * float(m_std[xt_i]))
                m[xt_i] = _safe_clamp_channel(m[xt_i], xt_i, m_mean, m_std, m_lo, m_hi, z_lim=2.2)

        return m


MODULE_REGISTRY: Dict[str, StyleModule] = {
    "neutral": NeutralModule(),
    "didactic": DidacticModule(),
    "cheerful": CheerfulModule(),
    "calm_sad": CalmSadModule(),
}
