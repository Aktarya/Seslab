#!/usr/bin/env python3
"""
Seslab Faz 3.4: Kompakt Evrensel IPA + 4 Bagimsiz Prosodi Bayragi
(word_end, is_long, accent, tone) + Akustik Durak/Nefes + Gercek Konusma Hizi.

Tasarim:
  - Cekirdek IPA sozlugu sismez (~52 temel fonem + 3 durak: <sp>, <sil>, <breath>).
  - Her fonem adiminda 4 bagimsiz tam sayi bayragi tasinir:
      word_end : 0 (kelime ici), 1 (kelime sonu)
      is_long  : 0 (normal), 1 (uzun unlu: TR ğ / â,î,û veya JA uzun unlu)
      accent   : 0 (notr/dusuk), 1 (TR birincil hece vurgusu / JA yuksek H),
                 2 (JA pitch-accent dusus cekirdegi ꜜ)
      tone     : 0 (dusen/biten .), 1 (duz/devam ,;:), 2 (yukselen/soru ?), 3 (unlem !)
  - Turkce G2P ve Japonca G2P %100 ayri fonksiyonlardir; diller birbirine karismaz.
"""

import re
import numpy as np

SR_AUDIO = 24000
SR_MOTOR_TTS = 100.0
PAUSE_TOKENS = ("<sp>", "<sil>", "<breath>")
WB_MARK = "<wb>"

_TR_VOWELS = set("aeıioöuüâîû")
_TR_FRONT_VOWELS = set("eiöüâîû")
_TR_IPA_VOWELS = {"a", "e", "ɯ", "i", "o", "ø", "u", "y"}

_TR_BASE_MAP = {
    "a": "a", "e": "e", "ı": "ɯ", "i": "i", "o": "o", "ö": "ø", "u": "u", "ü": "y",
    "â": "a", "î": "i", "û": "u",
    "b": "b", "c": "dʒ", "ç": "tʃ", "d": "d", "f": "f", "g": "ɡ", "h": "h",
    "j": "ʒ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "r": "ɾ",
    "s": "s", "ş": "ʃ", "t": "t", "v": "v", "y": "j", "z": "z",
}

# Turkcede kendisinden onceki heceye vurgu ceken yaygin ek/baglac kaliplari
_TR_PRE_STRESS_SUFFIXES = (
    "miyorum", "mıyorum", "muyorum", "müyorum",
    "miyorsun", "mıyorsun", "muyorsun", "müyorsun",
    "miyor", "mıyor", "muyor", "müyor",
    "iyorum", "ıyorum", "uyorum", "üyorum",
    "iyorsun", "ıyorsun", "uyorsun", "üyorsun",
    "iyor", "ıyor", "uyor", "üyor",
    "madan", "meden", "ken",
    "dir", "dır", "dur", "dür", "tir", "tır", "tur", "tür",
    "sin", "sın", "sun", "sün",
    "miş", "mış", "muş", "müş",
    "ydi", "ydı", "ydu", "ydü",
    "le", "la", "yle", "yla",
)
_TR_UNSTRESSED_WORDS = {"mi", "mı", "mu", "mü", "de", "da", "ki", "ve", "ile", "ya"}

# OpenJTalk fonem -> Evrensel IPA eslemesi (JA)
_JA_OJT_TO_IPA = {
    "a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o",
    "A": "a", "I": "i̥", "U": "ɯ̥", "E": "e", "O": "o",
    "N": "ɴ", "cl": "Q",
    "k": "k", "g": "ɡ", "s": "s", "z": "z", "t": "t", "d": "d",
    "n": "n", "h": "h", "b": "b", "p": "p", "m": "m", "y": "j",
    "r": "ɾ", "w": "w", "f": "ɸ", "v": "v",
    "sh": "ʃ", "ch": "tʃ", "ts": "ts", "j": "dʒ",
    "ky": "c", "gy": "ɟ", "ny": "ɲ", "hy": "ç",
    "by": "bj", "py": "pj", "my": "mj", "ry": "ɾj",
    "dy": "dʒ", "ty": "tʃ", "zy": "dʒ",
}
_JA_VOWEL_IPA = {"a", "i", "ɯ", "e", "o", "i̥", "ɯ̥"}


def tr_lower(text: str) -> str:
    return (text or "").replace("I", "ı").replace("İ", "i").lower()


def _tr_word_stress_vowel_idx(word: str) -> int:
    w = re.sub(r"[^a-zçğıöşüâîû]", "", word)
    if not w or w in _TR_UNSTRESSED_WORDS:
        return -1
    v_positions = [i for i, ch in enumerate(w) if ch in _TR_VOWELS]
    n_v = len(v_positions)
    if n_v == 0:
        return -1
    if n_v == 1:
        return 0
    for suf in _TR_PRE_STRESS_SUFFIXES:
        if w.endswith(suf) and len(w) > len(suf) + 1:
            stem = w[: -len(suf)]
            stem_v = sum(1 for ch in stem if ch in _TR_VOWELS)
            if stem_v >= 1:
                return stem_v - 1
    return n_v - 1


def _tr_word_to_items(word: str, tone_id: int):
    w = re.sub(r"[^a-zçğıöşüâîû]", "", word)
    if not w:
        return []

    stress_v_idx = _tr_word_stress_vowel_idx(w)
    has_front = any(ch in _TR_FRONT_VOWELS for ch in w)

    items = []
    v_seen = 0
    n = len(w)
    for i, ch in enumerate(w):
        if ch == "ğ":
            if items and items[-1][0] in _TR_IPA_VOWELS:
                ph, we, _, acc, tn = items[-1]
                items[-1] = [ph, we, 1, acc, tn]
            continue

        if ch not in _TR_BASE_MAP:
            continue

        prev_ch = w[i - 1] if i > 0 else ""
        next_ch = w[i + 1] if i + 1 < n else ""
        local_front = (prev_ch in _TR_FRONT_VOWELS) or (next_ch in _TR_FRONT_VOWELS) or (
            prev_ch not in _TR_VOWELS and next_ch not in _TR_VOWELS and has_front
        )

        if ch == "l":
            ph = "l" if local_front else "ɫ"
        elif ch == "k":
            ph = "c" if local_front else "k"
        elif ch == "g":
            ph = "ɟ" if local_front else "ɡ"
        else:
            ph = _TR_BASE_MAP[ch]

        is_long = 1 if ch in ("â", "î", "û") else 0
        accent = 0
        if ch in _TR_VOWELS:
            if v_seen == stress_v_idx:
                accent = 1
            v_seen += 1

        items.append([ph, 0, is_long, accent, tone_id])

    if items:
        items[-1][1] = 1
    return items


def tr_text_to_f34_with_wb(text: str):
    """
    Turkce metni [token, word_end, is_long, accent, tone] listesine (+ WB_MARK) cevirir.
    Tamamen Turkce kurallidir; Japonca G2P'ye hic ugramaz.
    """
    s = tr_lower(text or "").strip()
    if not s:
        return []

    clauses = re.split(r"([,;:—–\.\?!…]+)", s)
    out = []
    i = 0
    while i < len(clauses):
        chunk = clauses[i].strip()
        punct = clauses[i + 1].strip() if i + 1 < len(clauses) else ""
        i += 2

        if "?" in punct:
            tone_id, pau_tok = 2, "<sil>"
        elif "!" in punct:
            tone_id, pau_tok = 3, "<sil>"
        elif any(c in punct for c in (".", "…")):
            tone_id, pau_tok = 0, "<sil>"
        elif punct:
            tone_id, pau_tok = 1, "<sp>"
        else:
            tone_id, pau_tok = 0, None

        if chunk:
            words = [w for w in re.split(r"[\s''\"()\[\]«»]+", chunk) if w]
            for wi, w in enumerate(words):
                w_items = _tr_word_to_items(w, tone_id)
                if not w_items:
                    continue
                out.extend(w_items)
                if wi + 1 < len(words):
                    out.append([WB_MARK, 0, 0, 0, tone_id])

        if pau_tok and out and out[-1][0] not in PAUSE_TOKENS:
            if out[-1][0] == WB_MARK:
                out[-1] = [pau_tok, 0, 0, 0, tone_id]
            else:
                out.append([pau_tok, 0, 0, 0, tone_id])

    while out and out[0][0] == WB_MARK:
        out.pop(0)
    while out and out[-1][0] == WB_MARK:
        out.pop()
    return out


def _ja_clause_ojt_items(chunk: str, tone_id: int):
    """
    Tek bir Japonca obegi pyopenjtalk full-context etiketlerinden:
      - Evrensel IPA (devoiced I->i̥, U->ɯ̥, cl->Q, N->ɴ)
      - accent: 0=L (dusuk), 1=H (yuksek), 2=ꜜ (pitch dusus cekirdegi)
      - is_long: 1 (ardisik ayni unlu birlestirilir)
      - word_end: 1 (aksan obegi sonu)
    olarak cikarir.
    """
    import pyopenjtalk

    labels = pyopenjtalk.extract_fullcontext(chunk)
    raw_items = []
    for lb in labels:
        m_ph = re.search(r"-([^+]+)\+", lb)
        if not m_ph:
            continue
        p3 = m_ph.group(1)
        if p3 == "sil":
            continue
        if p3 == "pau":
            if raw_items and raw_items[-1][0] not in PAUSE_TOKENS:
                raw_items[-1][1] = 1
                raw_items.append(["<sp>", 0, 0, 0, tone_id])
            continue

        ipa = _JA_OJT_TO_IPA.get(p3)
        if not ipa:
            continue

        # Pitch accent (A:a1+a2+a3)
        acc = 0
        is_phrase_end = 0
        m_a = re.search(r"/A:(-?\d+|xx)\+(\d+|xx)\+(\d+|xx)/", lb)
        if m_a and m_a.group(1) != "xx" and m_a.group(2) != "xx" and m_a.group(3) != "xx":
            a1 = int(m_a.group(1))
            a2 = int(m_a.group(2))
            a3 = int(m_a.group(3))
            if a1 == 0:
                acc = 2  # Pitch-accent dusus cekirdegi (ꜜ)
            elif a1 < 0 and a2 > 1:
                acc = 1  # Yuksek perde (H)
            if a3 == 1:
                is_phrase_end = 1

        # Ardisik ayni unlu -> onceki unluyu is_long=1 yap (sozlugu sisirmeden uzun unlu!)
        if raw_items and ipa in _JA_VOWEL_IPA and raw_items[-1][0] == ipa and raw_items[-1][2] == 0:
            raw_items[-1][2] = 1
            if acc > raw_items[-1][3]:
                raw_items[-1][3] = acc
            if is_phrase_end:
                raw_items[-1][1] = 1
            continue

        raw_items.append([ipa, 0, 0, acc, tone_id])
        # Aksan obegi sonundaki son foneme word_end=1 + <wb> isareti
        if is_phrase_end and ipa in (_JA_VOWEL_IPA | {"ɴ"}):
            raw_items[-1][1] = 1
            raw_items.append([WB_MARK, 0, 0, 0, tone_id])

    # Sondaki fazla <wb> temizle ve son gercek foneme word_end=1 ver
    while raw_items and raw_items[-1][0] == WB_MARK:
        raw_items.pop()
    for k in range(len(raw_items) - 1, -1, -1):
        if raw_items[k][0] not in PAUSE_TOKENS and raw_items[k][0] != WB_MARK:
            raw_items[k][1] = 1
            break
    return raw_items


def ja_text_to_f34_with_wb(text: str, fallback_ipa=None):
    """
    Japonca metni pyopenjtalk pitch-accent + 4 bayrakli [token, word_end, is_long, accent, tone]
    listesine cevirir. Tamamen Japonca hattidir.
    """
    s = (text or "").strip()
    if not s:
        if fallback_ipa:
            return [[t, 0, 0, 0, 0] for t in fallback_ipa]
        return []

    clauses = re.split(r"([、,。\.？！?!…]+)", s)
    out = []
    i = 0
    while i < len(clauses):
        chunk = clauses[i].strip()
        punct = clauses[i + 1].strip() if i + 1 < len(clauses) else ""
        i += 2

        if any(c in punct for c in ("?", "？")):
            tone_id, pau_tok = 2, "<sil>"
        elif any(c in punct for c in ("!", "！")):
            tone_id, pau_tok = 3, "<sil>"
        elif any(c in punct for c in ("。", ".", "…")):
            tone_id, pau_tok = 0, "<sil>"
        elif punct:
            tone_id, pau_tok = 1, "<sp>"
        else:
            tone_id, pau_tok = 0, None

        if chunk:
            try:
                c_items = _ja_clause_ojt_items(chunk, tone_id)
                out.extend(c_items)
            except Exception:
                if fallback_ipa:
                    out.extend([[t, 0, 0, 0, tone_id] for t in fallback_ipa])

        if pau_tok and out and out[-1][0] not in PAUSE_TOKENS:
            if out[-1][0] == WB_MARK:
                out[-1] = [pau_tok, 0, 0, 0, tone_id]
            else:
                out.append([pau_tok, 0, 0, 0, tone_id])

    while out and out[0][0] == WB_MARK:
        out.pop(0)
    while out and out[-1][0] == WB_MARK:
        out.pop()
    return out


def inject_pauses_and_measure_rate_f34(
    wav24: np.ndarray,
    items_wb: list,
    motor100: np.ndarray = None,
    sr: int = SR_AUDIO,
):
    """
    24 kHz gercek ses dalgasindan:
      1) <sp>, <sil>, <breath> akustik duraklarini tespit edip 4 bayrakla hizali sekilde yerlestirir.
      2) Gercek konusma hizini (speaking_rate = aktif_fonem / aktif_konusma_suresi_sn) olcer.
      3) motor100 verildiyse cumle sonu gercek F0 egimini olcer.
    """
    if not items_wb:
        return [], np.zeros(0, np.int8), np.zeros(0, np.int8), np.zeros(0, np.int8), np.zeros(0, np.int8), 14.0, {}

    hop = int(round(sr / SR_MOTOR_TTS))  # 240 ornek = 10 ms
    n_fr = len(wav24) // hop
    if n_fr < 15:
        clean = [it for it in items_wb if it[0] != WB_MARK]
        full = [["<sil>", 0, 0, 0, 0]] + clean + [["<sil>", 0, 0, 0, 0]]
        n_ph = max(1, sum(1 for it in full if it[0] not in PAUSE_TOKENS))
        rate = float(np.clip(n_ph / max(len(wav24) / float(sr), 0.1), 5.0, 24.0))
        return (
            [it[0] for it in full],
            np.array([it[1] for it in full], dtype=np.int8),
            np.array([it[2] for it in full], dtype=np.int8),
            np.array([it[3] for it in full], dtype=np.int8),
            np.array([it[4] for it in full], dtype=np.int8),
            rate,
            {"active_speech_s": len(wav24) / float(sr), "n_breath": 0},
        )

    frames = wav24[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    rms_db = 20.0 * np.log10(rms + 1e-7)
    peak_db = float(np.percentile(rms_db, 92))
    zcr = np.mean(frames[:, 1:] * frames[:, :-1] < 0, axis=1)

    non_speech = (rms_db < max(peak_db - 24.0, -42.0)) | (rms_db < -40.0)
    active_speech_s = max(0.15, float(np.sum(~non_speech)) / SR_MOTOR_TTS)

    segs = []
    i = 0
    while i < n_fr:
        if non_speech[i]:
            j = i
            while j < n_fr and non_speech[j]:
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1

    def classify_seg(s_i: int, e_i: int) -> str:
        dur = e_i - s_i
        med_db = float(np.median(rms_db[s_i:e_i]))
        mean_zcr = float(np.mean(zcr[s_i:e_i]))
        if 8 <= dur <= 55 and -44.0 <= med_db <= -18.0 and mean_zcr >= 0.10:
            return "<breath>"
        if dur >= 20:
            return "<sil>"
        return "<sp>"

    lead_tok = "<sil>"
    trail_tok = "<sil>"
    speech_start = 0
    speech_end = n_fr

    if segs and segs[0][0] == 0:
        s0, e0 = segs[0]
        speech_start = e0
        if e0 - s0 >= 8:
            sub_s = max(s0, e0 - 35)
            lead_tok = classify_seg(sub_s, e0)
            if lead_tok == "<sp>":
                lead_tok = "<sil>"
        segs = segs[1:]

    if segs and segs[-1][1] == n_fr:
        s1, e1 = segs[-1]
        speech_end = s1
        segs = segs[:-1]

    speech_span = max(1, speech_end - speech_start)
    internal_events = []
    for s_i, e_i in segs:
        dur = e_i - s_i
        if dur < 11:
            continue
        tok = classify_seg(s_i, e_i)
        mid = 0.5 * (s_i + e_i)
        frac = (mid - speech_start) / float(speech_span)
        if 0.06 <= frac <= 0.94:
            internal_events.append((frac, tok))

    tokens = [list(it) for it in items_wb]
    n_tok = len(tokens)
    wb_indices = [idx for idx, it in enumerate(tokens) if it[0] == WB_MARK]
    pau_indices = [idx for idx, it in enumerate(tokens) if it[0] in PAUSE_TOKENS]

    inserts = []
    for frac, tok in internal_events:
        target_idx = int(round(frac * (n_tok - 1)))
        near_pau = [p for p in pau_indices if abs(p - target_idx) <= max(3, int(0.12 * n_tok))]
        if near_pau:
            best_p = min(near_pau, key=lambda p: abs(p - target_idx))
            if tok == "<breath>" or (tok == "<sil>" and tokens[best_p][0] == "<sp>"):
                tokens[best_p][0] = tok
            continue
        if wb_indices:
            best_wb = min(wb_indices, key=lambda w: abs(w - target_idx))
            if abs(best_wb - target_idx) <= max(5, int(0.18 * n_tok)):
                tokens[best_wb][0] = tok
                pau_indices.append(best_wb)
                wb_indices.remove(best_wb)
                continue
        inserts.append((target_idx, tok))

    for idx, tok in sorted(inserts, key=lambda x: x[0], reverse=True):
        if 0 < idx < len(tokens) and tokens[idx][0] not in PAUSE_TOKENS and tokens[idx - 1][0] not in PAUSE_TOKENS:
            tn = tokens[idx][4]
            tokens.insert(idx, [tok, 0, 0, 0, tn])

    first_tn = tokens[0][4] if tokens else 0
    last_tn = tokens[-1][4] if tokens else 0
    final_items = [[lead_tok, 0, 0, 0, first_tn]]
    prio = {"<sp>": 1, "<sil>": 2, "<breath>": 3}
    for it in tokens:
        if it[0] == WB_MARK:
            continue
        if it[0] in PAUSE_TOKENS and final_items and final_items[-1][0] in PAUSE_TOKENS:
            if prio[it[0]] > prio[final_items[-1][0]]:
                final_items[-1][0] = it[0]
            continue
        final_items.append(it)

    if final_items[-1][0] in PAUSE_TOKENS:
        final_items[-1][0] = trail_tok
    else:
        final_items.append([trail_tok, 0, 0, 0, last_tn])

    f0_end_slope_hz = 0.0
    if motor100 is not None and motor100.shape[1] >= 35:
        end_idx = min(motor100.shape[1], max(30, speech_end))
        tail_f0 = motor100[0, max(0, end_idx - 35):end_idx].astype(np.float32)
        tail_pr = motor100[1, max(0, end_idx - 35):end_idx].astype(np.float32)
        voiced = (tail_f0 > 90.0) & (tail_pr > 150.0)
        if np.sum(voiced) >= 8:
            vf0 = tail_f0[voiced]
            half = len(vf0) // 2
            f0_end_slope_hz = float(np.median(vf0[half:]) - np.median(vf0[:half]))

    n_ph = max(1, sum(1 for it in final_items if it[0] not in PAUSE_TOKENS))
    speaking_rate = float(n_ph / active_speech_s)
    n_breath = sum(1 for it in final_items if it[0] == "<breath>")

    return (
        [it[0] for it in final_items],
        np.array([it[1] for it in final_items], dtype=np.int8),
        np.array([it[2] for it in final_items], dtype=np.int8),
        np.array([it[3] for it in final_items], dtype=np.int8),
        np.array([it[4] for it in final_items], dtype=np.int8),
        speaking_rate,
        {
            "active_speech_s": round(active_speech_s, 3),
            "n_ph": n_ph,
            "n_breath": n_breath,
            "f0_end_slope_hz": round(f0_end_slope_hz, 1),
        },
    )


def f34_items_to_arrays(items_wb: list, lead_tok: str = "<sil>", trail_tok: str = "<sil>"):
    """Cikarim (metin -> 4 bayrakli dizi) icin <wb> temizler ve bas/son durak ekler."""
    clean = [it for it in items_wb if it[0] != WB_MARK]
    first_tn = clean[0][4] if clean else 0
    last_tn = clean[-1][4] if clean else 0
    full = [[lead_tok, 0, 0, 0, first_tn]] + clean
    if full[-1][0] in PAUSE_TOKENS:
        full[-1][0] = trail_tok
    else:
        full.append([trail_tok, 0, 0, 0, last_tn])
    return (
        [it[0] for it in full],
        np.array([it[1] for it in full], dtype=np.int64),
        np.array([it[2] for it in full], dtype=np.int64),
        np.array([it[3] for it in full], dtype=np.int64),
        np.array([it[4] for it in full], dtype=np.int64),
    )
