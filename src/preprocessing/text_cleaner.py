"""Fungsi pembersihan, normalisasi teks ulasan, dan ekstraksi statistik karakteristik teks."""

from __future__ import annotations

import re
from typing import Any

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_HASHTAG_PATTERN = re.compile(r"[@#]\w+")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0F"
    "\U0000200D"
    "\U0001F3FB-\U0001F3FF"
    "]+",
    flags=re.UNICODE,
)
CONTROL_CHARS_PATTERN = re.compile(r"[\t\r\n\x00-\x1F\x7F]+")
NON_ALNUM_SPACE_PATTERN = re.compile(r"[^a-z\s]")
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
MULTISPACE_PATTERN = re.compile(r"\s+")

# Kata negasi yang wajib dipertahankan sesuai temuan Agiputra & Unjung (2026)
NEGATION_WORDS = {"tidak", "bukan", "kurang", "jangan", "belum", "tanpa"}

# Kamus normalisasi singkatan & bahasa informal ulasan e-commerce Indonesia
SLANG_NORMALIZATION_MAP: dict[str, str] = {
    "gk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "engga": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "g": "tidak",
    "kagak": "tidak",
    "blm": "belum",
    "blum": "belum",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "bgt": "banget",
    "bngt": "banget",
    "cpt": "cepat",
    "cepet": "cepat",
    "brg": "barang",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "tpi": "tapi",
    "sm": "sama",
    "sma": "sama",
    "utk": "untuk",
    "sy": "saya",
    "aku": "saya",
    "gw": "saya",
    "gua": "saya",
    "trs": "terus",
    "trus": "terus",
    "dtg": "datang",
    "dateng": "datang",
    "smp": "sampai",
    "sampe": "sampai",
    "bkn": "bukan",
    "jgn": "jangan",
    "dr": "dari",
    "dlm": "dalam",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "org": "orang",
    "ori": "original",
    "seler": "seller",
    "rekomen": "recommended",
    "recomended": "recommended",
    "rekomended": "recommended",
    "mantab": "mantap",
    "mantul": "mantap",
    "bgus": "bagus",
    "bgs": "bagus",
    "jlk": "jelek",
    "mks": "terima kasih",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "trimakasih": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "ok": "oke",
    "okey": "oke",
    "pke": "pakai",
    "pake": "pakai",
    "brp": "berapa",
    "bbrp": "beberapa",
    "skrg": "sekarang",
    "lg": "lagi",
    "lgi": "lagi",
    "bener": "benar",
    "bnr": "benar",
    "bs": "bisa",
    "aj": "saja",
    "aja": "saja",
    "doang": "saja",
    "dpt": "dapat",
    "dapet": "dapat",
    "kwalitas": "kualitas",
    "kualitasny": "kualitasnya",
    "rapih": "rapi",
    "ancur": "hancur",
    "zonk": "kecewa",
    "zooonk": "kecewa",
}


def normalize_review(text: Any) -> str:
    """Membersihkan dan menormalisasi satu teks ulasan untuk input TF-IDF.

    Mengacu pada skenario P6 Agiputra & Unjung (2026):
    basic cleaning -> case folding -> normalisasi karakter berulang (>=3 -> 2)
    -> normalisasi singkatan/bahasa informal dengan mempertahankan kata negasi.
    """
    if text is None:
        return ""
    cleaned = str(text).replace("\uFFFD", " ")
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_HASHTAG_PATTERN.sub(" ", cleaned)
    cleaned = EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = CONTROL_CHARS_PATTERN.sub(" ", cleaned)

    # Case folding sebelum normalisasi leksikal
    cleaned = cleaned.lower()

    # Hapus angka dan tanda baca non-alfabet, lalu ringkas huruf berulang (>=3 jadi 2)
    cleaned = NON_ALNUM_SPACE_PATTERN.sub(" ", cleaned)
    cleaned = REPEATED_CHAR_PATTERN.sub(r"\1\1", cleaned)
    cleaned = MULTISPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    normalized_tokens: list[str] = []
    for token in cleaned.split():
        mapped = SLANG_NORMALIZATION_MAP.get(token, token)
        normalized_tokens.extend(mapped.split())

    return " ".join(normalized_tokens)


def extract_text_characteristics(raw_text: str) -> dict[str, Any]:
    """Mengekstrak hasil normalisasi P6, jumlah kata, dan kata negasi yang dipertahankan."""
    text = "" if raw_text is None else str(raw_text)
    normalized = normalize_review(text)
    raw_words = text.split()
    norm_words = normalized.split()
    negations_found = [w for w in norm_words if w in NEGATION_WORDS]

    return {
        "raw_word_count": len(raw_words),
        "normalized_text": normalized,
        "normalized_word_count": len(norm_words),
        "negation_words_found": negations_found,
    }
