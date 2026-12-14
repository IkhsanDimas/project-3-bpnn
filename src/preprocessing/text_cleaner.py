"""Fungsi pembersihan, normalisasi teks ulasan, dan ekstraksi statistik karakteristik teks."""

from __future__ import annotations

import re
from typing import Any

# ==============================================================================
# [TAHAP 3 - POIN 7] Pola Pembersihan Teks Awal (Basic Cleaning)
# ------------------------------------------------------------------------------
# Baris 22 sampai 38 di bawah ini menyiapkan pola ekspresi reguler (regex) yang
# dikompilasi satu kali agar proses pembersihan teks berjalan cepat dan seragam.
# Pola-pola ini bertugas membuang tautan web (URL), mention (@akun), hashtag
# (#promo), emoji Unicode, karakter kontrol seperti tab atau baris baru, serta
# karakter selain huruf alfabet. Selain itu, pola REPEATED_CHAR_PATTERN meringkas
# huruf yang diulang tiga kali atau lebih menjadi dua huruf agar variasi ejaan
# ekspresif dapat ditekan tanpa mengubah bentuk dasar kata secara berlebihan.
# Sebagai contoh, kalimat "Cek https://toko.id mantaaap 👍!!!" akan dibersihkan
# dari tautan, emoji, dan tanda seru sehingga kata "mantaaap" diringkas menjadi
# "mantaap" sebelum dicocokkan dengan kamus normalisasi.
# ==============================================================================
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
# --- Selesai Blok [TAHAP 3 - POIN 7] Pola Pembersihan Teks Awal ---


# ==============================================================================
# [TAHAP 3 - POIN 3, 4, 5, 7] Pelestarian Kata Negasi dan Kamus Normalisasi Slang
# ------------------------------------------------------------------------------
# Baris 63 sampai 184 di bawah ini mendefinisikan daftar kata negasi serta kamus
# normalisasi singkatan ulasan e-commerce Indonesia berisi 118 entri. Aturan
# pelestarian kata negasi ("tidak", "bukan", "kurang", "jangan", "belum", dan
# "tanpa") digunakan karena berdasarkan referensi penelitian Agiputra & Unjung
# (2026) pada CEPAT Journal Vol. 5 No. 2 halaman 195, menghapus kata negasi
# sebagai stopword justru membalik arah sentimen kalimat, misalnya "tidak bagus"
# akan terbaca menjadi "bagus". Prinsip bahwa penghapusan kata fungsional secara
# agresif dapat merusak makna konteks juga didukung oleh penelitian Solihin,
# Utomo, & Barkah (2026) pada JINITA Vol. 8 No. 1 halaman 179.
#
# Selanjutnya, kamus SLANG_NORMALIZATION_MAP disusun secara terkurasi untuk
# menormalisasi kata tidak baku yang dominan muncul di dataset PRDECT-ID,
# sekaligus menjembatani keterbatasan kamus lokal dibanding kamus Twitter
# new_kamusalay pada jurnal acuan. Sebagai contoh, kata "tdk", "gk", dan "gak"
# disatukan menjadi "tidak", kata "gaada" diubah menjadi "tidak ada" agar makna
# negasinya tetap tertangkap, serta kata "mantabb" dan "mantaap" dinormalisasi
# menjadi kata baku "mantap".
# ==============================================================================
NEGATION_WORDS = {"tidak", "bukan", "kurang", "jangan", "belum", "tanpa"}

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
    "gaada": "tidak ada",
    "gakda": "tidak ada",
    "gkda": "tidak ada",
    "blm": "belum",
    "blum": "belum",
    "belom": "belum",
    "krg": "kurang",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "uda": "sudah",
    "yg": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "bgt": "banget",
    "bngt": "banget",
    "bgtu": "begitu",
    "cpt": "cepat",
    "cepet": "cepat",
    "cepett": "cepat",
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
    "nyampe": "sampai",
    "bkn": "bukan",
    "jgn": "jangan",
    "dr": "dari",
    "dlm": "dalam",
    "klo": "kalau",
    "kl": "kalau",
    "kalo": "kalau",
    "klw": "kalau",
    "org": "orang",
    "ori": "original",
    "seler": "seller",
    "rekomen": "recommended",
    "recomended": "recommended",
    "rekomended": "recommended",
    "mantab": "mantap",
    "mantabb": "mantap",
    "mantaap": "mantap",
    "mantul": "mantap",
    "bgus": "bagus",
    "bgs": "bagus",
    "baguss": "bagus",
    "jlk": "jelek",
    "mks": "terima kasih",
    "mksh": "terima kasih",
    "makasih": "terima kasih",
    "trimakasih": "terima kasih",
    "trims": "terima kasih",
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
    "jg": "juga",
    "jd": "jadi",
    "jdi": "jadi",
    "pdhl": "padahal",
    "lgsg": "langsung",
    "hrs": "harus",
    "smoga": "semoga",
    "emg": "memang",
    "bnyk": "banyak",
    "msh": "masih",
    "gmn": "bagaimana",
    "knp": "kenapa",
    "kmrn": "kemarin",
    "gt": "gitu",
    "kasi": "kasih",
    "ngasih": "kasih",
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
# --- Selesai Blok [TAHAP 3 - POIN 3, 4, 5, 7] Negasi & Kamus Slang ---


# ==============================================================================
# [TAHAP 3 - POIN 7] Fungsi Normalisasi Teks Ulasan (Adaptasi Skenario P6)
# ------------------------------------------------------------------------------
# Baris 202 sampai 226 di bawah ini menjalankan seluruh rangkaian pembersihan
# satu teks ulasan sebelum diekstraksi oleh TF-IDF. Teks terlebih dahulu
# dibersihkan dari URL, mention, hashtag, emoji, dan karakter kontrol, lalu
# diubah menjadi huruf kecil (case folding), dibersihkan dari angka dan tanda
# baca, diringkas huruf berulangnya, dan dipetakan melalui kamus slang tanpa
# menghapus stopword maupun stemming sesuai temuan skenario P6 pada penelitian
# Agiputra & Unjung (2026). Sebagai contoh, kalimat mentah "Barangnya BAGUSss
# bgt!!! 👍 tdk rusak 😊" akan berubah menjadi "barangnya baguss banget tidak
# rusak", sedangkan kalimat "mantaap bgt gaada cacat" menjadi "mantap banget
# tidak ada cacat".
# ==============================================================================
def normalize_review(text: Any) -> str:
    """Membersihkan dan menormalisasi satu teks ulasan untuk input TF-IDF."""
    if text is None:
        return ""
    cleaned = str(text).replace("\uFFFD", " ")
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_HASHTAG_PATTERN.sub(" ", cleaned)
    cleaned = EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = CONTROL_CHARS_PATTERN.sub(" ", cleaned)

    cleaned = cleaned.lower()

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
# --- Selesai Blok [TAHAP 3 - POIN 7] Fungsi normalize_review ---


# ==============================================================================
# [TAHAP 3 - POIN 3 & TAHAP 8] Inspeksi Karakteristik Teks pada Aplikasi
# ------------------------------------------------------------------------------
# Baris 243 sampai 256 di bawah ini mengekstrak ringkasan teks hasil normalisasi,
# jumlah kata sebelum dan sesudah pembersihan, serta daftar kata negasi yang
# terdeteksi pada ulasan. Nilai statistik ini digunakan semata-mata untuk
# transparansi tampilan pada antarmuka aplikasi web Streamlit dan tidak
# dimasukkan sebagai kolom fitur tambahan ke jaringan saraf BPNN, karena input
# model BPNN sepenuhnya berupa 5.000 bobot TF-IDF Unigram dan Bigram. Sebagai
# contoh, input "Kualitas tdk sesuai, kurang memuaskan" menghasilkan
# raw_word_count=5, normalized_word_count=5, dan negation_words_found=['tidak',
# 'kurang'].
# ==============================================================================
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
# --- Selesai Blok [TAHAP 3 - POIN 3 & TAHAP 8] extract_text_characteristics ---
