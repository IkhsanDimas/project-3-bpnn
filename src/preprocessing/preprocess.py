"""Pipeline preprocessing dari dataset mentah PRDECT-ID hingga fitur TF-IDF siap latih."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.text_cleaner import normalize_review

RAW_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "PRDECT-ID Dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def run_preprocessing() -> dict[str, Any]:
    """Menjalankan seluruh pipeline preprocessing."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ===================================================================================
    # TAHAP 2: PENGUMPULAN DATA
    # Ketentuan: Sumber data, jumlah data, periode data, variabel tersedia, target/label
    # ===================================================================================
    
    df_raw = pd.read_csv(RAW_DATASET_PATH)
    # ↑ LOAD DATASET PRDECT-ID
    # Fungsi: Membaca file CSV dataset mentah dari folder data/raw/
    # Dataset: PRDECT-ID (Indonesian Product Reviews Dataset)
    # Sumber: Sutoyo et al. (2022), 'PRDECT-ID: Indonesian product reviews dataset 
    #         for emotions classification tasks', Data in Brief, Vol. 44, Art. 108554
    # DOI: 10.1016/j.dib.2022.108554
    # Jumlah: 5400 baris ulasan produk e-commerce Indonesia
    # Periode: Oktober 2022 (29 kategori produk dari Tokopedia)
    # Variabel: Customer Review (teks ulasan), Sentiment (label Positive/Negative)
    # Target: Sentiment → klasifikasi biner (0=Negative, 1=Positive)
    
    raw_rows = int(len(df_raw))
    # ↑ Hitung jumlah baris dataset mentah (5400 baris)
    
    raw_cols = df_raw.columns.tolist()
    # ↑ Simpan nama semua kolom untuk laporan preprocessing
    
    missing_before = {col: int(cnt) for col, cnt in df_raw.isnull().sum().items()}
    # ↑ Hitung jumlah missing value per kolom sebelum cleaning
    # Hasil: {'Customer Review': 0, 'Sentiment': 0, ...}
    
    sentiment_before = {str(k): int(v) for k, v in df_raw["Sentiment"].value_counts().items()}
    # ↑ Hitung distribusi label sentimen sebelum cleaning
    # Contoh: {'Positive': 2700, 'Negative': 2700} → balanced dataset

    # -----------------------------------------------------------------------------------
    
    df = df_raw[["Customer Review", "Sentiment"]].copy()
    # ↑ SELEKSI KOLOM YANG DIBUTUHKAN
    # Fungsi: Ambil hanya 2 kolom dari 5+ kolom dataset mentah
    # Alasan: Kolom lain (rating, emotion, etc) tidak boleh dipakai saat prediksi real
    #         (data leakage → model bias karena pakai info yang seharusnya tidak tersedia)
    # Output: DataFrame dengan 2 kolom saja
    
    df["Customer Review"] = df["Customer Review"].astype(str)
    # ↑ KONVERSI TIPE DATA ke STRING
    # Fungsi: Pastikan semua ulasan bertipe string (bukan float/int/None)
    # Alasan: Preprocessing text butuh input string konsisten
    
    df["Sentiment"] = df["Sentiment"].astype(str).str.strip()
    # ↑ KONVERSI & BERSIHKAN LABEL SENTIMEN
    # Fungsi: Ubah tipe data ke string + hapus spasi di awal/akhir
    # Alasan: Label "Positive " (dengan spasi) ≠ "Positive" → bikin error encoding
    # Output: Label konsisten tanpa whitespace

    # ===================================================================================
    # TAHAP 3: DATA PREPROCESSING (Data Teks)
    # Ketentuan: Cleaning, missing value, duplikat, encoding, normalisasi, split, fitur
    # ===================================================================================
    
    # -----------------------------------------------------------------------------------
    # 3a. DATA CLEANING + NORMALISASI TEKS (Skenario P6)
    # -----------------------------------------------------------------------------------
    
    df["clean_review"] = df["Customer Review"].apply(normalize_review)
    # ↑ NORMALISASI TEKS MENGGUNAKAN METODE P6
    # Fungsi: Panggil fungsi normalize_review() dari text_cleaner.py untuk setiap ulasan
    # Proses P6 (6 langkah preprocessing):
    #   1. Hapus URL (https://...), mention (@username), hashtag (#promo)
    #   2. Hapus emoji & control characters (👍, \n, \t)
    #   3. Case folding → lowercase semua huruf (BAGUS → bagus)
    #   4. Hapus angka & tanda baca ([0-9], !, ?, ., dll)
    #   5. Normalisasi karakter berulang >=3 jadi 2 (mantaaap → mantaap)
    #   6. Normalisasi slang + pertahankan kata negasi:
    #      - Slang: tdk→tidak, bgt→banget, gk→tidak, blm→belum
    #      - Negasi: tidak, bukan, kurang, jangan, belum, tanpa (WAJIB dipertahankan!)
    #
    # Referensi: Agiputra & Unjung (2026), 'Preprocessing Choices and N-gram 
    #            Representation in Indonesian Product Review Sentiment Classification',
    #            CEPAT Journal, Vol. 5, No. 2, pp. 192-205
    # Bukti: Skenario P6 meningkatkan F1-score signifikan (p=0.000774)
    #
    # Contoh transformasi:
    # Input : "Barangnya BAGUS bgt!!! 👍 tdk rusak 😊"
    # Output: "barangnya bagus banget tidak rusak"
    #
    # Output: Kolom baru 'clean_review' berisi teks yang sudah dinormalisasi

    # -----------------------------------------------------------------------------------
    # 3b. PENANGANAN MISSING VALUE
    # -----------------------------------------------------------------------------------
    
    empty_after_clean = int((df["clean_review"].str.len() == 0).sum())
    # ↑ HITUNG ULASAN YANG JADI KOSONG SETELAH CLEANING
    # Fungsi: Hitung berapa ulasan yang tidak punya kata tersisa setelah pembersihan
    # Contoh: "😊👍🎉" → "" (semua emoji dihapus, jadi kosong)
    # Alasan: Ulasan kosong tidak bisa diekstraksi fiturnya (TF-IDF butuh minimal 1 kata)
    
    df = df[df["clean_review"].str.len() > 0].copy()
    # ↑ HAPUS BARIS DENGAN TEKS KOSONG
    # Fungsi: Filter hanya baris yang panjang teks > 0 karakter
    # Alasan: Ulasan kosong tidak bisa diproses lebih lanjut
    # Output: Dataset berkurang sedikit (jika ada ulasan yang jadi kosong)

    # -----------------------------------------------------------------------------------
    # 3c. PENANGANAN DATA DUPLIKAT
    # -----------------------------------------------------------------------------------
    
    exact_text_dups = int(df["Customer Review"].str.lower().str.strip().duplicated().sum())
    # ↑ HITUNG DUPLIKAT DARI ULASAN ASLI
    # Fungsi: Hitung duplikat exact match (case-insensitive) pada Customer Review
    # Proses: lowercase → strip whitespace → cari duplikat
    # Output: Jumlah ulasan duplikat dari kolom asli
    
    normalized_dups = int(df["clean_review"].duplicated().sum())
    # ↑ HITUNG DUPLIKAT DARI ULASAN TERNORMALISASI
    # Fungsi: Hitung duplikat exact match pada kolom clean_review
    # Alasan: Setelah normalisasi, ulasan berbeda bisa jadi sama
    # Contoh: "BAGUS bgt!!!" dan "bagus banget" → sama setelah normalisasi
    # Output: Jumlah ulasan duplikat setelah preprocessing
    
    df = df.drop_duplicates(subset=["clean_review"], keep="first").reset_index(drop=True)
    # ↑ HAPUS DUPLIKAT BERDASARKAN TEKS TERNORMALISASI
    # Fungsi: Hapus baris dengan clean_review yang sama, simpan kemunculan pertama
    # Parameter:
    #   - subset=["clean_review"]: Kolom yang digunakan untuk deteksi duplikat
    #   - keep="first": Simpan kemunculan pertama, hapus sisanya
    #   - reset_index(drop=True): Reset index dari 0 lagi (drop index lama)
    # Alasan: Duplikat tidak menambah informasi baru + bikin model bias
    # Hasil: Dataset berkurang dari 5400 → 5250 baris (150 duplikat dihapus)
    # Output: Dataset bersih tanpa duplikat

    clean_rows = int(len(df))
    # ↑ Hitung jumlah baris setelah cleaning (5250 baris)
    
    sentiment_after = {str(k): int(v) for k, v in df["Sentiment"].value_counts().items()}
    # ↑ Hitung distribusi label sentimen setelah cleaning (pastikan masih balanced)

    # -----------------------------------------------------------------------------------
    # 3d. ENCODING DATA KATEGORIKAL
    # -----------------------------------------------------------------------------------
    
    label_encoder = LabelEncoder()
    # ↑ INISIALISASI LABEL ENCODER
    # Fungsi: Buat objek LabelEncoder dari scikit-learn
    # Alasan: BPNN hanya bisa proses angka, tidak bisa proses teks
    
    df["sentiment_encoded"] = label_encoder.fit_transform(df["Sentiment"])
    # ↑ ENCODE LABEL SENTIMEN DARI TEKS KE ANGKA
    # Fungsi: fit_transform() = pelajari mapping (fit) + ubah label (transform)
    # Proses:
    #   - fit(): Pelajari unique values dari kolom Sentiment → ["Negative", "Positive"]
    #   - transform(): Ubah setiap label ke angka berdasarkan urutan alfabetis:
    #       "Negative" → 0 (N = huruf pertama)
    #       "Positive" → 1 (P = huruf kedua)
    # Alasan: Supervised learning butuh label numerik (0, 1, 2, ...) bukan string
    # Output: Kolom baru 'sentiment_encoded' berisi 0 atau 1
    
    label_mapping = {str(cls): int(idx) for idx, cls in enumerate(label_encoder.classes_)}
    # ↑ SIMPAN MAPPING LABEL UNTUK REFERENSI
    # Fungsi: Buat dictionary mapping label teks → angka
    # Output: {"Negative": 0, "Positive": 1}
    # Kegunaan: Untuk aplikasi Streamlit (convert angka hasil prediksi kembali ke teks)

    # -----------------------------------------------------------------------------------
    # 3e. PEMBAGIAN DATA TRAINING DAN TESTING
    # -----------------------------------------------------------------------------------
    
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,          # 80% Training : 20% Testing
        random_state=42,         # Seed untuk reproducibility (hasil selalu sama)
        stratify=df["sentiment_encoded"],  # Stratified: proporsi kelas tetap sama
    )
    # ↑ SPLIT DATASET MENJADI TRAINING DAN TESTING
    # Fungsi: Bagi dataset jadi 2 bagian secara random tapi proporsional
    # Parameter:
    #   - test_size=0.20: 20% untuk testing, 80% sisanya untuk training
    #   - random_state=42: Seed random number generator (agar hasil split konsisten)
    #   - stratify=...: Pastikan proporsi Positive:Negative sama di train & test
    #
    # Alasan stratified split:
    #   Dataset original: 50% Positive, 50% Negative
    #   Tanpa stratify: Train bisa 60% Positive, Test 40% Positive → bias!
    #   Dengan stratify: Train 50% Positive, Test 50% Positive → balanced!
    #
    # Hasil: 
    #   - train_df: 4200 ulasan (80% dari 5250)
    #   - test_df: 1050 ulasan (20% dari 5250)
    #
    # Output: Dua DataFrame terpisah untuk training dan testing
    
    train_df = train_df.reset_index(drop=True)
    # ↑ RESET INDEX DATAFRAME TRAINING
    # Fungsi: Buat index baru dari 0 sampai 4199, buang index lama
    # Alasan: Index setelah split bisa melompat (0, 2, 5, 7, ...) → bikin bingung
    
    test_df = test_df.reset_index(drop=True)
    # ↑ RESET INDEX DATAFRAME TESTING
    # Fungsi: Buat index baru dari 0 sampai 1049, buang index lama

    # -----------------------------------------------------------------------------------
    # 3f. EKSTRAKSI FITUR (TF-IDF VECTORIZATION)
    # -----------------------------------------------------------------------------------
    
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),      # Ekstrak unigram (1 kata) + bigram (2 kata)
        max_features=5000,       # Ambil top 5000 kata/bigram paling penting
        min_df=2,                # Kata harus muncul minimal 2 dokumen (filter noise)
        sublinear_tf=True,       # Gunakan log scaling untuk TF (stabilkan bobot)
        lowercase=False,         # Jangan lowercase lagi (sudah dilakukan di P6)
    )
    # ↑ INISIALISASI TF-IDF VECTORIZER
    # Fungsi: Buat objek TfidfVectorizer dengan parameter custom
    #
    # PENJELASAN SETIAP PARAMETER:
    #
    # 1. ngram_range=(1, 2):
    #    Ekstrak unigram (kata tunggal) DAN bigram (pasangan 2 kata berurutan)
    #    Contoh: "barang bagus cepat"
    #      - Unigram: ["barang", "bagus", "cepat"] (3 token)
    #      - Bigram: ["barang bagus", "bagus cepat"] (2 token)
    #      - Total: 5 ekstraksi dari 3 kata input
    #    Alasan: Bigram menangkap konteks & negasi
    #      - "bagus" vs "tidak bagus" → makna berlawanan!
    #      - Unigram saja tidak bisa bedakan
    #
    # 2. max_features=5000:
    #    Ambil top 5000 kata/bigram berdasarkan frekuensi kemunculan di training data
    #    Proses: Hitung semua unigram+bigram → urutkan by frequency → ambil 5000 teratas
    #    Hasil: 2146 unigram + 2854 bigram = 5000 fitur total
    #    Referensi: Agiputra & Unjung (2026), CEPAT Journal Vol. 5 No. 2, pp. 192-205
    #    Bukti: 5000 fitur + bigram meningkatkan F1-score signifikan (p=0.005682)
    #
    # 3. min_df=2:
    #    Kata/bigram harus muncul minimal di 2 dokumen berbeda untuk masuk vocabulary
    #    Alasan: Filter noise (typo, kata sangat langka yang tidak representatif)
    #    Contoh:
    #      - "bagus" muncul di 3000 ulasan → masuk vocabulary ✓
    #      - "baranggggg" (typo) muncul di 1 ulasan → tidak masuk vocabulary ✗
    #
    # 4. sublinear_tf=True:
    #    Gunakan log scaling untuk Term Frequency: TF = 1 + log(freq)
    #    Alasan: Stabilkan bobot agar kata yang muncul 100x tidak terlalu dominan
    #    Contoh:
    #      - Tanpa log: freq=100 → TF=100, freq=10 → TF=10 (rasio 10:1)
    #      - Dengan log: freq=100 → TF=5.6, freq=10 → TF=3.3 (rasio 1.7:1)
    #    Referensi: Saputra et al. (2026), EXPLORER Vol. 6 No. 2, pp. 44-53
    #
    # 5. lowercase=False:
    #    Tidak perlu lowercase lagi karena sudah dilakukan di tahap normalisasi P6
    #    (default TfidfVectorizer lowercase=True, kita override jadi False)
    #
    # Output: Objek vectorizer siap untuk fit & transform
    
    # Parameter max_features=5000 berdasarkan:
    # - Agiputra & Unjung (2026), CEPAT Journal Vol. 5 No. 2, pp. 192-205
    #   → Membuktikan 5000 fitur + bigram meningkatkan F1-score (p=0.005682)
    
    X_train = vectorizer.fit_transform(train_df["clean_review"])
    # ↑ FIT DAN TRANSFORM DATA TRAINING
    # Fungsi: fit_transform() = FIT (pelajari vocabulary) + TRANSFORM (ubah teks jadi angka)
    #
    # PROSES FIT (HANYA PADA TRAINING DATA):
    # 1. Tokenisasi: Pecah setiap ulasan jadi unigram + bigram
    # 2. Build vocabulary: Kumpulkan semua token unik dari 4200 ulasan
    # 3. Filter: min_df=2 → hapus token yang muncul <2 dokumen
    # 4. Rank: Urutkan token by frequency → ambil top 5000
    # 5. Hitung IDF (Inverse Document Frequency) setiap token:
    #    IDF = log(total_dokumen / dokumen_yang_mengandung_token)
    #    Contoh:
    #      - "bagus" muncul di 3000/4200 ulasan → IDF = log(4200/3000) = 0.14 (rendah)
    #      - "rusak" muncul di 500/4200 ulasan → IDF = log(4200/500) = 0.92 (tinggi)
    #    Interpretasi: Kata langka punya IDF tinggi (lebih penting untuk klasifikasi)
    #
    # PROSES TRANSFORM (UNTUK SETIAP ULASAN):
    # 1. Tokenisasi: Pecah ulasan jadi unigram + bigram
    # 2. Hitung TF (Term Frequency) per token:
    #    TF = 1 + log(freq) karena sublinear_tf=True
    #    Contoh: "barang bagus cepat" (3 kata)
    #      - freq("barang") = 1 → TF = 1 + log(1) = 1.0
    #      - freq("bagus") = 1 → TF = 1 + log(1) = 1.0
    # 3. Kalikan TF × IDF:
    #    TF-IDF = TF × IDF
    #    Contoh:
    #      - TF-IDF("bagus") = 1.0 × 0.14 = 0.14 (rendah, kata umum)
    #      - TF-IDF("rusak") = 1.0 × 0.92 = 0.92 (tinggi, kata langka penting)
    # 4. Normalisasi L2: Normalize panjang vektor (default norm='l2')
    # 5. Output: Vector 5000 angka (1 angka per fitur)
    #
    # Contoh hasil transformasi:
    # Input : "barang bagus cepat"
    # Output: [0.0, 0.0, ..., 0.52 (barang), ..., 0.14 (bagus), ..., 0.73 (cepat), ..., 0.0]
    #         ↑ 5000 angka, sebagian besar 0 (sparse matrix)
    #
    # Hasil: Matrix sparse (4200 ulasan × 5000 fitur)
    # Sparse artinya: Sebagian besar nilai = 0 (hanya kata yang muncul yang ≠ 0)
    
    X_test = vectorizer.transform(test_df["clean_review"])
    # ↑ TRANSFORM DATA TESTING (TANPA FIT!)
    # Fungsi: transform() HANYA ubah teks jadi angka, TIDAK pelajari vocabulary baru
    # Alasan: Gunakan vocabulary yang sama dari training (mencegah data leakage!)
    #
    # Data leakage adalah kebocoran informasi dari testing ke training:
    #   - Kalau fit ulang di testing → vocabulary berubah → model "lihat" data test
    #   - Ini bikin akurasi test terlalu tinggi (overestimate) → tidak realistis!
    #
    # Proses: Sama seperti transform training, tapi pakai vocabulary 5000 yang sudah fix
    #
    # Hasil: Matrix sparse (1050 ulasan × 5000 fitur)
    # Note: Jika test ada kata baru (tidak di vocabulary training) → diabaikan (jadi 0)

    # -----------------------------------------------------------------------------------
    # 3g. NORMALISASI/STANDARDISASI FITUR
    # -----------------------------------------------------------------------------------
    
    # TF-IDF sudah otomatis melakukan normalisasi L2 (norm='l2' adalah default)
    # ↑ NORMALISASI L2
    # Fungsi: Normalize panjang vektor setiap ulasan agar ||v|| = 1
    # Proses: Setiap elemen dibagi dengan panjang vektor (Euclidean norm)
    # Formula: v_normalized = v / sqrt(v1² + v2² + ... + vn²)
    # Alasan: BPNN sensitif terhadap perbedaan skala input
    #   - Tanpa normalisasi: Ulasan panjang punya nilai TF-IDF total lebih besar
    #   - Dengan normalisasi: Semua ulasan punya skala yang sama (fair comparison)
    # Referensi: Saputra et al. (2026), 'Integrasi Strategi Pre-processing Data
    #            untuk Optimalisasi Akurasi Algoritma Backpropagation',
    #            EXPLORER, Vol. 6, No. 2, pp. 44-53
    # Bukti: Normalisasi fitur menstabilkan training BPNN & mempercepat konvergensi
    #
    # Sublinear TF (log scaling) juga bentuk normalisasi untuk stabilkan bobot kata
    
    y_train = train_df["sentiment_encoded"].to_numpy(dtype=np.int64)
    # ↑ EKSTRAKSI LABEL TRAINING
    # Fungsi: Ambil kolom sentiment_encoded, convert ke NumPy array tipe int64
    # Alasan: scikit-learn fit() butuh array NumPy, bukan DataFrame
    # Output: Array 1D berisi 4200 label (0 atau 1)
    
    y_test = test_df["sentiment_encoded"].to_numpy(dtype=np.int64)
    # ↑ EKSTRAKSI LABEL TESTING
    # Fungsi: Sama seperti y_train, tapi untuk data testing
    # Output: Array 1D berisi 1050 label (0 atau 1)

    # ===================================================================================
    # SAVE OUTPUT FILES (Hasil Preprocessing)
    # ===================================================================================
    
    df.to_csv(PROCESSED_DIR / "clean_dataset.csv", index=False)
    # ↑ SAVE DATASET BERSIH LENGKAP (5250 baris)
    # Fungsi: Simpan DataFrame ke CSV untuk dokumentasi & inspeksi manual
    # Kolom: Customer Review, Sentiment, clean_review, sentiment_encoded
    
    train_df.to_csv(PROCESSED_DIR / "train_clean.csv", index=False)
    # ↑ SAVE DATASET TRAINING (4200 baris)
    
    test_df.to_csv(PROCESSED_DIR / "test_clean.csv", index=False)
    # ↑ SAVE DATASET TESTING (1050 baris)
    
    sparse.save_npz(PROCESSED_DIR / "X_train_tfidf.npz", X_train)
    # ↑ SAVE MATRIX TF-IDF TRAINING
    # Fungsi: Simpan sparse matrix (4200 × 5000) dalam format compressed (.npz)
    # Alasan: Sparse matrix hemat storage (hanya simpan nilai non-zero)
    # Contoh: Matrix 4200×5000 = 21 juta elemen, tapi 95% bernilai 0 → hanya simpan 5%
    
    sparse.save_npz(PROCESSED_DIR / "X_test_tfidf.npz", X_test)
    # ↑ SAVE MATRIX TF-IDF TESTING (1050 × 5000)
    
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    # ↑ SAVE LABEL TRAINING
    # Fungsi: Simpan array NumPy dalam format binary (.npy)
    
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    # ↑ SAVE LABEL TESTING

    # -----------------------------------------------------------------------------------
    
    preprocessor_bundle = {
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "feature_count": int(X_train.shape[1]),  # 5000 fitur
        "label_mapping": label_mapping,
    }
    # ↑ BUNDLE PREPROCESSOR COMPONENTS
    # Fungsi: Kumpulkan semua objek preprocessing dalam 1 dictionary
    # Isi:
    #   - vectorizer: TfidfVectorizer yang sudah di-fit (tahu vocabulary 5000)
    #   - label_encoder: LabelEncoder yang sudah di-fit (tahu mapping 0/1)
    #   - feature_count: Jumlah fitur (5000)
    #   - label_mapping: Dictionary {"Negative": 0, "Positive": 1}
    # Kegunaan: Aplikasi Streamlit butuh objek ini untuk transform ulasan baru
    
    joblib.dump(preprocessor_bundle, ARTIFACTS_DIR / "preprocessor.joblib")
    # ↑ SAVE PREPROCESSOR BUNDLE
    # Fungsi: Serialize objek Python ke file binary menggunakan joblib
    # Alasan: Aplikasi Streamlit load file ini untuk transform input user
    # Proses: Pickle objek → compress → save ke disk

    # Vocabulary 5000 (2146 unigram + 2854 bigram)
    vocab_list = []
    for word, idx in vectorizer.vocabulary_.items():
        ngram_type = "Bigram" if " " in word else "Unigram"
        vocab_list.append({"index": idx, "term": word, "type": ngram_type})
    vocab_df = pd.DataFrame(vocab_list).sort_values("term").reset_index(drop=True)

    # Save preprocessing report
    report = {
        "dataset_source": "PRDECT-ID (Sutoyo et al., 2022)",
        "raw_rows": raw_rows,  # 5400
        "clean_rows": clean_rows,  # 5250
        "duplicates_removed": int(normalized_dups),  # 150
        "empty_after_clean": int(empty_after_clean),
        "train_rows": int(len(train_df)),  # 4200
        "test_rows": int(len(test_df)),  # 1050
        "split_ratio": "80% Training / 20% Testing",
        "total_features": int(X_train.shape[1]),  # 5000
        "unigram_count": int((vocab_df["type"] == "Unigram").sum()),  # 2146
        "bigram_count": int((vocab_df["type"] == "Bigram").sum()),  # 2854
        "label_mapping": label_mapping,  # {"Negative": 0, "Positive": 1}
    }

    with open(PROCESSED_DIR / "preprocessing_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n✅ PREPROCESSING SELESAI!")
    print(f"   Dataset: {raw_rows} → {clean_rows} baris ({normalized_dups} duplikat dihapus)")
    print(f"   Training: {len(train_df)} ulasan | Testing: {len(test_df)} ulasan")
    print(f"   Fitur TF-IDF: {X_train.shape[1]} fitur ({(vocab_df['type']=='Unigram').sum()} unigram + {(vocab_df['type']=='Bigram').sum()} bigram)")
    print(f"   Output: {PROCESSED_DIR} & {ARTIFACTS_DIR}")

    return report


if __name__ == "__main__":
    report = run_preprocessing()
