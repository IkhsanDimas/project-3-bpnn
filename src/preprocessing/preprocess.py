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

from src.preprocessing.text_cleaner import SLANG_NORMALIZATION_MAP, normalize_review

RAW_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "PRDECT-ID Dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _detect_csv_separator(path: Path) -> str:
    """Mendeteksi pemisah kolom CSV (';' atau ',') dari baris header."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def run_preprocessing() -> dict[str, Any]:
    """Menjalankan seluruh pipeline preprocessing PRDECT-ID secara deterministik."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # [TAHAP 3 - POIN 1 & 2] Sumber Dataset Kredibel dan Pembacaan Data Mentah
    # --------------------------------------------------------------------------
    # Baris 56 sampai 71 di bawah ini bertugas memuat dataset publik PRDECT-ID
    # (Indonesian Product Reviews Dataset) yang dipublikasikan oleh Sutoyo et
    # al. (2022) pada jurnal Data in Brief Vol. 44 Art. 108554 (DOI:
    # 10.1016/j.dib.2022.108554) dari file lokal data/raw/PRDECT-ID Dataset.csv.
    # Fungsi _detect_csv_separator() terlebih dahulu mendeteksi pemisah kolom
    # titik koma (';') pada baris header agar pembacaan pandas berjalan akurat,
    # lalu memvalidasi bahwa kolom 'Customer Review' dan 'Sentiment' tersedia
    # sebelum mencatat statistik awal berupa 5.400 baris mentah, 11 kolom
    # atribut, serta jumlah missing value pada setiap kolom. Sebagai contoh,
    # baris pertama dataset berisi ulasan produk kategori Computers and Laptops
    # beserta label sentimen 'Positive'.
    # ==========================================================================
    sep = _detect_csv_separator(RAW_DATASET_PATH)
    df_raw = pd.read_csv(RAW_DATASET_PATH, sep=sep)

    required_cols = {"Customer Review", "Sentiment"}
    if not required_cols.issubset(df_raw.columns):
        raise ValueError(
            f"Kolom wajib {required_cols} tidak ditemukan pada {RAW_DATASET_PATH}. "
            f"Kolom terbaca: {df_raw.columns.tolist()}"
        )

    raw_rows = int(len(df_raw))
    raw_cols = df_raw.columns.tolist()
    missing_before = {col: int(cnt) for col, cnt in df_raw.isnull().sum().items()}
    sentiment_before = {
        str(k): int(v) for k, v in df_raw["Sentiment"].dropna().value_counts().items()
    }
    # --- Selesai Blok [TAHAP 3 - POIN 1 & 2] Sumber Dataset Kredibel ---

    # ==========================================================================
    # [TAHAP 3 - POIN 3 & 7] Seleksi Variabel Input dan Penanganan Missing Value
    # --------------------------------------------------------------------------
    # Baris 88 sampai 95 di bawah ini memilih hanya dua kolom dari sebelas kolom
    # dataset mentah, yaitu 'Customer Review' sebagai satu-satunya variabel
    # input mentah dan 'Sentiment' sebagai variabel target klasifikasi. Kolom
    # lain seperti 'Customer Rating' dan 'Emotion' sengaja dikecualikan untuk
    # mencegah kebocoran informasi (data leakage) karena saat prediksi nyata
    # pengguna hanya memasukkan teks ulasan. Selanjutnya dilakukan penanganan
    # missing value sebelum konversi tipe string untuk menyaring dua baris
    # dataset mentah yang kolom 'Sentiment'-nya kosong (NaN), sehingga jumlah
    # baris berlabel valid berkurang dari 5.400 menjadi 5.398 baris tanpa
    # memunculkan kelas palsu bernilai "nan".
    # ==========================================================================
    
    # ============================================
    # [BARIS 88-95] C. DATA PREPROCESSING - Penanganan Missing Value
    # Menghapus baris yang memiliki missing value (NaN) pada kolom 'Customer Review' 
    # dan 'Sentiment' untuk memastikan hanya data valid yang diproses
    # ============================================
    df = df_raw[["Customer Review", "Sentiment"]].copy()
    valid_mask = df["Customer Review"].notna() & df["Sentiment"].notna()
    df = df.loc[valid_mask].copy()

    df["Customer Review"] = df["Customer Review"].astype(str).str.strip()
    df["Sentiment"] = df["Sentiment"].astype(str).str.strip()
    df = df[(df["Customer Review"] != "") & (df["Sentiment"] != "")].copy()
    missing_target_removed = raw_rows - int(len(df))
    # --- Selesai Blok [TAHAP 3 - POIN 3 & 7] Seleksi Variabel & Missing Value ---

    # ==========================================================================
    # [TAHAP 3 - POIN 6] Validasi Variabel Target Klasifikasi
    # --------------------------------------------------------------------------
    # Baris 107 sampai 110 di bawah ini memastikan bahwa variabel target
    # 'Sentiment' yang akan diklasifikasikan oleh model BPNN benar-benar hanya
    # terdiri dari dua kelas biner yang sah, yaitu 'Negative' dan 'Positive'.
    # Jika terdapat label lain di luar dua kategori tersebut, proses dihentikan
    # dengan pesan error agar kualitas anotasi target tetap terjaga.
    # ==========================================================================
    allowed_labels = {"Negative", "Positive"}
    found_labels = set(df["Sentiment"].unique())
    if not found_labels.issubset(allowed_labels):
        raise ValueError(f"Label target tidak dikenali: {found_labels - allowed_labels}")
    # --- Selesai Blok [TAHAP 3 - POIN 6] Validasi Variabel Target ---

    # ==========================================================================
    # [TAHAP 3 - POIN 7] Pembersihan Teks P6 dan Penghapusan Data Duplikat
    # --------------------------------------------------------------------------
    # Baris 126 sampai 136 di bawah ini menerapkan fungsi normalize_review() ke
    # seluruh 5.398 ulasan untuk membersihkan URL, emoji, angka, dan tanda baca,
    # melakukan case folding, meringkas huruf berulang, serta menormalisasi
    # singkatan dengan kamus slang lokal 118 entri tanpa stopword removal dan
    # tanpa stemming (adaptasi skenario P6 Agiputra & Unjung, 2026). Setelah itu
    # dicek apakah ada ulasan yang menjadi kosong pasca-pembersihan (hasilnya 0
    # baris), lalu dihapus 151 baris duplikat berdasarkan kolom 'clean_review'
    # agar teks identik seperti "Bagus bgt!" dan "bagus banget" tidak terhitung
    # ganda, menyisakan tepat 5.247 baris bersih (2.733 Negative, 2.514 Positive).
    # ==========================================================================
    
    # ============================================
    # [BARIS 127] C. DATA PREPROCESSING - Data Cleaning
    # Pembersihan data teks menggunakan fungsi normalize_review() yang membersihkan
    # URL, emoji, angka, tanda baca, melakukan case folding, dan normalisasi slang
    # ============================================
    df["clean_review"] = df["Customer Review"].apply(normalize_review)

    empty_after_clean = int((df["clean_review"].str.len() == 0).sum())
    df = df[df["clean_review"].str.len() > 0].copy()

    # ============================================
    # [BARIS 133-135] C. DATA PREPROCESSING - Penanganan Data Duplikat
    # Menghapus data duplikat berdasarkan kolom 'clean_review' yang sudah dinormalisasi
    # agar teks yang identik tidak terhitung ganda
    # ============================================
    exact_text_dups = int(df["Customer Review"].str.lower().duplicated().sum())
    normalized_dups = int(df["clean_review"].duplicated().sum())
    df = df.drop_duplicates(subset=["clean_review"], keep="first").reset_index(drop=True)

    clean_rows = int(len(df))
    sentiment_after = {str(k): int(v) for k, v in df["Sentiment"].value_counts().items()}
    # --- Selesai Blok [TAHAP 3 - POIN 7] Pembersihan Teks & Deduplikasi ---

    # ==========================================================================
    # [TAHAP 3 - POIN 6] Encoding Variabel Target ke Nilai Numerik
    # --------------------------------------------------------------------------
    # Baris 149 sampai 151 di bawah ini mengonversi variabel target 'Sentiment'
    # dari format teks menjadi angka biner menggunakan LabelEncoder karena
    # jaringan syaraf Backpropagation hanya memproses nilai numerik. Berdasarkan
    # urutan alfabetis, kelas 'Negative' dipetakan menjadi 0 dan 'Positive'
    # dipetakan menjadi 1, lalu pemetaan tersebut disimpan ke label_mapping
    # agar dapat diterjemahkan kembali menjadi teks sentimen pada aplikasi web.
    # ==========================================================================
    
    # ============================================
    # [BARIS 157-159] C. DATA PREPROCESSING - Encoding Data Kategorikal
    # Mengonversi variabel target 'Sentiment' (Negative/Positive) menjadi nilai numerik
    # menggunakan LabelEncoder: Negative=0, Positive=1
    # ============================================
    label_encoder = LabelEncoder()
    df["sentiment_encoded"] = label_encoder.fit_transform(df["Sentiment"])
    label_mapping = {str(cls): int(idx) for idx, cls in enumerate(label_encoder.classes_)}
    # --- Selesai Blok [TAHAP 3 - POIN 6] Encoding Target ---

    # ==========================================================================
    # [TAHAP 3 - POIN 8] Pembagian Data Training (80%) dan Testing (20%)
    # --------------------------------------------------------------------------
    # Baris 166 sampai 177 di bawah ini membagi 5.247 data bersih menjadi 80%
    # data training (4.197 ulasan: 2.186 Negative, 2.011 Positive) dan 20% data
    # testing (1.050 ulasan: 547 Negative, 503 Positive) menggunakan teknik
    # stratified split dengan random_state=42. Pembagian dilakukan sebelum
    # proses fit TfidfVectorizer agar kosakata dan bobot IDF dari data uji tidak
    # bocor ke pelatihan, menghasilkan tepat 0 irisan teks bersih antara train
    # dan test. Selain itu, saat pelatihan MLPClassifier nanti, 10% data latih
    # juga disisihkan otomatis untuk validasi internal early stopping.
    # ==========================================================================
    
    # ============================================
    # [BARIS 174-181] C. DATA PREPROCESSING - Pembagian Data Training dan Testing
    # Membagi data menjadi 80% training dan 20% testing menggunakan stratified split
    # untuk mempertahankan proporsi kelas Negative dan Positive di kedua set
    # random_state=42 untuk reproducibility
    # ============================================
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["sentiment_encoded"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_test_overlap = len(
        set(train_df["clean_review"]).intersection(set(test_df["clean_review"]))
    )
    # --- Selesai Blok [TAHAP 3 - POIN 8] Pembagian Data Training & Testing ---

    # ==========================================================================
    # [TAHAP 3 - POIN 3, 4, 5] Ekstraksi 5.000 Fitur TF-IDF Unigram dan Bigram
    # --------------------------------------------------------------------------
    # Baris 208 sampai 221 di bawah ini mengonversi kolom teks bersih menjadi
    # vektor numerik berdimensi 5.000 (terdiri dari 2 kelompok fitur, yaitu
    # 2.115 fitur TF-IDF Unigram dan 2.885 fitur TF-IDF Bigram) dengan
    # parameter min_df=2, sublinear_tf=True, norm="l2", dan lowercase=False.
    # Fitur TF-IDF Unigram digunakan karena berdasarkan referensi penelitian
    # Agiputra & Unjung (2026) pada CEPAT Journal Vol. 5 No. 2 halaman 196
    # serta Febrina (2025) pada J-MendiKKom Vol. 2 No. 1 halaman 25, pembobotan
    # kata tunggal (seperti "bagus", "cepat", "rusak", "kecewa") efektif
    # menangkap kata kunci pembawa polaritas sentimen untuk JST Backpropagation.
    # Selanjutnya, fitur TF-IDF Bigram digunakan karena berdasarkan referensi
    # penelitian Agiputra & Unjung (2026) Section 3.4 Table 12, penambahan
    # pasangan dua kata berurutan (seperti "tidak bagus" atau "kurang memuaskan")
    # terbukti signifikan meningkatkan F1-score dibanding unigram saja (p =
    # 0.005682) karena mampu menangkap konteks frasa lokal dan negasi.
    #
    # Selain itu, parameter sublinear_tf=True (1 + log(tf)) dan normalisasi
    # vektor norm="l2" diterapkan untuk menyeragamkan skala vektor masukan
    # sebelum masuk ke neuron input BPNN, sejalan dengan prinsip umum pada
    # penelitian Saputra et al. (2026) di jurnal EXPLORER Vol. 6 No. 2 bahwa
    # penyamaan rentang skala fitur menjaga stabilitas pembaruan bobot dan
    # mempercepat konvergensi Backpropagation. Pada baris 217, fit_transform()
    # hanya dipanggil pada 4.197 ulasan training menghasilkan matriks (4197,
    # 5000), sedangkan baris 218 memanggil transform() pada 1.050 ulasan testing
    # memakai kosakata yang sama sehingga menghasilkan matriks (1050, 5000).
    # ==========================================================================
    
    # ============================================
    # [BARIS 216-225] C. DATA PREPROCESSING - Normalisasi/Standardisasi
    # Ekstraksi fitur TF-IDF dengan normalisasi L2 (norm="l2") dan sublinear_tf=True
    # untuk menyeragamkan skala vektor fitur sebelum masuk ke neural network
    # Menggunakan unigram dan bigram (ngram_range=(1,2)) dengan max 5000 fitur
    # ============================================
    tfidf_params = {
        "ngram_range": (1, 2),
        "max_features": 5000,
        "min_df": 2,
        "sublinear_tf": True,
        "norm": "l2",
        "lowercase": False,
    }
    vectorizer = TfidfVectorizer(**tfidf_params)
    X_train = vectorizer.fit_transform(train_df["clean_review"])
    X_test = vectorizer.transform(test_df["clean_review"])

    y_train = train_df["sentiment_encoded"].to_numpy(dtype=np.int64)
    y_test = test_df["sentiment_encoded"].to_numpy(dtype=np.int64)
    # --- Selesai Blok [TAHAP 3 - POIN 3, 4, 5] Ekstraksi Fitur TF-IDF ---

    # ==========================================================================
    # [TAHAP 3 - POIN 7] Penyimpanan Artefak Terproses dan Laporan Preprocessing
    # --------------------------------------------------------------------------
    # Baris 233 sampai 303 di bawah ini menyimpan seluruh dataset bersih dalam
    # format CSV, matriks sparse TF-IDF (.npz), array label (.npy), objek
    # vectorizer dan label_encoder ke artifacts/preprocessor.joblib agar dipakai
    # ulang secara identik oleh aplikasi Streamlit, serta menulis ringkasan
    # statistik audit ke data/processed/preprocessing_report.json.
    # ==========================================================================
    df.to_csv(PROCESSED_DIR / "clean_dataset.csv", index=False)
    train_df.to_csv(PROCESSED_DIR / "train_clean.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_clean.csv", index=False)

    sparse.save_npz(PROCESSED_DIR / "X_train_tfidf.npz", X_train)
    sparse.save_npz(PROCESSED_DIR / "X_test_tfidf.npz", X_test)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)

    unigram_count = sum(1 for term in vectorizer.vocabulary_ if " " not in term)
    bigram_count = sum(1 for term in vectorizer.vocabulary_ if " " in term)

    preprocessor_bundle = {
        "vectorizer": vectorizer,
        "label_encoder": label_encoder,
        "feature_count": int(X_train.shape[1]),
        "unigram_count": int(unigram_count),
        "bigram_count": int(bigram_count),
        "label_mapping": label_mapping,
    }
    joblib.dump(preprocessor_bundle, ARTIFACTS_DIR / "preprocessor.joblib")

    report = {
        "raw_dataset": "data/raw/PRDECT-ID Dataset.csv",
        "csv_separator": sep,
        "raw_rows": raw_rows,
        "raw_columns": raw_cols,
        "missing_before": missing_before,
        "missing_target_removed": int(missing_target_removed),
        "sentiment_before": sentiment_before,
        "empty_after_clean_removed": empty_after_clean,
        "exact_text_duplicates_detected": exact_text_dups,
        "normalized_duplicates_removed": normalized_dups,
        "clean_rows": clean_rows,
        "sentiment_after": sentiment_after,
        "split_ratio": "80% Training / 20% Testing (Stratified, random_state=42)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_distribution": {
            str(k): int(v) for k, v in train_df["Sentiment"].value_counts().items()
        },
        "test_distribution": {
            str(k): int(v) for k, v in test_df["Sentiment"].value_counts().items()
        },
        "train_test_clean_overlap": int(train_test_overlap),
        "slang_dictionary_size": int(len(SLANG_NORMALIZATION_MAP)),
        "tfidf_params": {
            "ngram_range": list(tfidf_params["ngram_range"]),
            "max_features": tfidf_params["max_features"],
            "min_df": tfidf_params["min_df"],
            "sublinear_tf": tfidf_params["sublinear_tf"],
            "norm": tfidf_params["norm"],
            "lowercase": tfidf_params["lowercase"],
        },
        "tfidf_feature_count": int(X_train.shape[1]),
        "unigram_count": int(unigram_count),
        "bigram_count": int(bigram_count),
        "label_mapping": label_mapping,
    }

    with (PROCESSED_DIR / "preprocessing_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("PREPROCESSING SELESAI")
    print(f"  Raw rows        : {raw_rows} (missing/invalid target dihapus: {missing_target_removed})")
    print(f"  Clean rows      : {clean_rows} ({normalized_dups} duplikat ternormalisasi dihapus)")
    print(f"  Split           : {len(train_df)} train / {len(test_df)} test (overlap={train_test_overlap})")
    print(f"  TF-IDF features : {X_train.shape[1]} ({unigram_count} unigram + {bigram_count} bigram)")
    print(f"  Slang map size  : {len(SLANG_NORMALIZATION_MAP)} entri")

    return report
    # --- Selesai Blok [TAHAP 3 - POIN 7] Penyimpanan Artefak & Laporan ---


if __name__ == "__main__":
    run_preprocessing()
