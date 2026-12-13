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

    # 1. Pengumpulan & pembacaan dataset mentah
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

    # 2. Seleksi kolom & penanganan missing value sebelum konversi tipe string
    # Hanya ambil Customer Review (teks ulasan) dan Sentiment (label target)
    # untuk mencegah data leakage dari kolom Customer Rating maupun Emotion.
    df = df_raw[["Customer Review", "Sentiment"]].copy()
    valid_mask = df["Customer Review"].notna() & df["Sentiment"].notna()
    df = df.loc[valid_mask].copy()

    df["Customer Review"] = df["Customer Review"].astype(str).str.strip()
    df["Sentiment"] = df["Sentiment"].astype(str).str.strip()
    df = df[(df["Customer Review"] != "") & (df["Sentiment"] != "")].copy()
    missing_target_removed = raw_rows - int(len(df))

    allowed_labels = {"Negative", "Positive"}
    found_labels = set(df["Sentiment"].unique())
    if not found_labels.issubset(allowed_labels):
        raise ValueError(f"Label target tidak dikenali: {found_labels - allowed_labels}")

    # 3. Pembersihan dan normalisasi teks (adaptasi skenario P6 Agiputra & Unjung, 2026)
    df["clean_review"] = df["Customer Review"].apply(normalize_review)

    empty_after_clean = int((df["clean_review"].str.len() == 0).sum())
    df = df[df["clean_review"].str.len() > 0].copy()

    # 4. Deteksi dan penghapusan duplikat berdasarkan teks bersih
    exact_text_dups = int(df["Customer Review"].str.lower().duplicated().sum())
    normalized_dups = int(df["clean_review"].duplicated().sum())
    df = df.drop_duplicates(subset=["clean_review"], keep="first").reset_index(drop=True)

    clean_rows = int(len(df))
    sentiment_after = {str(k): int(v) for k, v in df["Sentiment"].value_counts().items()}

    # 5. Encoding label target kategorikal (Negative -> 0, Positive -> 1)
    label_encoder = LabelEncoder()
    df["sentiment_encoded"] = label_encoder.fit_transform(df["Sentiment"])
    label_mapping = {str(cls): int(idx) for idx, cls in enumerate(label_encoder.classes_)}

    # 6. Pembagian data Training (80%) dan Testing (20%) secara stratified
    # Dilakukan SEBELUM fit TF-IDF untuk mencegah kebocoran informasi (data leakage).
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

    # 7. Ekstraksi fitur TF-IDF Unigram + Bigram dengan pembobotan sublinear TF & normalisasi L2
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

    # 8. Simpan dataset terproses dan artefak preprocessor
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


if __name__ == "__main__":
    run_preprocessing()
