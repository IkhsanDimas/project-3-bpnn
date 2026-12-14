"""Lapisan inferensi untuk klasifikasi sentimen ulasan produk e-commerce berbasis BPNN."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.config_loader import find_existing_artifact
from src.preprocessing.text_cleaner import extract_text_characteristics


@lru_cache(maxsize=4)
def _load_joblib_cached(path_str: str, mtime_ns: int) -> Any:
    """Memuat artefak joblib dan melakukan cache berdasarkan path dan waktu modifikasi."""
    del mtime_ns
    return joblib.load(path_str)


def _load_artifact(path: Path) -> Any:
    """Memuat artefak dengan validasi mtime agar perubahan model selalu terbaca."""
    stat = path.stat()
    return _load_joblib_cached(str(path), stat.st_mtime_ns)


@dataclass
class PredictionResult:
    """Hasil prediksi terstruktur beserta rincian teks ternormalisasi dan fitur TF-IDF aktif."""

    prediction_label: str
    raw_prediction: int
    probabilities: dict[str, float] | None
    model_source: str
    text_stats: dict[str, Any]
    top_tfidf_terms: list[dict[str, Any]]
    matched_vocab_count: int
    total_vocab_count: int


def _map_class_label(raw_value: Any, class_labels: dict[str, str], label_encoder: Any = None) -> str:
    """Memetakan nilai kelas numerik ke nama label sentimen."""
    if label_encoder is not None:
        try:
            return str(label_encoder.inverse_transform([int(raw_value)])[0])
        except Exception:
            pass
    return class_labels.get(str(raw_value), str(raw_value))


def _extract_top_tfidf_terms(vectorizer: Any, vector_row: Any, top_n: int = None) -> list[dict[str, Any]]:
    """Mengambil daftar unigram dan bigram aktif dengan bobot TF-IDF tertinggi pada ulasan."""
    coo = vector_row.tocoo()
    if coo.nnz == 0:
        return []
    feature_names = vectorizer.get_feature_names_out()
    pairs = sorted(
        zip(coo.col, coo.data),
        key=lambda item: item[1],
        reverse=True,
    )
    if top_n is not None:
        pairs = pairs[:top_n]
    return [
        {
            "Term": str(feature_names[col_idx]),
            "N-gram": "Bigram" if " " in str(feature_names[col_idx]) else "Unigram",  # Spasi = bigram
            "Index": int(col_idx),
            "TF-IDF": round(float(weight), 4),
        }
        for col_idx, weight in pairs
    ]


def predict_review(raw_review: str, features_cfg: dict[str, Any]) -> PredictionResult:
    """Memproses ulasan mentah dan memprediksi sentimennya menggunakan model BPNN terlatih."""
    model_path = find_existing_artifact("best_model")
    preprocessor_path = find_existing_artifact("preprocessor")

    if preprocessor_path is None or model_path is None:
        raise FileNotFoundError(
            "Artefak model belum lengkap di folder artifacts/. "
            "Jalankan `python src/preprocessing/preprocess.py` dan `python src/modeling/train_bpnn.py`."
        )

    # ==========================================================================
    # [TAHAP 3 - POIN 7] Normalisasi Teks Input Pengguna di Aplikasi
    # --------------------------------------------------------------------------
    # Baris 99 sampai 100 di bawah ini membersihkan dan menormalisasi satu
    # ulasan mentah yang diketikkan pengguna pada antarmuka web Streamlit.
    # Teks tersebut dilewatkan melalui extract_text_characteristics() sehingga
    # mengalami pembersihan tanda baca, case folding, normalisasi kamus slang
    # 118 entri, serta pelestarian kata negasi agar formatnya identik dengan
    # data latih. Sebagai contoh, kalimat "Brg tdk bagus!!" otomatis berubah
    # menjadi "barang tidak bagus" sebelum diekstraksi bobot fiturnya.
    # ==========================================================================
    text_stats = extract_text_characteristics(raw_review)
    normalized_text = text_stats["normalized_text"]
    # --- Selesai Blok [TAHAP 3 - POIN 7] Normalisasi Input Pengguna ---

    bundle = _load_artifact(preprocessor_path)
    model = _load_artifact(model_path)

    vectorizer = bundle["vectorizer"] if isinstance(bundle, dict) else bundle
    label_encoder = bundle.get("label_encoder") if isinstance(bundle, dict) else None
    total_vocab = int(bundle.get("feature_count", len(vectorizer.vocabulary_))) if isinstance(bundle, dict) else len(vectorizer.vocabulary_)
    class_labels = features_cfg.get("dataset_info", {}).get("class_labels") or {
        "0": "Negative",
        "1": "Positive",
    }

    # ==========================================================================
    # [TAHAP 3 - POIN 3, 4, 5] Transformasi ke 5.000 Fitur TF-IDF Unigram-Bigram
    # --------------------------------------------------------------------------
    # Baris 125 sampai 127 di bawah ini mengubah teks bersih menjadi vektor
    # sparse berdimensi 5.000 menggunakan objek TfidfVectorizer yang sudah
    # dilatih pada tahap preprocessing (tanpa melakukan fit ulang). Nilai bobot
    # tersebut terbagi ke dalam 2 kelompok fitur (2.115 Unigram dan 2.885 Bigram)
    # berdasarkan referensi Agiputra & Unjung (2026) dan Febrina (2025). Sebagai
    # contoh, input "barang tidak bagus" akan mengaktifkan bobot fitur Unigram
    # ("barang", "tidak", "bagus") sekaligus Bigram ("tidak bagus").
    # ==========================================================================
    tfidf_matrix = vectorizer.transform([normalized_text])
    matched_count = int(tfidf_matrix.nnz)
    top_terms = _extract_top_tfidf_terms(vectorizer, tfidf_matrix, top_n=None)  # None = tampilkan semua
    # --- Selesai Blok [TAHAP 3 - POIN 3, 4, 5] Transformasi TF-IDF Inferensi ---

    # ==========================================================================
    # [TAHAP 3 - POIN 6] Prediksi Kelas dan Pemetaan Label Target (0 atau 1)
    # --------------------------------------------------------------------------
    # Baris 138 sampai 148 di bawah ini menjalankan prediksi model BPNN
    # terhadap vektor 5.000 fitur TF-IDF untuk menghasilkan kelas numerik
    # (0 atau 1) beserta skor probabilitas tiap kelas dari lapisan output
    # Sigmoid, lalu memetakannya kembali ke label "Negative" atau "Positive".
    # ==========================================================================
    raw_pred = int(model.predict(tfidf_matrix)[0])
    pred_label = _map_class_label(raw_pred, class_labels, label_encoder)

    probabilities: dict[str, float] | None = None
    if hasattr(model, "predict_proba"):
        proba_row = model.predict_proba(tfidf_matrix)[0]
        model_classes = getattr(model, "classes_", list(range(len(proba_row))))
        probabilities = {
            _map_class_label(cls_val, class_labels, label_encoder): round(float(prob), 4)
            for cls_val, prob in zip(model_classes, proba_row)
        }
    # --- Selesai Blok [TAHAP 3 - POIN 6] Prediksi & Pemetaan Target ---

    return PredictionResult(
        prediction_label=pred_label,
        raw_prediction=raw_pred,
        probabilities=probabilities,
        model_source=model_path.name,
        text_stats=text_stats,
        top_tfidf_terms=top_terms,
        matched_vocab_count=matched_count,
        total_vocab_count=total_vocab,
    )
