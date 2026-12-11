"""Aplikasi web Streamlit untuk klasifikasi sentimen ulasan produk e-commerce berbasis BPNN."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Pastikan folder root project ada di sys.path agar import `app.*` dan `src.*` valid
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config_loader import (
    get_artifact_status,
    load_experiments_summary,
    load_features_config,
)
from app.predictor import PredictionResult, predict_review


def _apply_page_layout() -> None:
    """Mengatur lebar konten tunggal agar seimbang dan bersih di layar desktop."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 860px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_result(result: PredictionResult) -> None:
    """Menampilkan hasil klasifikasi sentimen, probabilitas, dan rincian token aktif."""
    stats = result.text_stats
    if not stats["normalized_text"]:
        st.error(
            "Ulasan tidak mengandung kata yang dapat diproses setelah pembersihan teks. "
            "Masukkan ulasan menggunakan kata berbahasa Indonesia."
        )
        return

    if result.matched_vocab_count == 0:
        st.warning(
            "Kata pada ulasan ini belum ditemukan dalam kosakata model. "
            "Coba gunakan kalimat ulasan produk berbahasa Indonesia yang lebih jelas."
        )

    confidence = None
    if result.probabilities and result.prediction_label in result.probabilities:
        confidence = result.probabilities[result.prediction_label] * 100.0

    with st.container(border=True):
        st.markdown("**Hasil Klasifikasi**")
        col_res, col_conf, col_tok = st.columns(3)
        col_res.metric(label="Sentimen", value=result.prediction_label)
        col_conf.metric(
            label="Tingkat Keyakinan",
            value=f"{confidence:.2f}%" if confidence is not None else "-",
        )
        col_tok.metric(
            label="Fitur Aktif",
            value=f"{result.matched_vocab_count} / {result.total_vocab_count}",
        )

        if result.prediction_label == "Positive":
            st.success("Ulasan terklasifikasi **Positive** — menunjukkan kepuasan terhadap produk atau layanan.")
        else:
            st.error("Ulasan terklasifikasi **Negative** — menunjukkan keluhan atau ketidakpuasan pelanggan.")

        if result.probabilities:
            st.markdown("---")
            col_prob, col_text = st.columns(2)
            with col_prob:
                st.markdown("**Probabilitas Kelas**")
                for cls_name, prob in result.probabilities.items():
                    st.write(f"{cls_name}: **{prob * 100:.2f}%**")
                    st.progress(min(max(float(prob), 0.0), 1.0))

            with col_text:
                st.markdown("**Teks Setelah Normalisasi**")
                st.code(stats["normalized_text"], language=None)
                neg_words = stats["negation_words_found"]
                neg_display = ", ".join(neg_words) if neg_words else "Tidak ada"
                st.caption(
                    f"{stats['normalized_word_count']} kata terproses | "
                    f"Kata negasi dipertahankan: `{neg_display}`"
                )

    if result.top_tfidf_terms:
        with st.expander("Lihat fitur TF-IDF yang aktif pada ulasan ini", expanded=False):
            st.dataframe(
                pd.DataFrame(result.top_tfidf_terms),
                use_container_width=True,
                hide_index=True,
            )


def _render_model_footer(exp_summary: dict[str, Any]) -> None:
    """Menampilkan informasi metode dan model yang digunakan secara ringkas."""
    arch = exp_summary.get("architecture", {})
    metrics = exp_summary.get("best_metrics", {})
    hidden_list = arch.get("hidden_layers", [])
    hidden_str = "-".join(str(n) for n in hidden_list) or "-"
    topology = f"{arch.get('input_neurons', '?')} -> {hidden_str} -> {arch.get('output_neurons', '?')}"

    st.divider()
    with st.container(border=True):
        st.markdown("**Informasi Model yang Digunakan**")
        c1, c2, c3, c4 = st.columns(4)
        c1.caption("Metode")
        c1.write("Backpropagation (BPNN)")
        c2.caption("Arsitektur")
        c2.write(f"`{topology}`")
        c3.caption("Aktivasi & Optimizer")
        c3.write(f"{arch.get('hidden_activation', '-')} / {arch.get('optimizer', '-')}")
        c4.caption("Kinerja Data Uji")
        c4.write(
            f"Acc {float(metrics.get('Accuracy', 0)):.2%} | "
            f"F1 {float(metrics.get('F1-Score', 0)):.4f}"
        )

        with st.expander("Spesifikasi lengkap arsitektur model", expanded=False):
            spec_rows = [
                ("Nama Model Terbaik", str(exp_summary.get("best_model_name", "-"))),
                ("Representasi Input", f"TF-IDF Unigram + Bigram ({arch.get('input_neurons', '-')} fitur)"),
                ("Arsitektur Layer", topology),
                ("Fungsi Aktivasi", f"{arch.get('hidden_activation', '-')} / {arch.get('output_activation', '-')}"),
                ("Optimizer & Learning Rate", f"{arch.get('optimizer', '-')} (lr={arch.get('learning_rate', '-')})"),
                ("Epoch & Batch Size", f"{arch.get('epochs_converged', '-')} / {arch.get('epochs', '-')} epoch, batch={arch.get('batch_size', '-')}"),
                (
                    "Metrik Uji (1.050 Data)",
                    f"Accuracy {float(metrics.get('Accuracy', 0)):.4f} | "
                    f"Precision {float(metrics.get('Precision', 0)):.4f} | "
                    f"Recall {float(metrics.get('Recall', 0)):.4f} | "
                    f"F1-Score {float(metrics.get('F1-Score', 0)):.4f}",
                ),
            ]
            st.dataframe(
                pd.DataFrame(spec_rows, columns=["Komponen", "Spesifikasi"]),
                use_container_width=True,
                hide_index=True,
            )


def main() -> None:
    """Titik masuk utama aplikasi klasifikasi sentimen ulasan produk."""
    st.set_page_config(
        page_title="Klasifikasi Sentimen Ulasan Produk — BPNN",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _apply_page_layout()

    try:
        features_cfg = load_features_config()
        exp_summary = load_experiments_summary()
    except Exception as exc:
        st.error(f"Konfigurasi aplikasi tidak dapat dimuat: {exc}")
        st.stop()

    artifact_status = get_artifact_status()
    if not (artifact_status["best_model"] and artifact_status["preprocessor"]):
        st.error(
            "Model atau preprocessor belum tersedia di `artifacts/`. "
            "Jalankan `python src/preprocessing/preprocess.py` dan `python src/modeling/train_bpnn.py` terlebih dahulu."
        )
        st.stop()

    st.title("Klasifikasi Sentimen Ulasan Produk E-Commerce")
    st.caption(
        "Masukkan ulasan pembeli untuk mengklasifikasikan sentimen Positive atau Negative "
        "menggunakan Backpropagation Neural Network (BPNN)."
    )

    examples = features_cfg.get("example_reviews", [])
    if "review_input_box" not in st.session_state:
        st.session_state["review_input_box"] = (
            examples[0]["text"]
            if examples
            else "Barang bagus, pengiriman cepat, packing rapi dan penjual ramah."
        )

    with st.container(border=True):
        if examples:
            st.caption("Contoh cepat:")
            ex_cols = st.columns(len(examples))
            for idx, ex in enumerate(examples):
                label_text = ex["label"].replace("Contoh Ulasan ", "")
                if ex_cols[idx].button(label_text, key=f"btn_ex_{idx}", use_container_width=True):
                    st.session_state["review_input_box"] = ex["text"]

        with st.form("prediction_form", border=False):
            review_text = st.text_area(
                "Ulasan Produk",
                key="review_input_box",
                height=125,
                placeholder="Ketik atau tempel teks ulasan produk e-commerce di sini...",
            )
            submitted = st.form_submit_button(
                "Klasifikasikan Sentimen",
                type="primary",
                use_container_width=True,
            )

    if submitted:
        if not review_text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu sebelum menjalankan klasifikasi.")
        else:
            try:
                result = predict_review(review_text, features_cfg)
                _render_prediction_result(result)
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat memproses ulasan: {exc}")

    _render_model_footer(exp_summary)


if __name__ == "__main__":
    main()
