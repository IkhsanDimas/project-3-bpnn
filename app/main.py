"""Aplikasi web Streamlit terpadu untuk klasifikasi sentimen ulasan produk berbasis BPNN."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config_loader import (
    SCREENSHOTS_DIR,
    find_existing_artifact,
    get_artifact_status,
    load_experiments_summary,
    load_features_config,
    load_preprocessing_report,
)
from app.predictor import PredictionResult, predict_review


def _apply_custom_css() -> None:
    """Mengatur tata letak yang bersih tanpa menghilangkan kontrol sidebar."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 980px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1e293b 0%, #334155 100%);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] .stRadio label {
            color: #f1f5f9;
            font-weight: 500;
            padding: 0.5rem 0.75rem;
            border-radius: 8px;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(255, 255, 255, 0.1);
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_vocabulary_table(preprocessor_path_str: str, mtime_ns: int) -> pd.DataFrame:
    """Memuat tabel kosakata TF-IDF dari preprocessor.joblib dengan cache berbasis mtime."""
    del mtime_ns
    bundle = joblib.load(preprocessor_path_str)
    vectorizer = bundle["vectorizer"] if isinstance(bundle, dict) else bundle
    vocabulary = vectorizer.vocabulary_
    rows = [
        {
            "Index": int(idx),
            "Kata/Bigram": term,
            "Tipe": "Bigram" if " " in term else "Unigram",
        }
        for term, idx in vocabulary.items()
    ]
    return pd.DataFrame(rows).sort_values("Kata/Bigram").reset_index(drop=True)


def _render_prediction_result(result: PredictionResult) -> None:
    """Menampilkan hasil klasifikasi, probabilitas, normalisasi P6, dan fitur TF-IDF aktif."""
    stats = result.text_stats
    if not stats["normalized_text"]:
        st.error(
            "Ulasan tidak mengandung kata yang dapat diproses setelah pembersihan teks. "
            "Masukkan ulasan berbahasa Indonesia (hindari hanya emoji, angka, atau simbol)."
        )
        return

    if result.matched_vocab_count == 0:
        st.warning(
            f"Tidak ada kata yang cocok dengan vocabulary model ({result.total_vocab_count:,} fitur). "
            "Prediksi hanya mengandalkan bias default model; gunakan kata ulasan produk yang lebih jelas."
        )

    confidence = None
    if result.probabilities and result.prediction_label in result.probabilities:
        confidence = result.probabilities[result.prediction_label] * 100.0

    with st.container(border=True):
        st.markdown("**Hasil Klasifikasi**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Sentimen", result.prediction_label)
        col2.metric("Confidence", f"{confidence:.2f}%" if confidence is not None else "-")
        col3.metric("Fitur Aktif", f"{result.matched_vocab_count} / {result.total_vocab_count:,}")

        if result.prediction_label == "Positive":
            st.success("Ulasan terklasifikasi **Positive** — mengindikasikan kepuasan pelanggan.")
        else:
            st.error("Ulasan terklasifikasi **Negative** — mengindikasikan keluhan atau ketidakpuasan.")

        st.markdown("---")
        col_prob, col_text = st.columns(2)
        with col_prob:
            st.markdown("**Probabilitas Kelas**")
            if result.probabilities:
                for cls_name, prob in result.probabilities.items():
                    st.write(f"{cls_name}: **{prob * 100:.2f}%**")
                    st.progress(min(max(float(prob), 0.0), 1.0))

        with col_text:
            st.markdown("**Inspeksi Karakteristik & Normalisasi (P6)**")
            st.code(stats["normalized_text"], language=None)
            neg_words = stats["negation_words_found"]
            neg_display = ", ".join(neg_words) if neg_words else "Tidak ada"
            st.caption(
                f"Jumlah kata: {stats['raw_word_count']} (mentah) -> "
                f"{stats['normalized_word_count']} (ternormalisasi) | "
                f"Kata negasi dipertahankan: `{neg_display}`"
            )

    if result.top_tfidf_terms:
        st.markdown("**Fitur TF-IDF Terdeteksi pada Ulasan**")
        unigrams = [t for t in result.top_tfidf_terms if t.get("N-gram") == "Unigram"]
        bigrams = [t for t in result.top_tfidf_terms if t.get("N-gram") == "Bigram"]

        c_uni, c_bi, c_tot = st.columns(3)
        c_uni.metric("Unigram Aktif", len(unigrams))
        c_bi.metric("Bigram Aktif", len(bigrams))
        c_tot.metric("Total Fitur Aktif", len(result.top_tfidf_terms))

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Unigram:**")
            st.text(", ".join(t["Term"] for t in unigrams[:20]) if unigrams else "Tidak ada")
        with col_right:
            st.markdown("**Bigram:**")
            st.text(", ".join(t["Term"] for t in bigrams[:20]) if bigrams else "Tidak ada")

        with st.expander("Lihat Detail Bobot TF-IDF Lengkap", expanded=False):
            st.dataframe(
                pd.DataFrame(result.top_tfidf_terms),
                use_container_width=True,
                hide_index=True,
            )


def _render_model_info(exp_summary: dict[str, Any]) -> None:
    """Menampilkan informasi ringkas dan spesifikasi lengkap model BPNN."""
    st.divider()
    arch = exp_summary.get("architecture", {})
    metrics = exp_summary.get("best_metrics", {})
    hidden_str = "-".join(str(n) for n in arch.get("hidden_layers", [])) or "-"
    topology = f"{arch.get('input_neurons', '?')} -> {hidden_str} -> {arch.get('output_neurons', '?')}"

    with st.container(border=True):
        st.markdown("**Informasi Metode & Model yang Digunakan**")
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

        with st.expander("Spesifikasi Lengkap Arsitektur & Hyperparameter", expanded=False):
            spec_rows = [
                ("Model Terbaik", str(exp_summary.get("best_model_name", "-"))),
                ("Framework", str(arch.get("framework", "-"))),
                ("Input Layer", f"{arch.get('input_neurons', '-')} neuron (TF-IDF Unigram + Bigram)"),
                ("Hidden Layers", f"{hidden_str} neuron ({arch.get('hidden_activation', '-')})"),
                ("Output Layer", f"{arch.get('output_neurons', '-')} neuron ({arch.get('output_activation', '-')})"),
                ("Total Parameter", f"{arch.get('total_parameters', '-'):,} (bobot + bias)" if isinstance(arch.get("total_parameters"), int) else "-"),
                ("Optimizer & Learning Rate", f"{arch.get('optimizer', '-')} | lr = {arch.get('learning_rate', '-')}"),
                ("Epoch & Batch Size", f"{arch.get('epochs_converged', '-')} / {arch.get('epochs', '-')} epoch | batch = {arch.get('batch_size', '-')}"),
                ("Parameter Lain", str(arch.get("other_params", "-"))),
                (
                    "Metrik Uji",
                    f"Acc {float(metrics.get('Accuracy', 0)):.4f} | "
                    f"Prec {float(metrics.get('Precision', 0)):.4f} | "
                    f"Rec {float(metrics.get('Recall', 0)):.4f} | "
                    f"F1 {float(metrics.get('F1-Score', 0)):.4f} | "
                    f"AUC {float(metrics.get('ROC-AUC', 0)):.4f}",
                ),
            ]
            st.dataframe(
                pd.DataFrame(spec_rows, columns=["Komponen", "Spesifikasi"]),
                use_container_width=True,
                hide_index=True,
            )


def _render_classification_page(
    features_cfg: dict[str, Any],
    exp_summary: dict[str, Any],
) -> None:
    """Halaman utama klasifikasi sentimen ulasan produk secara interaktif."""
    st.title("Klasifikasi Sentimen Ulasan Produk E-Commerce")
    st.caption(features_cfg.get("project_subtitle", "Implementasi BPNN dengan TF-IDF"))

    artifact_status = get_artifact_status()
    if not (artifact_status["best_model"] and artifact_status["preprocessor"]):
        st.error(
            "Model atau preprocessor tidak tersedia di `artifacts/`. "
            "Jalankan `python src/preprocessing/preprocess.py` dan `python src/modeling/train_bpnn.py` terlebih dahulu."
        )
        st.stop()

    examples = features_cfg.get("example_reviews", [])
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = (
            examples[0]["text"]
            if examples
            else "Barang bagus, pengiriman cepat, packing rapi."
        )

    with st.container(border=True):
        if examples:
            st.caption("Pilih contoh cepat atau ketik ulasan sendiri:")
            cols = st.columns(len(examples))
            for idx, ex in enumerate(examples):
                label = ex["label"].replace("Contoh Ulasan ", "")
                if cols[idx].button(label, key=f"ex_{idx}", use_container_width=True):
                    st.session_state["review_input"] = ex["text"]

        with st.form("predict_form", border=False):
            review_text = st.text_area(
                "Masukkan Ulasan Produk",
                key="review_input",
                height=120,
                placeholder="Ketik atau tempel ulasan produk berbahasa Indonesia di sini...",
            )
            submitted = st.form_submit_button(
                "Klasifikasikan Sentimen",
                type="primary",
                use_container_width=True,
            )

    if submitted:
        if not review_text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            try:
                result = predict_review(review_text, features_cfg)
                _render_prediction_result(result)
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat memproses prediksi: {exc}")

    _render_model_info(exp_summary)


def _render_overview_and_evaluation_page(
    features_cfg: dict[str, Any],
    exp_summary: dict[str, Any],
    prep_report: dict[str, Any] | None,
) -> None:
    """Halaman ringkasan dataset, fitur & referensi, serta perbandingan 4 eksperimen BPNN."""
    st.title("Evaluasi Model, Fitur & Referensi")
    st.caption(features_cfg.get("project_title", ""))

    # 1. Identifikasi Masalah
    prob = features_cfg.get("problem_identification", {})
    with st.container(border=True):
        st.markdown("**1. Identifikasi Masalah**")
        st.write(f"**Permasalahan:** {prob.get('problem', '-')}")
        st.write(f"**Urgensi:** {prob.get('importance', '-')}")
        st.write(f"**Pengguna Sasaran:** {prob.get('target_users', '-')}")
        st.write(f"**Tujuan Aplikasi:** {prob.get('goal', '-')}")

    # ==========================================================================
    # [TAHAP 3 - POIN 1, 2, 6, 7, 8] Tampilan Sumber Dataset, Target & Split
    # --------------------------------------------------------------------------
    # Baris 299 sampai 319 di bawah ini merender kartu informasi dataset pada
    # halaman Evaluasi & Fitur Model di Streamlit. Bagian ini menampilkan sumber
    # publik dataset PRDECT-ID (Sutoyo et al., 2022), penjelasan target biner
    # Sentiment (0 = Negative, 1 = Positive), metrik perubahan jumlah data dari
    # 5.400 baris mentah menjadi 5.247 baris bersih setelah penghapusan 2 baris
    # tanpa target dan 151 duplikat, serta proporsi pembagian 80% Training
    # (4.197) dan 20% Testing (1.050) beserta ukuran kamus slang 118 entri.
    # ==========================================================================
    ds = features_cfg.get("dataset_info", {})
    with st.container(border=True):
        st.markdown("**2. Dataset & Ringkasan Preprocessing**")
        st.write(f"**Sumber:** {ds.get('source', '-')}")
        st.write(f"**Periode:** {ds.get('period', '-')}")
        st.write(f"**Target Output:** `{ds.get('target_name', '-')}` — {ds.get('target_description', '-')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baris Mentah", f"{ds.get('total_rows', 0):,}")
        m2.metric("Missing Target Dihapus", f"{ds.get('missing_target_removed', 0):,}")
        m3.metric("Duplikat Dihapus", f"{ds.get('duplicates_removed', 0):,}")
        m4.metric("Baris Bersih", f"{ds.get('clean_rows', 0):,}")

        if prep_report:
            st.caption(
                f"Split: {prep_report.get('split_ratio', '-')} | "
                f"Train: {prep_report.get('train_rows', '-'):,} | "
                f"Test: {prep_report.get('test_rows', '-'):,} | "
                f"Overlap Train-Test: {prep_report.get('train_test_clean_overlap', '-')} | "
                f"Kamus Slang Lokal: {prep_report.get('slang_dictionary_size', '-')} entri"
            )
    # --- Selesai Blok [TAHAP 3 - POIN 1, 2, 6, 7, 8] Tampilan Dataset ---

    # ==========================================================================
    # [TAHAP 3 - POIN 3, 4, 5] Tampilan Tabel 5.000 Fitur dan Referensi Jurnal
    # --------------------------------------------------------------------------
    # Baris 331 sampai 357 di bawah ini membaca daftar fitur dari
    # artifacts/features_config.json untuk menampilkan tabel 2 kelompok fitur
    # numerik input BPNN (2.115 Unigram dan 2.885 Bigram) lengkap beserta alasan
    # dan referensi ilmiahnya, serta menyediakan expander terpisah yang merinci
    # variabel mentah Customer Review dan tahapan preprocessing pembentuk fitur.
    # ==========================================================================
    st.markdown("**3. Fitur Input Numerik BPNN & Referensi Penelitian**")
    st.info(
        "BPNN menerima **5.000 fitur numerik TF-IDF** yang diekstrak dari 1 variabel teks mentah (`Customer Review`). "
        "Tahapan normalisasi P6, pelestarian negasi, dan scaling L2 dipisahkan secara tegas sebagai pipeline pembentuk fitur."
    )
    feat_rows = [
        {
            "Kelompok Fitur": f.get("name", "-"),
            "Jumlah Fitur": f.get("feature_count", "-"),
            "Deskripsi & Alasan": f"{f.get('description', '')} Alasan: {f.get('reason', '')}",
            "Referensi Pendukung": f.get("reference", "-"),
        }
        for f in features_cfg.get("features", [])
    ]
    st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

    with st.expander("Lihat Variabel Mentah & Tahapan Preprocessing Pembentuk Fitur", expanded=False):
        prep_rows = [
            {
                "Tahap": p.get("stage", "-"),
                "Peran Teknis": p.get("role", "-"),
                "Penjelasan": p.get("description", "-"),
                "Referensi": p.get("reference", "-"),
            }
            for p in features_cfg.get("raw_input_and_preprocessing", [])
        ]
        st.dataframe(pd.DataFrame(prep_rows), use_container_width=True, hide_index=True)
    # --- Selesai Blok [TAHAP 3 - POIN 3, 4, 5] Tampilan Fitur & Referensi ---

    # ==========================================================================
    # [TAHAP 3 - POIN 9 & TAHAP 6, 7] Tampilan Evaluasi & Perbandingan 4 Model
    # --------------------------------------------------------------------------
    # Baris 371 sampai 408 di bawah ini menampilkan tabel hasil eksperimen dari
    # artifacts/experiments_summary.json, lima metrik utama model terbaik
    # (Accuracy, Precision, Recall, F1-Score, ROC-AUC), tiga grafik evaluasi
    # (perbandingan model, confusion matrix, dan kurva loss), serta analisis
    # pemilihan model terbaik.
    # ==========================================================================

    # 4. Perbandingan 4 Eksperimen Model BPNN
    st.markdown("**4. Hasil Perbandingan 4 Konfigurasi Eksperimen BPNN**")
    experiments = exp_summary.get("experiments", [])
    if experiments:
        st.dataframe(pd.DataFrame(experiments), use_container_width=True, hide_index=True)

    # 5. Evaluasi Model Terbaik & Visualisasi
    best_metrics = exp_summary.get("best_metrics", {})
    st.markdown(f"**5. Kinerja Model Terbaik: `{exp_summary.get('best_model_name', '-')}`**")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Accuracy", f"{float(best_metrics.get('Accuracy', 0)):.4f}")
    mc2.metric("Precision", f"{float(best_metrics.get('Precision', 0)):.4f}")
    mc3.metric("Recall", f"{float(best_metrics.get('Recall', 0)):.4f}")
    mc4.metric("F1-Score", f"{float(best_metrics.get('F1-Score', 0)):.4f}")
    mc5.metric("ROC-AUC", f"{float(best_metrics.get('ROC-AUC', 0)):.4f}")

    comp_img = SCREENSHOTS_DIR / "model_comparison_metrics.png"
    cm_img = SCREENSHOTS_DIR / "best_model_confusion_matrix.png"
    lc_img = SCREENSHOTS_DIR / "best_model_loss_curve.png"

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        if comp_img.exists():
            st.image(str(comp_img), caption="Perbandingan Metrik 4 Konfigurasi BPNN", use_container_width=True)
    with col_img2:
        if cm_img.exists():
            st.image(str(cm_img), caption="Confusion Matrix Model Terbaik (Data Uji)", use_container_width=True)

    if lc_img.exists():
        st.image(str(lc_img), caption="Kurva Training Loss & Validasi Internal Model Terbaik", use_container_width=True)

    analysis = exp_summary.get("analysis", {})
    if analysis:
        with st.container(border=True):
            st.markdown("**6. Analisis Komparatif & Kesimpulan**")
            st.write(f"- **Alasan Pemilihan:** {analysis.get('selection_reason', '-')}")
            st.write(f"- **Generalisasi:** {analysis.get('generalization_note', '-')}")
            st.write(f"- **Analisis Error:** {analysis.get('error_analysis', '-')}")
            st.success(exp_summary.get("conclusion", ""))
    # --- Selesai Blok [TAHAP 3 - POIN 9 & TAHAP 6, 7] Evaluasi Model ---


def _render_vocabulary_page() -> None:
    """Halaman inspeksi seluruh 5.000 kosakata TF-IDF Unigram dan Bigram."""
    st.title("Vocabulary Checker")
    st.caption("Inspeksi kata dan bigram yang masuk dalam 5.000 fitur TF-IDF model")

    preprocessor_path = find_existing_artifact("preprocessor")
    if preprocessor_path is None:
        st.error(
            "File `artifacts/preprocessor.joblib` belum tersedia. "
            "Jalankan `python src/preprocessing/preprocess.py` terlebih dahulu."
        )
        return

    df = _load_vocabulary_table(str(preprocessor_path), preprocessor_path.stat().st_mtime_ns)
    unigram_count = int((df["Tipe"] == "Unigram").sum())
    bigram_count = int((df["Tipe"] == "Bigram").sum())

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Vocabulary", f"{len(df):,}")
        col2.metric("Unigram", f"{unigram_count:,}")
        col3.metric("Bigram", f"{bigram_count:,}")

    st.divider()
    st.markdown("**Daftar Vocabulary Lengkap**")
    col_filter, col_search = st.columns(2)
    with col_filter:
        filter_type = st.selectbox(
            "Filter tipe",
            ["Semua", "Unigram", "Bigram"],
            label_visibility="collapsed",
        )
    with col_search:
        table_search = st.text_input(
            "Filter kata",
            placeholder="Cari kata/bigram (mis. tidak, bagus, kurang)...",
            label_visibility="collapsed",
        )

    df_filtered = df
    if filter_type != "Semua":
        df_filtered = df_filtered[df_filtered["Tipe"] == filter_type]
    if table_search.strip():
        df_filtered = df_filtered[
            df_filtered["Kata/Bigram"].str.contains(table_search.strip().lower(), case=False, na=False)
        ]

    st.caption(f"Menampilkan {len(df_filtered):,} dari {len(df):,} vocabulary")
    st.dataframe(df_filtered, use_container_width=True, height=420, hide_index=True)


def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    st.set_page_config(
        page_title="Klasifikasi Sentimen Ulasan Produk — BPNN",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _apply_custom_css()

    try:
        features_cfg = load_features_config()
        exp_summary = load_experiments_summary()
        prep_report = load_preprocessing_report()
    except Exception as exc:
        st.error(f"Konfigurasi tidak dapat dimuat: {exc}")
        st.stop()

    arch = exp_summary.get("architecture", {})
    n_feat = arch.get("input_neurons", 5000)

    with st.sidebar:
        st.markdown("### Menu Navigasi")
        page = st.radio(
            "Pilih halaman",
            ["Klasifikasi Sentimen", "Vocabulary Checker"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("### Info Sistem")
        st.caption("Klasifikasi Sentimen E-Commerce")
        st.caption(f"BPNN + TF-IDF ({n_feat:,} Fitur)" if isinstance(n_feat, int) else "BPNN + TF-IDF")
        st.caption("Dataset: PRDECT-ID (Sutoyo et al., 2022)")

    if page == "Klasifikasi Sentimen":
        _render_classification_page(features_cfg, exp_summary)
    else:
        _render_vocabulary_page()


if __name__ == "__main__":
    main()
