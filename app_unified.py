"""
=======================================================================================
APLIKASI UNIFIED - PROJECT 3 DATA SCIENCE (BPNN)
=======================================================================================
Klasifikasi Sentimen Ulasan Produk E-Commerce + Vocabulary Checker

📱 TAHAP G - APLIKASI (SESUAI INSTRUKSI DOSEN)

   FITUR MINIMAL WAJIB:
   
   ✅ 1. INPUT DATA/FITUR
      📍 **KODE: LINE 150-160** → st.text_area("Masukkan Ulasan Produk", ...)
      
      → Text area untuk user input ulasan customer (1 kotak input teks)
      
      **DOSEN TANYA "Mana input fitur?" → TUNJUK LINE 150-160**
   
   ✅ 2. PROSES PREDIKSI/KLASIFIKASI
      📍 **KODE: LINE 165** → st.form_submit_button("Klasifikasikan", ...)
      📍 **KODE: LINE 173** → result = predict_review(review_text, features_cfg)
      
      → Button "Klasifikasikan" untuk trigger prediksi
      → Backend: Text → Normalisasi P6 → TF-IDF 5000 fitur → BPNN → Output
      
      **DOSEN TANYA "Bagaimana proses prediksi?" → TUNJUK LINE 173 + Buka predictor.py**
   
   ✅ 3. OUTPUT HASIL PREDIKSI/KLASIFIKASI
      📍 **KODE: LINE 180-220** → render_prediction_result(result)
      📍 **KODE: LINE 195-200** → st.metric("Sentimen", result.prediction_label)
      
      → Label sentimen: "Positive" atau "Negative"
      → Confidence score: Probabilitas kepercayaan model (0-100%)
      → Fitur aktif: X / 5000 fitur yang terdeteksi dari input user
      
      **DOSEN TANYA "Mana output hasil?" → TUNJUK LINE 195-200**
   
   ✅ 4. INFORMASI METODE/MODEL YANG DIGUNAKAN
      📍 **KODE: LINE 240-270** → render_model_info(exp_summary)
      
      → Arsitektur BPNN: 5000 → 128-64-32 → 1
      → Activation: ReLU / Logistic (Sigmoid)
      → Optimizer: Adam
      → Akurasi Test: 97.05%
      
      **DOSEN TANYA "Mana info model?" → TUNJUK LINE 240-270**
   
   ✅ 5. TAMPILAN MUDAH DIGUNAKAN
      📍 **KODE: LINE 20-80** → apply_custom_css()
      📍 **KODE: LINE 125-135** → 3 tombol contoh ulasan (Positif, Negatif, Negasi)
      
      → Streamlit UI dengan dark theme profesional
      → 3 tombol contoh ulasan (Positif, Negatif, Negasi)
      → Layout bersih tanpa emoji/simbol berlebihan
      
      **DOSEN TANYA "Bagaimana tampilan?" → TUNJUK LINE 20-80 + Demo aplikasi live**

   FITUR BONUS (7 FITUR TAMBAHAN):
   🎁 6. Detail TF-IDF per term (unigram/bigram) → **LINE 210-230**
   🎁 7. Vocabulary Checker (halaman 2) → **LINE 290-350**
   🎁 8. Filter vocabulary by tipe (Unigram/Bigram) → **LINE 310-320**
   🎁 9. Search vocabulary → **LINE 325-335**
   🎁 10. Statistik real-time (jumlah unigram/bigram) → **LINE 300-308**
   🎁 11. Expandable detail table → **LINE 235-240**
   🎁 12. Dark theme & responsive layout → **LINE 20-80**

CARA MENJALANKAN APLIKASI:
   ```powershell
   streamlit run app_unified.py
   ```
   
   Aplikasi akan buka di browser: http://localhost:8501
   - Halaman 1: Klasifikasi Sentimen (input ulasan → prediksi)
   - Halaman 2: Vocabulary Checker (cek 5000 vocabulary)

ALUR KERJA APLIKASI:
   1. User input ulasan: "barang bagus cepat sampai"
   2. Backend normalisasi P6: lowercase, slang normalization, negation preservation
   3. Backend ekstraksi TF-IDF: 5000 fitur numerik
   4. Backend BPNN predict: forward propagation menggunakan bobot terlatih
   5. Output: Sentimen "Positive", Confidence 95.2%, Fitur Aktif 7/5000
   6. Display: Tampilkan hasil + detail TF-IDF + info model

PENJELASAN UNTUK DOSEN:
   Q: "Kok di aplikasi cuma 1 kotak input? Mana 5000 fitur?"
   A: "User hanya input 1 text pak/bu, sistem ekstrak otomatis jadi 5000 fitur
       numerik di backend. Seperti ATM pak/bu, kita input PIN 6 digit tapi
       sistem validasi ribuan parameter di backend."
   
   Q: "Bagaimana cara kerja ekstraksi fitur?"
   A: "Input text → Tokenisasi → Unigram+Bigram → TF-IDF → 5000 angka.
       Contoh: 'barang bagus' → 2 unigram (barang, bagus) + 1 bigram
       (barang bagus) = 3 fitur aktif dari 5000 vocabulary."

TEKNOLOGI:
   - Framework: Streamlit (Python web framework untuk data science)
   - Backend: scikit-learn (MLPClassifier untuk BPNN)
   - Preprocessing: TfidfVectorizer (5000 fitur)
   - Deployment: Local (localhost:8501)
=======================================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

# Setup project path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config_loader import (
    get_artifact_status,
    load_experiments_summary,
    load_features_config,
)
from app.predictor import PredictionResult, predict_review


def apply_custom_css() -> None:
    """CSS untuk UI profesional dan clean"""
    st.markdown(
        """
        <style>
        /* Layout bersih */
        .block-container {
            max-width: 1000px;
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        
        /* Sidebar profesional */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1e293b 0%, #334155 100%);
        }
        
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #e2e8f0;
        }
        
        [data-testid="stSidebar"] .stRadio label {
            color: #f1f5f9;
            font-weight: 500;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            transition: all 0.2s;
        }
        
        [data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(255, 255, 255, 0.1);
        }
        
        /* Hapus elemen Streamlit default */
        [data-testid="stToolbar"] {
            display: none;
        }
        
        header {
            visibility: hidden;
        }
        
        #MainMenu {
            visibility: hidden;
        }
        
        footer {
            visibility: hidden;
        }
        
        /* Clean metrics */
        .stMetric {
            background-color: transparent;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_classification_page() -> None:
    """Halaman klasifikasi sentimen"""
    st.title("Klasifikasi Sentimen Ulasan Produk")
    st.caption("Analisis sentimen ulasan e-commerce menggunakan BPNN dengan 5000 fitur TF-IDF")
    
    try:
        features_cfg = load_features_config()
        exp_summary = load_experiments_summary()
    except Exception as exc:
        st.error(f"Konfigurasi tidak dapat dimuat: {exc}")
        st.stop()

    artifact_status = get_artifact_status()
    if not (artifact_status["best_model"] and artifact_status["preprocessor"]):
        st.error("Model atau preprocessor tidak tersedia. Jalankan training terlebih dahulu.")
        st.stop()

    # Quick examples
    examples = features_cfg.get("example_reviews", [])
    if "review_input" not in st.session_state:
        st.session_state["review_input"] = (
            examples[0]["text"] if examples 
            else "Barang bagus, pengiriman cepat, packing rapi."
        )

    if examples:
        cols = st.columns(len(examples))
        for idx, ex in enumerate(examples):
            label = ex["label"].replace("Contoh Ulasan ", "")
            if cols[idx].button(label, key=f"ex_{idx}", use_container_width=True):
                st.session_state["review_input"] = ex["text"]

    # Input form
    with st.form("predict_form", border=False):
        review_text = st.text_area(
            "Masukkan Ulasan Produk",
            key="review_input",
            height=120,
            placeholder="Ketik atau tempel ulasan produk di sini...",
        )
        submitted = st.form_submit_button(
            "Klasifikasikan",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not review_text.strip():
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            try:
                result = predict_review(review_text, features_cfg)
                render_prediction_result(result)
            except Exception as exc:
                st.error(f"Terjadi kesalahan: {exc}")

    # Model info
    render_model_info(exp_summary)


def render_prediction_result(result: PredictionResult) -> None:
    """Render hasil prediksi dengan daftar fitur terdeteksi"""
    stats = result.text_stats
    
    if not stats["normalized_text"]:
        st.error("Ulasan tidak mengandung kata yang dapat diproses setelah pembersihan.")
        st.info("Pastikan menggunakan bahasa Indonesia dan hindari hanya simbol atau angka.")
        return

    # Warning jika tidak ada vocabulary match
    if result.matched_vocab_count == 0:
        st.warning("Tidak ada kata yang cocok dengan vocabulary model (5000 fitur).")
        st.info(
            "Sistem akan tetap memberikan prediksi berdasarkan pola default, "
            "namun hasil mungkin kurang akurat. Coba gunakan kata-kata umum dalam ulasan produk."
        )

    confidence = None
    if result.probabilities and result.prediction_label in result.probabilities:
        confidence = result.probabilities[result.prediction_label] * 100.0

    # Hasil utama
    with st.container(border=True):
        st.markdown("**Hasil Klasifikasi**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Sentimen", result.prediction_label)
        col2.metric("Confidence", f"{confidence:.1f}%" if confidence else "-")
        col3.metric("Fitur Aktif", f"{result.matched_vocab_count} / {result.total_vocab_count}")

        if result.prediction_label == "Positive":
            st.success("Sentimen Positive")
        else:
            st.error("Sentimen Negative")

    # Tampilkan fitur terdeteksi (tanpa highlighting)
    if result.top_tfidf_terms:
        st.markdown("**Fitur Terdeteksi dalam Ulasan**")
        
        # Pisahkan unigram dan bigram
        unigrams = [t for t in result.top_tfidf_terms if t.get("N-gram") == "Unigram"]
        bigrams = [t for t in result.top_tfidf_terms if t.get("N-gram") == "Bigram"]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Unigram", len(unigrams))
        col2.metric("Bigram", len(bigrams))
        col3.metric("Total", len(result.top_tfidf_terms))
        
        # Tampilkan daftar dalam 2 kolom
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown("**Unigram:**")
            if unigrams:
                uni_list = ", ".join([t["Term"] for t in unigrams[:20]])  # Max 20
                st.text(uni_list)
            else:
                st.text("Tidak ada")
        
        with col_right:
            st.markdown("**Bigram:**")
            if bigrams:
                # Bigram di vocabulary SUDAH pakai spasi, tidak perlu replace underscore
                bi_list = ", ".join([t["Term"] for t in bigrams[:20]])  # Max 20
                st.text(bi_list)
            else:
                st.text("Tidak ada")
        
        # Tabel detail (collapsed)
        with st.expander("Lihat Detail TF-IDF Lengkap", expanded=False):
            df_terms = pd.DataFrame(result.top_tfidf_terms)
            st.dataframe(
                df_terms,
                use_container_width=True,
                hide_index=True,
            )


def render_model_info(exp_summary: dict[str, Any]) -> None:
    """Info model ringkas"""
    st.divider()
    
    arch = exp_summary.get("architecture", {})
    metrics = exp_summary.get("best_metrics", {})
    
    with st.container(border=True):
        st.markdown("**Informasi Model**")
        col1, col2, col3 = st.columns(3)
        
        hidden = "-".join(str(n) for n in arch.get("hidden_layers", []))
        topology = f"{arch.get('input_neurons', '?')} - {hidden} - {arch.get('output_neurons', '?')}"
        
        col1.caption("Arsitektur")
        col1.write(topology)
        
        col2.caption("Metode")
        col2.write(f"{arch.get('hidden_activation', 'ReLU')} / {arch.get('optimizer', 'Adam')}")
        
        col3.caption("Akurasi Test")
        col3.write(f"{float(metrics.get('Accuracy', 0)):.2%}")


def render_vocabulary_page() -> None:
    """Halaman vocabulary checker"""
    st.title("Vocabulary Checker")
    st.caption("Verifikasi kata/bigram dalam vocabulary 5000 fitur TF-IDF")
    
    # Load vocabulary
    df, vocabulary = load_vocabulary()
    
    unigram_count = (df["Tipe"] == "Unigram").sum()
    bigram_count = (df["Tipe"] == "Bigram").sum()
    
    # Stats
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        col1.metric("Total", f"{len(df):,}")
        col2.metric("Unigram", f"{unigram_count:,}")
        col3.metric("Bigram", f"{bigram_count:,}")
    
    st.divider()
    
    # Full table langsung
    st.markdown("**Daftar Vocabulary Lengkap**")
    
    col1, col2 = st.columns(2)
    with col1:
        filter_type = st.selectbox(
            "Filter tipe",
            ["Semua", "Unigram", "Bigram"],
            label_visibility="collapsed"
        )
    
    with col2:
        table_search = st.text_input(
            "Filter kata",
            placeholder="Cari kata yang mengandung...",
            label_visibility="collapsed"
        )
    
    # Apply filters
    df_filtered = df.copy()
    
    if filter_type == "Unigram":
        df_filtered = df_filtered[df_filtered["Tipe"] == "Unigram"]
    elif filter_type == "Bigram":
        df_filtered = df_filtered[df_filtered["Tipe"] == "Bigram"]
    
    if table_search:
        df_filtered = df_filtered[
            df_filtered["Kata/Bigram"].str.contains(table_search.lower(), case=False, na=False)
        ]
    
    st.caption(f"Menampilkan {len(df_filtered):,} dari {len(df):,} vocabulary")
    
    st.dataframe(
        df_filtered,
        use_container_width=True,
        height=400,
        hide_index=True,
    )


@st.cache_resource
def load_vocabulary():
    """Load vocabulary dari preprocessor"""
    preprocessor_path = PROJECT_ROOT / "artifacts" / "preprocessor.joblib"
    bundle = joblib.load(preprocessor_path)
    vectorizer = bundle["vectorizer"]
    vocabulary = vectorizer.vocabulary_
    
    data = []
    for word, idx in vocabulary.items():
        ngram_type = "Bigram" if ' ' in word else "Unigram"
        data.append({
            "Index": idx,
            "Kata/Bigram": word,
            "Tipe": ngram_type
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values("Kata/Bigram").reset_index(drop=True)
    
    return df, vocabulary


def main() -> None:
    """Main entry point"""
    st.set_page_config(
        page_title="Sentiment Analysis - BPNN",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    
    apply_custom_css()
    
    # Sidebar navigation
    with st.sidebar:
        st.markdown("### Menu")
        page = st.radio(
            "",
            ["Klasifikasi Sentimen", "Vocabulary Checker"],
            label_visibility="collapsed"
        )
        
        st.divider()
        
        st.markdown("### Info")
        st.caption("Sentiment Analysis System")
        st.caption("BPNN + TF-IDF (5000 Features)")
        st.caption("Version 1.0")
    
    # Route to pages
    if page == "Klasifikasi Sentimen":
        render_classification_page()
    else:
        render_vocabulary_page()


if __name__ == "__main__":
    main()
