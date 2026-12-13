# Project 3 Data Sains — Klasifikasi Sentimen Ulasan Produk E-Commerce (BPNN)

Implementasi **Backpropagation Neural Network (BPNN / `MLPClassifier`)** untuk klasifikasi sentimen biner (`Positive` vs `Negative`) pada dataset publik **PRDECT-ID** (*Indonesian Product Reviews Dataset*, Sutoyo et al., 2022) menggunakan representasi **5.000 fitur TF-IDF (2.115 Unigram + 2.885 Bigram)** setelah normalisasi teks adaptasi skenario P6.

## Struktur Proyek
- `data/raw/PRDECT-ID Dataset.csv` — Dataset mentah PRDECT-ID (5.400 baris, pemisah `;`).
- `src/preprocessing/text_cleaner.py` — Pembersihan teks, reduksi karakter berulang, normalisasi 118 slang e-commerce, dan inspeksi kata negasi.
- `src/preprocessing/preprocess.py` — Pipeline preprocessing (penanganan 2 missing target, deduplikasi 151 ulasan, stratified split 80/20, dan fit TF-IDF pada training data).
- `src/modeling/train_bpnn.py` — Pelatihan dan evaluasi 4 konfigurasi eksperimen BPNN + ekspor grafik ke `docs/screenshots/`.
- `app/main.py` & `app_unified.py` — Aplikasi web Streamlit terpadu (Klasifikasi Sentimen, Evaluasi & Fitur Model, dan Vocabulary Checker).
- `artifacts/` — `features_config.json`, `experiments_summary.json`, `preprocessor.joblib`, `best_model.joblib`.
- `docs/LAPORAN_PROJECT_3.md` & `docs/presentation_outline.md` — Laporan lengkap sesuai instruksi tugas dan kerangka slide presentasi.

## Cara Menjalankan
1. Install dependensi:
   ```powershell
   pip install -r requirements.txt
   ```
2. Jalankan ulang preprocessing (opsional, artefak sudah tersedia):
   ```powershell
   python src/preprocessing/preprocess.py
   ```
3. Jalankan ulang pelatihan & 4 eksperimen BPNN (opsional, artefak sudah tersedia):
   ```powershell
   python src/modeling/train_bpnn.py
   ```
4. Jalankan aplikasi Streamlit:
   ```powershell
   streamlit run app_unified.py
   ```
   *(Atau `streamlit run app/main.py` — keduanya menjalankan antarmuka terpadu yang sama).*

## Ringkasan Hasil Model Terbaik
- **Model Terbaik:** `Model 2 (BPNN 2-Layer / Agiputra 2026)` (`5000 -> 100 -> 50 -> 1`, ReLU / Logistic Sigmoid, Adam, `lr=0.001`, `batch_size=64`, `alpha=0.001`, konvergen di epoch ke-13)
- **Data Uji (1.050 ulasan):** Accuracy **95,81%** | Precision **97,13%** | Recall **94,04%** | F1-Score **95,56%** | ROC-AUC **0,9928**
