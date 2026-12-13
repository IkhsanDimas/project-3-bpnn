# Kerangka Slide Presentasi — Project 3 Data Sains

**Judul:** Implementasi Backpropagation Neural Network untuk Klasifikasi Sentimen Ulasan Produk E-Commerce Berdasarkan Karakteristik Teks

1. **Slide 1 — Judul & Identitas Kelompok**
   - Judul studi kasus, mata kuliah Data Sains Project 3, dan daftar anggota kelompok.
2. **Slide 2 — Identifikasi Masalah (Tahap A)**
   - Masalah: Ulasan e-commerce Indonesia tidak terstruktur, banyak slang, huruf berulang, dan frasa negasi.
   - Urgensi, pihak pengguna (penjual/UMKM, CS toko, calon pembeli), dan tujuan aplikasi real-time.
3. **Slide 3 — Pengumpulan Data (Tahap B)**
   - Dataset PRDECT-ID (Sutoyo et al., 2022, *Data in Brief*, DOI `10.1016/j.dib.2022.108554`).
   - 5.400 baris mentah (11 kolom, 29 kategori Tokopedia); hanya pakai `Customer Review` dan target `Sentiment` (`0 = Negative`, `1 = Positive`) untuk menghindari *data leakage*.
4. **Slide 4 — Fitur Input & Referensi Penelitian (Poin 3 Wajib)**
   - Tegaskan pemisahan: **5.000 fitur numerik BPNN** = **2.115 TF-IDF Unigram** + **2.885 TF-IDF Bigram** (Agiputra & Unjung, 2026; Febrina, 2025).
   - Jelaskan peran preprocessing P6 (kamus slang lokal 118 entri), preservasi kata negasi (Agiputra & Unjung, 2026; Solihin et al., 2026), dan `sublinear_tf` + normalisasi L2 (prinsip stabilitas skala BPNN, Saputra et al., 2026).
5. **Slide 5 — Data Preprocessing (Tahap C)**
   - Cleaning & normalisasi P6, penanganan 2 missing target (`NaN`), penghapusan 151 duplikat ternormalisasi $\to$ 5.247 data bersih.
   - Encoding `Negative=0, Positive=1` dan stratified split **80% Training (4.197)** / **20% Testing (1.050)** (`overlap=0`) + 10% internal validation untuk *early stopping*.
6. **Slide 6 — Perancangan Arsitektur BPNN (Poin 5)**
   - Diagram: `Input (5000) -> Hidden 1 (100, ReLU) -> Hidden 2 (50, ReLU) -> Output (1, Sigmoid)`.
   - Parameter lengkap: `Adam`, `lr=0.001`, `batch_size=64`, `max_iter=200` (konvergen epoch 13), `alpha=0.001`, `505.201` parameter.
7. **Slide 7 — Hasil 4 Eksperimen & Evaluasi Model (Poin 6 & 7)**
   - Tabel perbandingan 4 konfigurasi (`64`, `100-50`, `128-64-32`, `100-50 Tanh+SGD`).
   - Grafik `model_comparison_metrics.png`, `best_model_confusion_matrix.png` (`TN=533, FP=14, FN=30, TP=473`), dan `best_model_loss_curve.png`.
   - Model terbaik: `Model 2` (Acc 95,81%, Prec 97,13%, Rec 94,04%, F1 95,56%, AUC 0,9928, Gap 0,0278).
8. **Slide 8 — Demo Aplikasi Streamlit & Kesimpulan (Poin 8)**
   - Live demo `app_unified.py`: 3 tombol contoh cepat, inspeksi normalisasi P6 + kata negasi + bobot TF-IDF aktif, halaman Evaluasi & Fitur Model, dan Vocabulary Checker.
