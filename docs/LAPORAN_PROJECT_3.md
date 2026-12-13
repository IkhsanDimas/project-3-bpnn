# Laporan Tugas Project 3 Mata Kuliah Data Sains
## Implementasi Backpropagation Neural Network untuk Klasifikasi Sentimen Ulasan Produk E-Commerce Berdasarkan Karakteristik Teks

---

## Bab 1. Identifikasi Masalah (Tahap A)

### 1.1 Permasalahan yang Diselesaikan
Platform e-commerce di Indonesia menghasilkan ribuan hingga jutaan ulasan produk berbahasa Indonesia setiap hari. Ulasan pelanggan tersebut bersifat tidak terstruktur dan memiliki **karakteristik teks** yang menantang untuk pemrosesan otomatis, antara lain penggunaan singkatan dan bahasa informal (*slang*), variasi huruf kapital, pengulangan huruf untuk penekanan emosi (mis. *mantaaap*, *bagussss*), serta pembalikan makna melalui kata negasi (mis. *tidak bagus*, *kurang memuaskan*). Membaca dan mengklasifikasikan sentimen ulasan secara manual tidak efisien, lambat, dan rawan inkonsistensi.

### 1.2 Mengapa Permasalahan Ini Penting
Sentimen ulasan pelanggan secara langsung memengaruhi keputusan pembelian calon konsumen dan reputasi toko. Klasifikasi sentimen otomatis memungkinkan evaluasi kualitas produk, kecepatan pengiriman, dan respons penjual secara cepat agar keluhan pelanggan dapat segera ditindaklanjuti.

### 1.3 Pihak yang Membutuhkan Hasil Klasifikasi
- **Penjual / pelaku UMKM e-commerce** untuk memantau kepuasan dan keluhan produk secara cepat.
- **Tim pengelola toko / layanan pelanggan** untuk memprioritaskan penanganan ulasan negatif.
- **Calon pembeli** yang membutuhkan ringkasan cepat polaritas sentimen suatu ulasan produk.

### 1.4 Tujuan Aplikasi
Membangun model **Backpropagation Neural Network (BPNN)** (`MLPClassifier`) berbasis representasi TF-IDF Unigram dan Bigram setelah preprocessing teks yang sesuai dengan karakteristik ulasan e-commerce Indonesia, melakukan eksperimen pada 4 konfigurasi arsitektur/hyperparameter, serta menyajikan aplikasi web interaktif berbasis **Streamlit** untuk klasifikasi sentimen secara *real-time* lengkap dengan inspeksi fitur dan evaluasi model.

---

## Bab 2. Pengumpulan Data (Tahap B)

| Aspek Data | Keterangan Terverifikasi |
| :--- | :--- |
| **Nama Dataset** | PRDECT-ID (*Indonesian Product Reviews Dataset*) |
| **Sumber Resmi** | Publik — Sutoyo, R., Achmad, S., Chowanda, A., Andangsari, E. W., & Isa, S. M. (2022). *PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks*. Data in Brief, Vol. 44, Art. 108554. DOI: `10.1016/j.dib.2022.108554` |
| **Lokasi File Lokal** | `data/raw/PRDECT-ID Dataset.csv` (pemisah kolom `;`) |
| **Jumlah Data Mentah** | **5.400 baris** ulasan produk Tokopedia dari **29 kategori produk** |
| **Periode Data** | Artikel dataset dipublikasikan **Oktober 2022** (periode *scraping* ulasan tidak dirinci terpisah pada metadata CSV) |
| **Variabel Tersedia (11 Kolom)** | `Category`, `Product Name`, `Location`, `Price`, `Overall Rating`, `Number Sold`, `Total Review`, `Customer Rating`, `Customer Review`, `Sentiment`, `Emotion` |
| **Variabel Dipakai** | **Input mentah:** `Customer Review` \| **Target:** `Sentiment` |
| **Alasan Seleksi Variabel** | Kolom `Customer Rating` dan `Emotion` tidak digunakan sebagai fitur input untuk mencegah **data leakage**, karena pada saat inferensi *real-time* sistem hanya menerima teks ulasan mentah tanpa label rating atau emosi. |
| **Target / Label Klasifikasi** | `Sentiment` — klasifikasi biner: **`0 = Negative`**, **`1 = Positive`** |
| **Distribusi Awal (`Sentiment` Non-Null)** | `Negative`: 2.820 baris \| `Positive`: 2.578 baris \| `Missing (NaN)`: 2 baris (pada kolom `Sentiment` dan `Emotion`) |

---

## Bab 3. Penjelasan Fitur dan Referensi Penelitian Pendukung

Untuk menjaga ketepatan ilmiah, proyek ini membedakan secara tegas antara **(a) variabel teks mentah dan tahapan preprocessing pembentuk representasi teks** dengan **(b) fitur numerik aktual yang masuk ke Input Layer BPNN**.

### 3.1 Fitur Numerik Aktual pada Input Layer BPNN (Total = 5.000 Fitur)

Model BPNN (`MLPClassifier`) menerima vektor input numerik berdimensi **5.000** (`n_features_in_ = 5000`) hasil ekstraksi `TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2, sublinear_tf=True, norm='l2', lowercase=False)` dari kolom teks bersih `clean_review`:

| No | Kelompok Fitur | Jumlah Fitur | Penjelasan & Alasan Penggunaan | Referensi Penelitian Pendukung |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **TF-IDF Unigram** | **2.115** | Bobot Term Frequency–Inverse Document Frequency untuk kata tunggal (1-gram), misalnya *bagus*, *cepat*, *mantap*, *rusak*, *kecewa*. Menangkap kata kunci pembawa polaritas sentimen sambil menekan bobot kata yang terlalu umum di seluruh korpus. | **Agiputra & Unjung (2026)**, *CEPAT Journal*, Vol. 5, No. 2, pp. 192–205 (DOI: `10.25124/cepat.v5i02.12451`), Section 2.3 & Table 11 (penggunaan TF-IDF berkapasitas 5.000 fitur pada PRDECT-ID); serta **Febrina (2025)**, *J-MendiKKom*, Vol. 2, No. 1, pp. 22–28 (penggunaan fitur TF-IDF untuk JST Backpropagation pada ulasan e-commerce Shopee dengan akurasi 87,5%). |
| 2 | **TF-IDF Bigram** | **2.885** | Bobot TF-IDF untuk pasangan dua kata berurutan (2-gram) pada top-5.000 kosakata latih (`min_df=2`). Menangkap konteks frasa lokal dan pembalikan sentimen oleh kata negasi pada karakteristik teks ulasan (mis. *tidak bagus*, *kurang memuaskan*, *pengiriman cepat*) yang tidak dapat dibedakan oleh kata tunggal. | **Agiputra & Unjung (2026)**, *CEPAT Journal*, Vol. 5, No. 2, pp. 192–205, Section 2.3 & Section 3.4 Table 12: uji *Nadeau–Bengio corrected resampled t-test* dengan koreksi Holm membuktikan penambahan `Unigram+Bigram` meningkatkan F1-score secara signifikan dibanding `Unigram` saja ($\Delta F_1 = +0.008855$, $p = 0.005682$). |

### 3.2 Variabel Mentah, Preprocessing Karakteristik Teks, & Scaling (Pembentuk Fitur)

Mengacu pada judul studi kasus (*"Berdasarkan Karakteristik Teks"*), karakteristik teks ulasan e-commerce Indonesia—yaitu teks informal, singkatan, pengulangan huruf, dan struktur negasi (Agiputra & Unjung, 2026, Section 2.1 Table 1)—ditangani melalui tahapan preprocessing berikut sebelum dibentuk menjadi vektor 5.000 fitur TF-IDF:

| Tahap / Aturan | Peran Teknis | Alasan & Catatan Transparansi | Referensi Penelitian Pendukung |
| :--- | :--- | :--- | :--- |
| **Pembersihan Teks, Case Folding & Normalisasi Slang (Adaptasi Skenario P6)** | Preprocessing `Customer Review` $\to$ `clean_review` (bukan fitur langsung) | Menghapus URL, mention/hashtag, emoji, angka, tanda baca; case folding; mereduksi huruf berulang $\ge 3 \to 2$; dan menormalisasi slang dengan kamus terkurasi lokal **118 entri** e-commerce (`SLANG_NORMALIZATION_MAP`), tanpa stopword removal dan tanpa stemming. *Catatan transparansi:* jurnal acuan memakai kamus `new_kamusalay` (Ibrohim & Budi, 2019), sedangkan proyek ini menyusun kamus ringan terkurasi lokal untuk istilah dominan PRDECT-ID. | **Agiputra & Unjung (2026)**, Section 2.2 Table 3 & Section 3.4 Table 12: skenario **P6** signifikan mengungguli basic cleaning P1 ($\Delta F_1 = +0.009936$, $p = 0.000774$), sedangkan penambahan stopword removal (P7, $p = 0.682$) dan stemming (P8, $p = 0.395$) tidak signifikan. |
| **Pelestarian Kata Negasi (`tidak`, `bukan`, `kurang`, `jangan`, `belum`, `tanpa`)** | Aturan leksikal & indikator inspeksi UI (bukan kolom fitur terpisah di BPNN) | Karena tidak dilakukan *stopword removal*, kata negasi tetap utuh membentuk bigram seperti `tidak bagus` dan `kurang memuaskan`. Selain itu, kamus slang turut menormalisasi negasi informal (`gk`, `gak`, `tdk`, `gaada` $\to$ `tidak`/`tidak ada`, `blm`/`belom` $\to$ `belum`, `krg` $\to$ `kurang`). | **Agiputra & Unjung (2026)**, Section 2.2 (p. 195) mengenai pengecualian kata negasi pada daftar stopword; serta **Solihin, Utomo, & Barkah (2026)**, *JINITA*, Vol. 8, No. 1, pp. 173–183 (DOI: `10.35970/jinita.v8i1.3069`) Section 3.5 Table 6 sebagai penguat prinsip umum bahwa penghapusan kata penghubung/fungsional secara agresif merusak konteks semantik (dengan catatan studi Solihin et al. dilakukan pada korpus terjemahan Al-Qur'an). |
| **Pembobotan `sublinear_tf=True` & Normalisasi L2 (`norm='l2'`)** | Transformasi skala vektor TF-IDF (parameter `TfidfVectorizer`) | `sublinear_tf=True` ($1 + \log(\text{tf})$) meredam dominasi kata berulang dalam satu ulasan, sedangkan normalisasi L2 menyeragamkan panjang vektor ($\|v\|_2 = 1$) agar pembaruan bobot BPNN stabil. | Secara prinsip umum pada jaringan saraf tiruan Backpropagation, penyeragaman skala fitur input diperlukan agar konvergensi stabil dan akurasi meningkat, seperti dibahas **Saputra, Saifullah, Irawan, & Wanto (2026)**, *EXPLORER*, Vol. 6, No. 2, pp. 44–53 (DOI: `10.47065/explorer.v6i2.2743`) pada kasus data numerik BPS. |

---

## Bab 4. Data Preprocessing (Tahap C)

Seluruh tahapan dijalankan secara deterministik melalui [`src/preprocessing/preprocess.py`](../src/preprocessing/preprocess.py) dan tercatat otomatis pada [`data/processed/preprocessing_report.json`](../data/processed/preprocessing_report.json):

1. **Data Cleaning & Normalisasi Teks (P6):**
   - Menghapus URL, mention/hashtag (`@`, `#`), emoji Unicode, karakter kontrol, angka, dan tanda baca non-alfabet.
   - *Case folding* ke huruf kecil dan reduksi karakter berulang $\ge 3 \to 2$ (mis. `mantaaap` $\to$ `mantaap`).
   - Normalisasi singkatan/slang e-commerce menggunakan `SLANG_NORMALIZATION_MAP` (118 entri, termasuk `mantabb`/`mantaap` $\to$ `mantap`, `baguss` $\to$ `bagus`, `gaada` $\to$ `tidak ada`, `belom` $\to$ `belum`, `krg` $\to$ `kurang`).
2. **Penanganan Missing Value:**
   - Pemeriksaan awal menemukan **2 baris** dengan `Sentiment = NaN` dan `Emotion = NaN` pada `data/raw/PRDECT-ID Dataset.csv` (baris index 2556 dan 3840).
   - Kedua baris tanpa label target tersebut **dihapus** (`missing_target_removed = 2`) sebelum konversi string agar tidak memunculkan kelas palsu `"nan"`, menyisakan **5.398 baris** berlabel valid.
   - Pengecekan teks kosong setelah cleaning (`empty_after_clean_removed`) = **0 baris**.
3. **Penanganan Data Duplikat:**
   - Terdeteksi 112 duplikat exact lowercase dan **151 duplikat setelah normalisasi P6**.
   - Duplikat ternormalisasi dihapus (`keep="first"`), menghasilkan **5.247 baris bersih** (`Negative`: 2.733 / 52,09%, `Positive`: 2.514 / 47,91%).
4. **Encoding Data Kategorikal:**
   - Target `Sentiment` dikodekan dengan `LabelEncoder` menjadi `Negative = 0` dan `Positive = 1`.
5. **Pembagian Data Training dan Testing (Sebelum Fit Vectorizer):**
   - Split **80% Training (4.197 ulasan)** dan **20% Testing (1.050 ulasan)** secara *stratified* (`random_state=42`):
     - Data Training: `Negative = 2.186`, `Positive = 2.011`.
     - Data Testing: `Negative = 547`, `Positive = 503`.
     - Overlap teks bersih antara train dan test = **0**.
   - Pada tahap pelatihan `MLPClassifier`, `early_stopping=True` (`validation_fraction=0.1`) menyisihkan 10% dari data training (~420 ulasan) sebagai validasi internal, sehingga proporsi efektif menjadi ~72% latih inti – 8% validasi – 20% uji.
6. **Ekstraksi Fitur & Normalisasi/Outlier:**
   - `TfidfVectorizer` hanya di-`fit` pada data training lalu di-`transform` ke data testing untuk mencegah *data leakage*.
   - Dihasilkan **5.000 fitur** (**2.115 Unigram** + **2.885 Bigram**).
   - Untuk penanganan *outlier* kosakata, parameter `min_df=2` menyaring *typo*/kata langka yang hanya muncul 1 dokumen, `sublinear_tf=True` meredam frekuensi kata ekstrem dalam satu ulasan, dan `norm='l2'` menyamakan norma panjang vektor setiap dokumen.

---

## Bab 5. Perancangan Backpropagation Neural Network

Model diimplementasikan menggunakan `sklearn.neural_network.MLPClassifier` pada [`src/modeling/train_bpnn.py`](../src/modeling/train_bpnn.py). Spesifikasi arsitektur **model terbaik** (`Model 2`) dan variasi parameter yang diuji adalah sebagai berikut:

| Komponen Arsitektur / Parameter | Nilai pada Model Terbaik (`Model 2`) | Penjelasan |
| :--- | :--- | :--- |
| **Topologi Jaringan** | `5000 -> 100 -> 50 -> 1` | Input Layer $\to$ Hidden Layer 1 $\to$ Hidden Layer 2 $\to$ Output Layer (arsitektur `MLP-3` Agiputra & Unjung, 2026) |
| **Jumlah Input Neuron** | `5.000` | Menerima 5.000 fitur TF-IDF (2.115 Unigram + 2.885 Bigram) |
| **Jumlah Hidden Layer** | `2` layer | Hidden Layer 1 = **100 neuron**, Hidden Layer 2 = **50 neuron** |
| **Fungsi Aktivasi Hidden Layer** | `ReLU` ($f(x) = \max(0, x)$) | Efisien secara komputasi pada vektor TF-IDF sparse dan mengurangi risiko *vanishing gradient* (Model 4 menguji pembanding `Tanh`) |
| **Jumlah Output Neuron** | `1` neuron | Klasifikasi biner (`0 = Negative`, `1 = Positive`) |
| **Fungsi Aktivasi Output** | `Logistic (Sigmoid)` ($\sigma(z) = \frac{1}{1+e^{-z}}$) | Menghasilkan keluaran probabilitas pada rentang $[0, 1]$ dengan ambang batas keputusan $0.5$ |
| **Total Parameter** | `505.201` parameter | `505.050` bobot koneksi ($5000\times 100 + 100\times 50 + 50\times 1$) + `151` bias ($100 + 50 + 1$) |
| **Learning Rate Awal** | `0.001` | Langkah pembaruan bobot (Model 3 menguji `0.0005`, Model 4 menguji `0.01`) |
| **Epoch** | `max_iter = 200` (konvergen di **epoch ke-13**) | Berhenti otomatis melalui *early stopping* saat skor validasi tidak membaik selama 10 epoch berturut-turut |
| **Batch Size** | `64` | Mini-batch gradient descent (Model 3 menguji `32`) |
| **Optimizer & Framework** | `Adam` (`scikit-learn MLPClassifier`) | Adaptive Moment Estimation (Model 4 membandingkan dengan `SGD` + `momentum=0.9`) |
| **Parameter Lain** | `alpha=0.001` (regularisasi L2), `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=10`, `random_state=42` | Mengendalikan overfitting dan menjaga *reproducibility* |

---

## Bab 6. Eksperimen Model

Dilakukan **4 eksperimen konfigurasi BPNN** pada split data latih (4.197) dan uji (1.050) yang identik:

| Model | Hidden Layer | Total Params | Aktivasi | Optimizer | LR | Batch | Alpha (L2) | Epoch Run | Train Acc | Test Acc | Train-Test Gap | Precision | Recall | F1-Score | ROC-AUC | Waktu (s) |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (BPNN 1-Layer)** | `64` | 320.129 | ReLU | Adam | 0.001 | 64 | 0.0005 | 19 | 0.9919 | 0.9429 | 0.0490 | 0.9624 | 0.9165 | 0.9389 | 0.9919 | 45.34 |
| **Model 2 (BPNN 2-Layer / Agiputra 2026)** | `100-50` | 505.201 | ReLU | Adam | 0.001 | 64 | 0.001 | 13 | 0.9859 | **0.9581** | **0.0278** | **0.9713** | 0.9404 | **0.9556** | 0.9928 | 54.31 |
| **Model 3 (BPNN 3-Layer + Reg)** | `128-64-32` | 650.497 | ReLU | Adam | 0.0005 | 32 | 0.005 | 13 | 0.9883 | 0.9543 | 0.0340 | 0.9470 | **0.9583** | 0.9526 | **0.9931** | 139.62 |
| **Model 4 (BPNN 2-Layer Tanh + SGD)** | `100-50` | 505.201 | Tanh | SGD (Mom 0.9) | 0.01 | 64 | 0.001 | 24 | 0.9831 | 0.9524 | 0.0307 | 0.9539 | 0.9463 | 0.9501 | 0.9928 | 62.49 |

---

## Bab 7. Analisis dan Perbandingan

### 7.1 Confusion Matrix Model Terbaik (`Model 2`) pada 1.050 Data Uji

| Label Aktual \ Prediksi | Prediksi Negative (0) | Prediksi Positive (1) |
| :--- | :---: | :---: |
| **Aktual Negative (0)** | **533 (TN)** | 14 (FP) |
| **Aktual Positive (1)** | 30 (FN) | **473 (TP)** |

- **Accuracy:** $(533 + 473) / 1050 = \mathbf{95,81\%}$
- **Precision:** $473 / (473 + 14) = \mathbf{97,13\%}$
- **Recall (Sensitivity):** $473 / (473 + 30) = \mathbf{94,04\%}$
- **Specificity:** $533 / (533 + 14) = \mathbf{97,44\%}$
- **F1-Score:** $\mathbf{95,56\%}$ \| **ROC-AUC:** $\mathbf{0,9928}$

Grafik perbandingan dan kurva pelatihan tersimpan di:
- `docs/screenshots/model_comparison_metrics.png`
- `docs/screenshots/best_model_confusion_matrix.png`
- `docs/screenshots/best_model_loss_curve.png`

### 7.2 Pembahasan Mengapa `Model 2` Terbaik & Analisis Error
1. **Keseimbangan Kapasitas dan Generalisasi:** `Model 2` (`100-50`, ReLU + Adam) meraih **F1-Score tertinggi (0,9556)** dan **Accuracy tertinggi (0,9581)** sekaligus **Train-Test Gap paling kecil (0,0278)**. `Model 1` (`64`) mengalami *overfitting* paling besar (`Train 0,9919` vs `Test 0,9429`, gap `0,0490`), sedangkan penambahan layer menjadi 3 lapis pada `Model 3` (`128-64-32`) menaikkan waktu latih lebih dari 2,5 kali lipat (139,62 detik vs 54,31 detik) namun tidak mengalahkan F1 maupun akurasi `Model 2`. Temuan ini sejalan dengan hasil empiris Agiputra & Unjung (2026) bahwa menambah kedalaman arsitektur MLP melebihi `100-50` tidak selalu meningkatkan F1 pada representasi TF-IDF.
2. **Perbandingan ReLU + Adam vs Tanh + SGD:** Pada arsitektur identik `100-50`, kombinasi `ReLU + Adam` (`Model 2`) konvergen lebih cepat (13 epoch vs 24 epoch) dan unggul pada Accuracy (`0,9581` vs `0,9524`) serta F1-Score (`0,9556` vs `0,9501`) dibanding `Tanh + SGD` (`Model 4`).
3. **Analisis Error (FP = 14 vs FN = 30):** Total kesalahan pada 1.050 data uji hanya 44 ulasan (4,19%), didominasi oleh **False Negative** (30 ulasan positif diprediksi negatif), mirip pola pada Agiputra & Unjung (2026) Table 13 (FN=164 vs FP=99 pada OOF). Pada ulasan berpolaritas campuran (mis. memuji harga murah namun mengeluhkan hal lain dalam satu kalimat), vektor *bag-of-ngrams* TF-IDF tidak menangkap struktur wacana jarak jauh secara utuh sehingga bobot kata negatif/netral dapat menggeser probabilitas di sekitar ambang $0.5$.
4. **Perbandingan dengan Penelitian Terdahulu:**
   - **Agiputra & Unjung (2026)** pada PRDECT-ID (5.400 baris, 5-fold `StratifiedGroupKFold`, arsitektur `100-50`) memperoleh rata-rata F1-score `0,9483` dan OOF accuracy `95,13%`. Hasil `Model 2` proyek ini (Accuracy `95,81%`, F1 `0,9556` pada single 80/20 split setelah penghapusan 2 missing target & 151 duplikat dengan `sublinear_tf=True` dan `min_df=2`) berada pada rentang performa yang sangat konsisten.
   - **Febrina (2025)** pada ulasan Shopee Kaggle dengan TF-IDF unigram + stopword removal + stemming memperoleh akurasi BPNN `87,5%` (F1 tidak dilaporkan). Tidak digunakannya stopword removal agresif (sehingga kata negasi tetap utuh) serta penambahan bigram berkontribusi terhadap performa lebih tinggi pada eksperimen ini (meskipun dataset yang dipakai berbeda).

---

## Bab 8. Aplikasi Streamlit & Kesimpulan

### 8.1 Pemetaan Aplikasi terhadap Ketentuan Dosen
Aplikasi dijalankan melalui `streamlit run app_unified.py` (atau `streamlit run app/main.py`) dan memiliki 3 halaman navigasi:
1. **Input data/fitur:** Kotak input ulasan (`st.text_area`) beserta 3 tombol contoh cepat (Positif, Negatif, Mengandung Negasi).
2. **Proses prediksi/klasifikasi:** Tombol `Klasifikasikan Sentimen` memanggil [`predict_review()`](../app/predictor.py) yang menjalankan normalisasi P6 $\to$ transformasi TF-IDF 5.000 fitur $\to$ inferensi model BPNN terlatih.
3. **Output hasil prediksi/klasifikasi:** Label sentimen (`Positive`/`Negative`), skor *Confidence* (%), jumlah fitur aktif (`X / 5.000`), probabilitas kedua kelas, teks ternormalisasi P6, kata negasi yang dipertahankan, serta daftar dan bobot TF-IDF unigram/bigram aktif.
4. **Informasi metode/model yang digunakan:** Ringkasan arsitektur (`5000 -> 100-50 -> 1`), aktivasi, optimizer, parameter lengkap, serta halaman khusus **Evaluasi & Fitur Model** (menampilkan identifikasi masalah, tabel fitur & referensi jurnal, tabel perbandingan 4 eksperimen, grafik metrik, confusion matrix, dan kurva loss) plus halaman **Vocabulary Checker** untuk memeriksa seluruh 5.000 kosakata model.
5. **Tampilan mudah digunakan:** Tata letak bersih, responsif, dan dilengkapi peringatan otomatis apabila ulasan tidak menyisakan kata valid atau 0 kata cocok dengan kosakata model.

### 8.2 Kesimpulan
Model BPNN terbaik adalah **`Model 2 (BPNN 2-Layer / Agiputra 2026)`** (`5000 -> 100 -> 50 -> 1`, ReLU/Sigmoid, Adam, lr `0.001`, batch `64`, `alpha=0.001`) dengan kinerja uji **Accuracy 95,81%**, **Precision 97,13%**, **Recall 94,04%**, **F1-Score 95,56%**, dan **ROC-AUC 0,9928**.

---

## Lampiran: Panduan Tanya-Jawab Kritis untuk Presentasi Dosen

1. **"Di judul ada kata *Berdasarkan Karakteristik Teks*, karakteristik teks apa yang masuk ke BPNN?"**
   > Dataset PRDECT-ID dipilih karena merepresentasikan karakteristik teks ulasan e-commerce Indonesia (bahasa informal, singkatan, pengulangan huruf, dan struktur frasa negasi — Agiputra & Unjung, 2026, Table 1). Karakteristik tersebut ditangani pada preprocessing P6 dan diekstraksi menjadi **5.000 fitur numerik TF-IDF (2.115 Unigram + 2.885 Bigram)** yang masuk ke input layer BPNN. Sementara itu, statistik panjang kata dan kata negasi yang diekstrak `extract_text_characteristics()` ditampilkan di UI sebagai alat transparansi, bukan kolom fitur terpisah di neural network.
2. **"Kenapa di kotak aplikasi cuma ada 1 input teks padahal input neuron BPNN-nya 5.000?"**
   > Pengguna cukup mengetikkan 1 teks ulasan mentah (`Customer Review`); di backend, `TfidfVectorizer` yang sudah di-`fit` pada 4.197 ulasan latih otomatis memetakan teks tersebut menjadi vektor 5.000 dimensi (2.115 bobot unigram + 2.885 bobot bigram).
3. **"Apakah kamus normalisasi slang pakai `new_kamusalay` seperti jurnal Agiputra & Unjung (2026)?"**
   > Kami jujur menjelaskan di kode maupun laporan bahwa jurnal acuan memakai `new_kamusalay` (Twitter), sedangkan proyek ini menggunakan **kamus slang e-commerce lokal terkurasi berisi 118 entri** (`SLANG_NORMALIZATION_MAP`) yang disesuaikan dengan singkatan dominan di PRDECT-ID (seperti `tdk`, `gk`, `blm`, `belom`, `gaada`, `jg`, `jd`, `bgt`, `seler`, `rekomen`).
4. **"Mengapa ada 2 baris yang dihapus saat missing value padahal PRDECT-ID seharusnya 5.400 baris?"**
   > Pada file `data/raw/PRDECT-ID Dataset.csv` yang berformat pemisah `;`, terdeteksi 2 baris (index 2556 dan 3840) yang kolom `Sentiment` dan `Emotion`-nya bernilai kosong (`NaN`). Sesuai praktik Data Science untuk supervised learning, baris tanpa label target tidak diimputasi melainkan dihapus sebelum proses deduplikasi (151 duplikat dihapus), menghasilkan 5.247 data bersih.
