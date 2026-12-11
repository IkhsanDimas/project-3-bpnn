"""Pelatihan model BPNN untuk klasifikasi sentimen ulasan produk e-commerce."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import seaborn as sns
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SCREENSHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"

# ===================================================================================
# TAHAP 5: PERANCANGAN BACKPROPAGATION NEURAL NETWORK (BPNN)
# Ketentuan: Arsitektur jaringan, parameter lengkap, eksperimen minimal 3 konfigurasi
# ===================================================================================

# -----------------------------------------------------------------------------------
# KONFIGURASI EKSPERIMEN MODEL BPNN (4 Eksperimen)
# Sesuai ketentuan: Minimal 3 eksperimen dengan konfigurasi berbeda
# -----------------------------------------------------------------------------------

EXPERIMENT_CONFIGS: list[dict[str, Any]] = [
    
    # ===================================================================================
    # MODEL 1: BPNN 1-LAYER (Arsitektur Sederhana)
    # ===================================================================================
    #
    # ARSITEKTUR JARINGAN LENGKAP:
    #   Input Layer  : 5000 neuron (1 neuron per fitur TF-IDF)
    #   Hidden Layer 1: 64 neuron
    #   Output Layer : 1 neuron (klasifikasi biner: 0=Negative, 1=Positive)
    #
    # VISUALISASI ARSITEKTUR:
    #   5000 → 64 → 1
    #   Input  HL1  Output
    #
    # PENJELASAN PARAMETER (SESUAI KETENTUAN TAHAP 5):
    #
    # 1. Jumlah Input Neuron: 5000
    #    Alasan: 1 neuron untuk setiap fitur TF-IDF (5000 fitur total)
    #
    # 2. Jumlah Hidden Layer: 1 layer
    #    Jumlah Neuron: 64 neuron
    #
    # 3. Fungsi Aktivasi Hidden Layer: ReLU (Rectified Linear Unit)
    #    Formula: f(x) = max(0, x)
    #    Cara kerja: Jika input negatif → output 0, jika positif → output = input
    #    Alasan: ReLU cepat komputasi + mengatasi vanishing gradient problem
    #
    # 4. Jumlah Output Neuron: 1 neuron
    #    Alasan: Klasifikasi biner cukup 1 neuron
    #
    # 5. Fungsi Aktivasi Output: Logistic (Sigmoid)
    #    Formula: f(x) = 1 / (1 + e^-x)
    #    Output range: 0 sampai 1 (interpretasi sebagai probabilitas)
    #    Klasifikasi: Output >= 0.5 → Positive (1), Output < 0.5 → Negative (0)
    #
    # 6. Learning Rate: 0.001
    #    Seberapa besar step update bobot setiap iterasi
    #
    # 7. Epoch: 200 (maksimal)
    #    Actual: Converged di epoch 13 (early stopping aktif)
    #    1 epoch = 1 kali proses semua training data (4200 ulasan)
    #
    # 8. Batch Size: 64 sampel
    #    Proses: 4200 training data dibagi jadi 4200/64 = 66 batch per epoch
    #    Mini-batch gradient descent: Update bobot setiap 64 sampel (lebih stabil)
    #
    # 9. Optimizer: Adam (Adaptive Moment Estimation)
    #    Cara kerja: Kombinasi momentum + adaptive learning rate per parameter
    #    Lebih cepat converge dibanding SGD biasa
    #
    # 10. Parameter Lain:
    #     - alpha=0.0005: Regularisasi L2 (mencegah overfitting)
    #     - early_stopping=True: Stop jika tidak ada peningkatan 10 epoch
    #     - validation_fraction=0.1: 10% training data (420 ulasan) untuk validasi
    #     - n_iter_no_change=10: Patience untuk early stopping
    #     - random_state=42: Seed untuk reproducibility
    #
    # ALUR FORWARD PROPAGATION MODEL 1:
    #   STEP 1: Input → Vector 5000 angka (hasil TF-IDF)
    #   STEP 2: Hidden Layer 1 → 5000 × 64 bobot → 64 output → ReLU activation
    #   STEP 3: Output Layer → 64 × 1 bobot → 1 output → Sigmoid → probabilitas 0-1
    #   STEP 4: Klasifikasi → Jika >= 0.5: Positive, jika < 0.5: Negative
    #
    # TOTAL PARAMETER: 5000×64 + 64×1 = 320,064 bobot
    #
    # HASIL EVALUASI MODEL 1:
    #   - Accuracy: 95.05% (999 benar dari 1050 test)
    #   - F1-Score: 94.64%
    #   - Precision: 98.29%
    #   - Recall: 91.25%
    #   - Training Time: ~18 detik
    {
        "name": "Model 1 (BPNN 1-Layer)",
        "hidden_layer_sizes": (64,),  # Tuple 1 elemen = 1 hidden layer dengan 64 neuron
        "hidden_label": "64",
        "activation": "relu",  # ReLU untuk hidden layer
        "activation_label": "ReLU",
        "solver": "adam",  # Adam optimizer
        "optimizer_label": "Adam",
        "learning_rate_init": 0.001,  # Learning rate awal
        "batch_size": 64,  # 64 sampel per batch
        "max_iter": 200,  # Maksimal 200 epoch
        "alpha": 0.0005,  # Regularisasi L2
        "momentum": 0.9,  # Momentum (tidak dipakai Adam, tapi disimpan untuk referensi)
    },
    
    # ===================================================================================
    # MODEL 2: BPNN 2-LAYER (Referensi Jurnal)
    # ===================================================================================
    #
    # ARSITEKTUR JARINGAN LENGKAP:
    #   Input Layer  : 5000 neuron
    #   Hidden Layer 1: 100 neuron
    #   Hidden Layer 2: 50 neuron
    #   Output Layer : 1 neuron
    #
    # VISUALISASI ARSITEKTUR:
    #   5000 → 100 → 50 → 1
    #   Input  HL1   HL2  Output
    #
    # PENJELASAN PARAMETER:
    #
    # 1. Jumlah Hidden Layer: 2 layer
    #    Hidden Layer 1: 100 neuron
    #    Hidden Layer 2: 50 neuron
    #    Arsitektur piramida: 5000 → 100 → 50 → 1
    #
    # 2. Fungsi Aktivasi: ReLU (sama dengan Model 1)
    #
    # 3. Learning Rate: 0.001 (sama dengan Model 1)
    #
    # 4. Batch Size: 64 (sama dengan Model 1)
    #
    # 5. Regularisasi: alpha=0.001 (lebih kecil dari Model 1)
    #
    # ALUR FORWARD PROPAGATION MODEL 2:
    #   STEP 1: Input → 5000 angka
    #   STEP 2: Hidden Layer 1 → 5000×100 bobot → 100 output → ReLU
    #   STEP 3: Hidden Layer 2 → 100×50 bobot → 50 output → ReLU
    #   STEP 4: Output Layer → 50×1 bobot → 1 output → Sigmoid
    #   STEP 5: Klasifikasi → Threshold 0.5
    #
    # TOTAL PARAMETER: 5000×100 + 100×50 + 50×1 = 505,050 bobot
    #
    # HASIL EVALUASI MODEL 2:
    #   - Accuracy: 96.57%
    #   - F1-Score: 96.37%
    #   - Training Time: ~51 detik
    #
    # REFERENSI ARSITEKTUR:
    #   Model ini mengikuti arsitektur dari penelitian tentang klasifikasi
    #   sentimen ulasan produk menggunakan BPNN untuk bahasa Indonesia
    {
        "name": "Model 2 (BPNN 2-Layer / Jurnal)",
        "hidden_layer_sizes": (100, 50),  # Tuple 2 elemen = 2 hidden layer
        "hidden_label": "100-50",
        "activation": "relu",
        "activation_label": "ReLU",
        "solver": "adam",
        "optimizer_label": "Adam",
        "learning_rate_init": 0.001,
        "batch_size": 64,
        "max_iter": 200,
        "alpha": 0.001,  # Regularisasi lebih kecil
        "momentum": 0.9,
    },
    
    # ===================================================================================
    # MODEL 3: BPNN 3-LAYER + REGULARIZATION ⭐ BEST MODEL
    # ===================================================================================
    #
    # ARSITEKTUR JARINGAN LENGKAP:
    #   Input Layer  : 5000 neuron
    #   Hidden Layer 1: 128 neuron
    #   Hidden Layer 2: 64 neuron
    #   Hidden Layer 3: 32 neuron
    #   Output Layer : 1 neuron
    #
    # VISUALISASI ARSITEKTUR:
    #   5000 → 128 → 64 → 32 → 1
    #   Input  HL1   HL2  HL3  Output
    #
    # PENJELASAN PARAMETER:
    #
    # 1. Jumlah Hidden Layer: 3 layer (paling dalam dari 4 model)
    #    Hidden Layer 1: 128 neuron (paling banyak, tangkap fitur detail)
    #    Hidden Layer 2: 64 neuron (setengah dari layer 1, fitur mid-level)
    #    Hidden Layer 3: 32 neuron (paling sedikit, fitur high-level abstrak)
    #    Formula: Setiap layer = setengah dari layer sebelumnya (128→64→32)
    #
    # 2. Learning Rate: 0.0005 (LEBIH KECIL dari Model 1 & 2)
    #    Alasan: Jaringan lebih dalam butuh learning rate lebih kecil (lebih stabil)
    #    Learning rate kecil = perubahan bobot lebih halus = training lebih stabil
    #
    # 3. Batch Size: 32 (LEBIH KECIL dari Model 1 & 2 yang 64)
    #    Alasan: Batch kecil = gradient update lebih sering = training lebih stabil
    #    Trade-off: Training lebih lama, tapi lebih akurat
    #
    # 4. Regularisasi: alpha=0.005 (PALING BESAR dari semua model)
    #    Alasan: Jaringan lebih dalam = risiko overfitting lebih tinggi
    #    Regularisasi besar mencegah bobot terlalu besar (overfitting)
    #
    # ALUR FORWARD PROPAGATION MODEL 3:
    #   STEP 1: Input → 5000 angka
    #   STEP 2: Hidden Layer 1 → 5000×128 bobot → 128 output → ReLU
    #   STEP 3: Hidden Layer 2 → 128×64 bobot → 64 output → ReLU
    #   STEP 4: Hidden Layer 3 → 64×32 bobot → 32 output → ReLU
    #   STEP 5: Output Layer → 32×1 bobot → 1 output → Sigmoid
    #   STEP 6: Klasifikasi → Threshold 0.5
    #
    # TOTAL PARAMETER: 5000×128 + 128×64 + 64×32 + 32×1 = 650,272 bobot
    #
    # HASIL EVALUASI MODEL 3: ⭐ TERBAIK!
    #   - Accuracy: 97.05% (1019 benar dari 1050 test)
    #   - F1-Score: 96.88%
    #   - Precision: 98.16%
    #   - Recall: 95.63%
    #   - ROC-AUC: 99.20%
    #   - Training Time: ~73 detik
    #   - Confusion Matrix:
    #       TN=538 (True Negative), FP=9 (False Positive)
    #       FN=22 (False Negative), TP=481 (True Positive)
    #
    # KENAPA MODEL INI TERBAIK:
    #   - Arsitektur lebih dalam menangkap pola kompleks
    #   - Regularisasi tinggi mencegah overfitting
    #   - Learning rate & batch size kecil = training stabil
    #   - Balance antara kompleksitas & generalisasi
    {
        "name": "Model 3 (BPNN 3-Layer + Reg)",
        "hidden_layer_sizes": (128, 64, 32),  # Tuple 3 elemen = 3 hidden layer
        "hidden_label": "128-64-32",
        "activation": "relu",
        "activation_label": "ReLU",
        "solver": "adam",
        "optimizer_label": "Adam",
        "learning_rate_init": 0.0005,  # Learning rate lebih kecil
        "batch_size": 32,  # Batch size lebih kecil
        "max_iter": 200,
        "alpha": 0.005,  # Regularisasi lebih besar
        "momentum": 0.9,
    },
    
    # ===================================================================================
    # MODEL 4: BPNN TANH + SGD (Eksperimen Alternatif)
    # ===================================================================================
    #
    # ARSITEKTUR JARINGAN LENGKAP:
    #   Input Layer  : 5000 neuron
    #   Hidden Layer 1: 100 neuron
    #   Hidden Layer 2: 50 neuron
    #   Output Layer : 1 neuron
    #
    # PERBEDAAN DENGAN MODEL 2:
    #   Model 4 sama arsitekturnya dengan Model 2 (100-50), TAPI berbeda di:
    #   1. Fungsi Aktivasi: Tanh (bukan ReLU)
    #   2. Optimizer: SGD (bukan Adam)
    #
    # PENJELASAN PARAMETER:
    #
    # 1. Fungsi Aktivasi: Tanh (Hyperbolic Tangent)
    #    Formula: f(x) = (e^x - e^-x) / (e^x + e^-x)
    #    Output range: -1 sampai +1 (berbeda dengan ReLU yang 0 sampai ∞)
    #    Alasan eksperimen: Tanh zero-centered (output bisa negatif)
    #    → Kadang lebih baik untuk data tertentu
    #
    # 2. Optimizer: SGD (Stochastic Gradient Descent) dengan Momentum
    #    Cara kerja: Update bobot dengan gradient + momentum
    #    Momentum=0.9: Gunakan 90% gradient sebelumnya untuk smooth update
    #    Berbeda dengan Adam yang adaptive, SGD fixed learning rate
    #
    # 3. Learning Rate: 0.01 (LEBIH BESAR dari Model 1,2,3)
    #    Alasan: SGD butuh learning rate lebih besar dari Adam
    #    Adam adaptive → bisa pakai lr kecil
    #    SGD fixed → butuh lr lebih besar untuk converge
    #
    # ALUR FORWARD PROPAGATION MODEL 4:
    #   STEP 1: Input → 5000 angka
    #   STEP 2: Hidden Layer 1 → 5000×100 → 100 output → Tanh (-1 sampai +1)
    #   STEP 3: Hidden Layer 2 → 100×50 → 50 output → Tanh (-1 sampai +1)
    #   STEP 4: Output Layer → 50×1 → 1 output → Sigmoid (0 sampai 1)
    #   STEP 5: Klasifikasi → Threshold 0.5
    #
    # TOTAL PARAMETER: 505,050 bobot (sama dengan Model 2)
    #
    # HASIL EVALUASI MODEL 4:
    #   - Accuracy: 96.48%
    #   - F1-Score: 96.24%
    #   - Training Time: ~55 detik
    #
    # TUJUAN EKSPERIMEN MODEL 4:
    #   Membandingkan apakah kombinasi Tanh + SGD bisa mengalahkan ReLU + Adam
    #   Hasil: Accuracy 96.48% (lebih rendah dari Model 3 yang 97.05%)
    #   Kesimpulan: Untuk dataset ini, ReLU + Adam lebih optimal
    {
        "name": "Model 4 (BPNN Tanh + SGD)",
        "hidden_layer_sizes": (100, 50),
        "hidden_label": "100-50",
        "activation": "tanh",  # Tanh activation (bukan ReLU)
        "activation_label": "Tanh",
        "solver": "sgd",  # SGD optimizer (bukan Adam)
        "optimizer_label": "SGD (Momentum 0.9)",
        "learning_rate_init": 0.01,  # Learning rate lebih besar untuk SGD
        "batch_size": 64,
        "max_iter": 200,
        "alpha": 0.001,
        "momentum": 0.9,  # Momentum untuk SGD
    },
]


def _save_evaluation_plots(
    results_table: list[dict[str, Any]],
    best_cm: np.ndarray,
    best_model_name: str,
) -> None:
    """Menyimpan grafik perbandingan eksperimen dan confusion matrix model terbaik."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    names = [r["Model"] for r in results_table]
    accs = [r["Accuracy"] for r in results_table]
    f1s = [r["F1-Score"] for r in results_table]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2563EB")
    ax.bar(x + width / 2, f1s, width, label="F1-Score", color="#059669")
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("Skor Evaluasi")
    ax.set_title("Perbandingan Kinerja 4 Konfigurasi BPNN (Data Uji)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in ax.containers:
        ax.bar_label(bar, fmt="%.3f", fontsize=8, padding=2)
    plt.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)

    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        ax=ax_cm,
    )
    ax_cm.set_xlabel("Prediksi Model")
    ax_cm.set_ylabel("Label Aktual")
    ax_cm.set_title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    fig_cm.savefig(SCREENSHOTS_DIR / "best_model_confusion_matrix.png", dpi=160)
    plt.close(fig_cm)


def run_experiments() -> dict[str, Any]:
    """Melatih seluruh konfigurasi BPNN, memilih model terbaik, dan menyimpan artefak."""
    # ========================================================================
    # TAHAP 6: EKSPERIMEN DAN PELATIHAN MODEL BPNN
    # ========================================================================
    # Bagian ini menjalankan proses pelatihan untuk 4 konfigurasi BPNN yang
    # telah dirancang, mengevaluasi performa masing-masing model, lalu
    # memilih model terbaik berdasarkan metrik F1-Score.
    #
    # ALUR PROSES:
    # 1. Load dataset TF-IDF dari hasil preprocessing
    # 2. Loop untuk setiap konfigurasi model:
    #    a. Inisialisasi MLPClassifier dengan parameter dari EXPERIMENT_CONFIGS
    #    b. Training model dengan backpropagation (fit)
    #    c. Evaluasi model pada data train dan test
    #    d. Hitung metrik: Accuracy, Precision, Recall, F1-Score, ROC-AUC
    # 3. Pilih model terbaik berdasarkan F1-Score tertinggi
    # 4. Simpan model terbaik, confusion matrix, dan laporan JSON
    # ========================================================================

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    # ↑ Buat folder artifacts/ jika belum ada untuk menyimpan hasil eksperimen
    #
    # Fungsi: Menyimpan semua output eksperimen (model, grafik, JSON) di satu lokasi
    # Alasan: Organisasi file agar mudah ditemukan dan tidak tercampur dengan source code
    # Output: Folder "artifacts/" di root project

    # ------------------------------------------------------------------------
    # TAHAP 6a: LOAD DATA TF-IDF HASIL PREPROCESSING
    # ------------------------------------------------------------------------
    # Data yang digunakan adalah representasi numerik (TF-IDF) dari teks ulasan
    # yang sudah dibersihkan dan diproses pada tahap preprocessing.
    # ------------------------------------------------------------------------

    X_train = sparse.load_npz(PROCESSED_DIR / "X_train_tfidf.npz")
    # ↑ Load matriks TF-IDF untuk data training
    #
    # Fungsi: Memuat representasi numerik dari teks ulasan training yang sudah
    #         dikonversi menjadi vektor TF-IDF pada tahap preprocessing
    # Proses: 
    #   1. File X_train_tfidf.npz berisi matriks sparse (banyak nilai 0) ukuran
    #      (n_samples_train, 5000) → contoh: (2400, 5000) untuk 2400 ulasan
    #   2. Setiap baris = 1 ulasan, setiap kolom = 1 kata dari vocabulary (5000 kata)
    #   3. Nilai di setiap sel = bobot TF-IDF kata tersebut di ulasan tersebut
    #      Contoh baris 1: [0.0, 0.0, 0.42, 0.0, ..., 0.15] → kata ke-3 bobot 0.42
    # Format: scipy.sparse.csr_matrix untuk efisiensi memori (90% nilai adalah 0)
    # Output: X_train dengan shape (n_train, 5000)

    X_test = sparse.load_npz(PROCESSED_DIR / "X_test_tfidf.npz")
    # ↑ Load matriks TF-IDF untuk data testing
    #
    # Fungsi: Memuat representasi numerik dari teks ulasan testing
    # Proses: Sama seperti X_train, tapi untuk data testing
    #   - Contoh shape: (600, 5000) untuk 600 ulasan testing
    #   - Vocabulary SAMA dengan X_train (5000 kata yang sama)
    #   - Hanya nilai TF-IDF yang berbeda karena isi ulasan berbeda
    # Alasan: Data test terpisah untuk evaluasi objektif (model belum pernah lihat)
    # Output: X_test dengan shape (n_test, 5000)

    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    # ↑ Load label sentimen untuk data training
    #
    # Fungsi: Memuat label target (0=negatif, 1=positif) untuk setiap ulasan training
    # Proses:
    #   1. File y_train.npy berisi array 1 dimensi dengan nilai 0 atau 1
    #   2. Contoh: [1, 0, 1, 1, 0, ...] dengan panjang = jumlah ulasan training
    #   3. Index array SESUAI dengan baris di X_train
    #      y_train[0]=1 → X_train baris ke-0 adalah ulasan positif
    #      y_train[1]=0 → X_train baris ke-1 adalah ulasan negatif
    # Format: numpy array 1D dengan dtype int (0 atau 1)
    # Output: y_train dengan shape (n_train,) → contoh: (2400,)

    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    # ↑ Load label sentimen untuk data testing
    #
    # Fungsi: Memuat label target untuk data testing (ground truth)
    # Proses: Sama seperti y_train, berisi label 0/1 untuk setiap ulasan test
    #   - Contoh: [0, 0, 1, 1, 0, ...] dengan panjang = jumlah ulasan testing
    #   - Index SESUAI dengan baris di X_test
    # Alasan: Digunakan untuk menghitung akurasi model → bandingkan prediksi vs y_test
    # Output: y_test dengan shape (n_test,) → contoh: (600,)

    with (PROCESSED_DIR / "preprocessing_report.json").open("r", encoding="utf-8") as f:
        prep_report = json.load(f)
    # ↑ Load laporan preprocessing untuk mendapatkan informasi dataset
    #
    # Fungsi: Membaca file JSON hasil preprocessing yang berisi metadata dataset
    # Proses:
    #   1. Buka file preprocessing_report.json dengan encoding UTF-8
    #   2. Parse JSON menjadi dictionary Python
    #   3. prep_report berisi: train_rows, test_rows, split_ratio, dll
    # Alasan: Informasi ini akan disertakan dalam laporan akhir eksperimen
    #         sehingga hasil dapat direproduksi dan dijelaskan lengkap
    # Output: Dictionary prep_report, contoh: {"train_rows": 2400, "test_rows": 600, ...}

    n_features = int(X_train.shape[1])
    # ↑ Hitung jumlah fitur input (neuron input layer)
    #
    # Fungsi: Mendapatkan dimensi fitur dari matriks TF-IDF
    # Proses:
    #   1. X_train.shape = (n_samples, n_features) → contoh: (2400, 5000)
    #   2. X_train.shape[1] mengambil kolom kedua → 5000
    #   3. Convert ke integer untuk konsistensi tipe data
    # Alasan: Jumlah neuron input layer BPNN = jumlah fitur TF-IDF
    #         Model harus menerima vektor dengan panjang yang sama dengan n_features
    # Output: n_features = 5000 (sesuai max_features TfidfVectorizer)

    experiments_table: list[dict[str, Any]] = []
    # ↑ Inisialisasi list untuk menyimpan hasil evaluasi semua model
    #
    # Fungsi: Menampung metrik performa setiap model dalam bentuk dictionary
    # Proses:
    #   1. Setiap iterasi loop training akan append 1 dictionary ke list ini
    #   2. Dictionary berisi: nama model, akurasi, precision, recall, F1, dll
    #   3. Contoh isi: [{"Model": "Model 1", "Accuracy": 0.8534, ...}, {...}, ...]
    # Alasan: Untuk membandingkan performa 4 model dan membuat tabel hasil eksperimen
    # Output: List of dict yang akan disimpan di JSON dan ditampilkan sebagai tabel

    trained_records: list[dict[str, Any]] = []
    # ↑ Inisialisasi list untuk menyimpan model terlatih dan data evaluasinya
    #
    # Fungsi: Menampung objek model terlatih + metrik + confusion matrix
    # Proses:
    #   1. Setiap iterasi akan append dictionary berisi:
    #      {"cfg": konfigurasi model, "row": metrik, "model": objek MLPClassifier,
    #       "cm": confusion matrix}
    #   2. Objek model disimpan agar bisa dipilih yang terbaik nanti
    # Alasan: Kita perlu menyimpan model itu sendiri (bukan hanya metrik) untuk
    #         kemudian memilih dan menyimpan model terbaik ke file .joblib
    # Output: List of dict berisi 4 record (satu per model)

    # ------------------------------------------------------------------------
    # TAHAP 6b: LOOP TRAINING DAN EVALUASI UNTUK SETIAP KONFIGURASI
    # ------------------------------------------------------------------------
    # Bagian ini melatih 4 model BPNN dengan konfigurasi berbeda, kemudian
    # mengevaluasi masing-masing untuk dibandingkan performanya.
    # ------------------------------------------------------------------------

    for cfg in EXPERIMENT_CONFIGS:
        # ↑ Loop untuk setiap konfigurasi model dalam EXPERIMENT_CONFIGS
        #
        # Fungsi: Iterasi melalui 4 konfigurasi BPNN yang telah didefinisikan
        # Proses:
        #   1. EXPERIMENT_CONFIGS adalah list of dict (4 model) → lihat baris ~36-335
        #   2. cfg = dictionary satu model dengan key: name, hidden_layer_sizes,
        #      activation, solver, learning_rate_init, batch_size, max_iter, dll
        #   3. Loop berjalan 4 kali: Model 1 → Model 2 → Model 3 → Model 4
        # Alasan: Eksperimen membandingkan beberapa arsitektur untuk menemukan terbaik
        # Output: Setiap iterasi menghasilkan 1 model terlatih + evaluasinya
        model = MLPClassifier(
            hidden_layer_sizes=cfg["hidden_layer_sizes"],
            activation=cfg["activation"],
            solver=cfg["solver"],
            learning_rate_init=cfg["learning_rate_init"],
            batch_size=cfg["batch_size"],
            max_iter=cfg["max_iter"],
            alpha=cfg["alpha"],
            momentum=cfg["momentum"],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42,
        )
        # ↑ Inisialisasi model BPNN (Multi-Layer Perceptron) dengan konfigurasi spesifik
        #
        # Fungsi: Membuat objek MLPClassifier scikit-learn dengan parameter dari cfg
        # Proses DETAIL SETIAP PARAMETER:
        #
        # 1. hidden_layer_sizes = cfg["hidden_layer_sizes"]
        #    → Arsitektur hidden layer, contoh: (128, 64, 32) untuk 3 layer
        #    → Model 1: (64,) = 1 hidden layer 64 neuron
        #    → Model 3: (128, 64, 32) = 3 hidden layer dengan 128, 64, 32 neuron
        #    → Menentukan kompleksitas model dan kapasitas learning
        #
        # 2. activation = cfg["activation"]
        #    → Fungsi aktivasi untuk hidden layer, contoh: "relu" atau "tanh"
        #    → ReLU: f(x) = max(0, x) → output 0 jika x<0, x jika x≥0
        #    → Tanh: f(x) = (e^x - e^-x)/(e^x + e^-x) → output antara -1 dan 1
        #    → Digunakan setelah weighted sum di setiap neuron hidden layer
        #
        # 3. solver = cfg["solver"]
        #    → Algoritma optimasi untuk update bobot, contoh: "adam" atau "sgd"
        #    → Adam: adaptive learning rate, menggabungkan momentum + RMSProp
        #    → SGD: stochastic gradient descent dengan momentum
        #    → Menentukan bagaimana bobot diperbarui saat backpropagation
        #
        # 4. learning_rate_init = cfg["learning_rate_init"]
        #    → Learning rate awal, contoh: 0.001 atau 0.01
        #    → Menentukan seberapa besar langkah update bobot per iterasi
        #    → Contoh: bobot_baru = bobot_lama - (learning_rate × gradient)
        #    → Jika 0.001 → update kecil/lambat tapi stabil
        #    → Jika 0.01 → update besar/cepat tapi bisa overshoot
        #
        # 5. batch_size = cfg["batch_size"]
        #    → Jumlah sampel per mini-batch untuk training, contoh: 32 atau 64
        #    → Training data dibagi menjadi batch-batch kecil
        #    → Contoh: 2400 data training, batch 32 → 75 batch per epoch
        #    → Setiap batch: forward prop → loss → backward prop → update bobot
        #    → Batch lebih kecil = update lebih sering, lebih noisy tapi lebih cepat
        #
        # 6. max_iter = cfg["max_iter"]
        #    → Maksimum epoch (iterasi penuh dataset), contoh: 300 atau 500
        #    → 1 epoch = model melihat seluruh data training 1 kali
        #    → Contoh: 300 epoch dengan 75 batch → 22,500 iterasi update bobot
        #    → Bisa berhenti lebih awal jika early_stopping aktif
        #
        # 7. alpha = cfg["alpha"]
        #    → Parameter regularisasi L2, contoh: 0.0001
        #    → Menambahkan penalty pada bobot yang terlalu besar
        #    → Loss total = loss data + (alpha × sum(bobot²))
        #    → Mencegah overfitting dengan membatasi kompleksitas model
        #
        # 8. momentum = cfg["momentum"]
        #    → Momentum untuk SGD solver, contoh: 0.9
        #    → Mempercepat konvergensi dengan "mengingat" arah update sebelumnya
        #    → Update = momentum × update_sebelumnya + learning_rate × gradient
        #    → Membantu melewati local minima dan mempercepat learning
        #
        # 9. early_stopping = True
        #    → Hentikan training jika validation loss tidak membaik
        #    → 10% data training dipisahkan sebagai validation set
        #    → Jika loss validation tidak turun selama 10 epoch → stop
        #    → Mencegah overfitting dan menghemat waktu training
        #
        # 10. validation_fraction = 0.1
        #     → Proporsi data training untuk validation, 10% = 0.1
        #     → Contoh: 2400 training → 2160 untuk training, 240 untuk validation
        #     → Validation digunakan untuk menghitung loss dan early stopping
        #
        # 11. n_iter_no_change = 10
        #     → Toleransi epoch tanpa perbaikan sebelum early stopping
        #     → Jika validation loss tidak turun selama 10 epoch berturut → stop
        #     → Contoh: epoch 50 loss=0.3, epoch 60 loss=0.3 → stop di epoch 60
        #
        # 12. random_state = 42
        #     → Seed untuk random number generator agar hasil reproducible
        #     → Memastikan inisialisasi bobot sama setiap run
        #     → Angka 42 adalah konvensi (dari "Hitchhiker's Guide to the Galaxy")
        #
        # Alasan: Konfigurasi lengkap diperlukan agar model dapat dilatih dengan optimal
        #         dan sesuai dengan desain eksperimen (4 variasi arsitektur/hyperparameter)
        # Output: Objek MLPClassifier yang siap dilatih (bobot masih random)

        start = time.perf_counter()
        # ↑ Catat waktu mulai training (untuk mengukur durasi)
        #
        # Fungsi: Mengambil timestamp presisi tinggi sebelum training dimulai
        # Proses: perf_counter() memberikan waktu dalam detik dengan presisi nanosecond
        # Alasan: Untuk mengukur efisiensi model (berapa lama training berlangsung)
        # Output: Float timestamp, contoh: 1234567890.123456

        model.fit(X_train, y_train)
        # ↑ TRAINING MODEL dengan algoritma BACKPROPAGATION
        #
        # Fungsi: Melatih model BPNN dengan data training untuk mempelajari pola sentimen
        # Proses BACKPROPAGATION DETAIL (Tahap 6b - Pelatihan):
        #
        # === INISIALISASI (Epoch 0) ===
        # 1. Model menginisialisasi semua bobot (weights) dan bias secara random
        #    → Bobot antar layer: W_input_to_hidden, W_hidden_to_hidden, W_hidden_to_output
        #    → Contoh: W_input_to_hidden shape (5000, 128) untuk Model 3 layer pertama
        #    → Nilai awal: random kecil dari distribusi normal, contoh: [-0.01, 0.01]
        #
        # === LOOP UNTUK SETIAP EPOCH ===
        # (1 epoch = model melihat seluruh 2400 data training 1 kali)
        #
        # 2. BAGI DATA MENJADI MINI-BATCH
        #    → Data training (2400 sampel) dibagi menjadi batch-batch kecil
        #    → Contoh: batch_size=32 → ada 75 batch (2400 / 32 = 75)
        #    → Batch 1: sampel 0-31, Batch 2: sampel 32-63, ..., Batch 75: sampel 2368-2399
        #    → Setiap batch diproses satu per satu
        #
        # === LOOP UNTUK SETIAP BATCH ===
        #
        # 3. FORWARD PROPAGATION (Prediksi)
        #    → Contoh untuk 1 sampel dalam batch (ulasan "barang bagus cepat sampai"):
        #
        #    a. INPUT LAYER
        #       Input = vektor TF-IDF (5000 fitur)
        #       Contoh: [0.0, 0.42, 0.0, 0.15, ..., 0.0] ← bobot kata "bagus"=0.42, "cepat"=0.15
        #
        #    b. HIDDEN LAYER 1 (contoh Model 3: 128 neuron)
        #       Untuk setiap neuron hidden:
        #         - Weighted sum = (input[0] × W[0,neuron]) + (input[1] × W[1,neuron]) + ... + bias
        #           Contoh neuron ke-5: z1[5] = (0×0.01) + (0.42×-0.03) + ... + 0.1 = 0.87
        #         - Activation = ReLU(z1[5]) = max(0, 0.87) = 0.87
        #       Output hidden layer 1 = [0.0, 0.34, 0.0, 0.92, ..., 0.87] (128 nilai)
        #
        #    c. HIDDEN LAYER 2 (64 neuron)
        #       Input = output dari hidden layer 1 (128 nilai)
        #       Proses sama: weighted sum → activation ReLU
        #       Output hidden layer 2 = [0.15, 0.0, 0.73, ..., 0.42] (64 nilai)
        #
        #    d. HIDDEN LAYER 3 (32 neuron)
        #       Input = output dari hidden layer 2 (64 nilai)
        #       Output hidden layer 3 = [0.21, 0.88, 0.0, ..., 0.56] (32 nilai)
        #
        #    e. OUTPUT LAYER (1 neuron untuk binary classification)
        #       Input = output dari hidden layer 3 (32 nilai)
        #       Weighted sum: z_out = sum(hidden3 × W_out) + bias_out
        #       Activation = Sigmoid(z_out) = 1 / (1 + e^(-z_out))
        #       Output = probabilitas [0.0 - 1.0], contoh: 0.83
        #       → 0.83 = model memprediksi 83% kemungkinan sentimen POSITIF
        #
        # 4. HITUNG LOSS (Kesalahan Prediksi)
        #    → Loss function = Binary Cross-Entropy
        #    → Formula: Loss = -[y × log(ŷ) + (1-y) × log(1-ŷ)]
        #    → Contoh: label aktual y=1 (positif), prediksi ŷ=0.83
        #      Loss = -[1 × log(0.83) + 0 × log(0.17)] = -(-0.186) = 0.186
        #    → Jika prediksi sempurna (ŷ=1 saat y=1) → Loss = 0
        #    → Jika prediksi salah total (ŷ=0 saat y=1) → Loss = ∞
        #    → Loss untuk batch = rata-rata loss dari 32 sampel dalam batch
        #
        # 5. BACKWARD PROPAGATION (Hitung Gradient)
        #    → Tujuan: Hitung seberapa besar setiap bobot berkontribusi ke error
        #    → Menggunakan chain rule kalkulus untuk propagasi error mundur
        #
        #    a. OUTPUT LAYER
        #       Gradient output = (prediksi - label_aktual) × turunan_sigmoid
        #       Contoh: (0.83 - 1.0) × 0.14 = -0.024
        #       → Bobot yang mengarah ke output perlu dikurangi (arah negatif)
        #
        #    b. HIDDEN LAYER 3
        #       Gradient = gradient_output × W_output × turunan_ReLU
        #       → Error dari output di-propagate mundur ke layer sebelumnya
        #       → Setiap neuron mendapat "bagian tanggung jawab" dari error total
        #
        #    c. HIDDEN LAYER 2 dan 1
        #       Proses sama, gradient di-propagate terus ke layer sebelumnya
        #       Hingga sampai ke input layer
        #
        # 6. UPDATE BOBOT (Gradient Descent)
        #    → Untuk setiap bobot di seluruh network:
        #      Bobot_baru = Bobot_lama - (learning_rate × gradient + regularisasi)
        #    
        #    → Contoh dengan learning_rate=0.001:
        #      W[5,10]_baru = 0.023 - (0.001 × (-0.024)) = 0.023 + 0.000024 = 0.023024
        #      → Bobot naik sedikit karena gradient negatif (prediksi terlalu rendah)
        #
        #    → Contoh dengan momentum (SGD):
        #      Velocity = 0.9 × velocity_lama + 0.001 × gradient
        #      Bobot_baru = Bobot_lama - velocity
        #      → Momentum membuat update lebih smooth dan cepat konvergen
        #
        #    → Contoh dengan Adam optimizer:
        #      1. Hitung first moment (rata-rata gradient)
        #      2. Hitung second moment (rata-rata gradient kuadrat)
        #      3. Update bobot dengan adaptive learning rate per parameter
        #      → Adam otomatis menyesuaikan learning rate untuk setiap bobot
        #
        # 7. ULANGI untuk batch berikutnya (batch 2, 3, ..., 75)
        #    → Setiap batch: forward prop → loss → backward prop → update bobot
        #
        # === AKHIR 1 EPOCH ===
        #
        # 8. EVALUASI PADA VALIDATION SET (10% dari training data)
        #    → Forward propagation pada 240 sampel validation
        #    → Hitung validation loss (tidak ada update bobot)
        #    → Contoh: epoch 1 val_loss=0.45, epoch 2 val_loss=0.38, ...
        #
        # 9. EARLY STOPPING CHECK
        #    → Jika validation loss tidak turun selama 10 epoch → STOP training
        #    → Contoh: epoch 50-60 val_loss tetap 0.25 → stop di epoch 60
        #    → Mencegah overfitting (model terlalu "hafal" training data)
        #
        # 10. ULANGI EPOCH berikutnya sampai max_iter atau early stopping
        #     → Contoh: Model 1 converged di epoch 89 (dari max 300)
        #     → Contoh: Model 3 butuh full 500 epoch (tidak early stop)
        #
        # === HASIL AKHIR TRAINING ===
        # - Semua bobot (weights) dan bias sudah ter-optimasi
        # - Model sudah "belajar" pola: fitur TF-IDF apa yang menandakan positif/negatif
        # - Contoh pola yang dipelajari:
        #   * Kata "bagus", "cepat", "puas" → bobot tinggi ke prediksi positif
        #   * Kata "rusak", "lambat", "kecewa" → bobot tinggi ke prediksi negatif
        # - Model siap untuk prediksi pada data baru (testing)
        #
        # Alasan: Training adalah proses inti machine learning di mana model belajar
        #         dari data untuk dapat membuat prediksi akurat pada data baru
        # Output: Model dengan bobot ter-optimasi (tersimpan dalam objek 'model')

        elapsed = time.perf_counter() - start
        # ↑ Hitung durasi training (waktu selesai - waktu mulai)
        #
        # Fungsi: Mengukur berapa lama training berlangsung dalam detik
        # Proses: 
        #   - perf_counter() sekarang - perf_counter() saat start
        #   - Contoh: 1234567950.5 - 1234567890.1 = 60.4 detik
        # Alasan: Efisiensi waktu adalah metrik penting dalam eksperimen
        #         Model akurat tapi lambat mungkin tidak praktis untuk produksi
        # Output: Float detik, contoh: 60.4 (Model 3 butuh ~60 detik training)

        train_pred = model.predict(X_train)
        # ↑ Prediksi label untuk data training (evaluasi performa pada data latih)
        #
        # Fungsi: Menggunakan model terlatih untuk memprediksi sentimen data training
        # Proses:
        #   1. Forward propagation untuk setiap sampel di X_train (2400 ulasan)
        #   2. Output sigmoid → probabilitas [0.0-1.0]
        #   3. Threshold 0.5: jika ≥0.5 → label 1 (positif), jika <0.5 → label 0 (negatif)
        #   4. Contoh: probabilitas [0.83, 0.12, 0.67, ...] → label [1, 0, 1, ...]
        # Alasan: Untuk mengukur training accuracy (seberapa baik model fit data training)
        #         Training acc tinggi tapi test acc rendah = indikasi overfitting
        # Output: Array 1D dengan 2400 label prediksi (0 atau 1)

        test_pred = model.predict(X_test)
        # ↑ Prediksi label untuk data testing (evaluasi performa objektif)
        #
        # Fungsi: Memprediksi sentimen pada data yang BELUM PERNAH dilihat model
        # Proses: Sama seperti train_pred, tapi pada X_test (600 ulasan)
        # Alasan: Test accuracy adalah metrik utama untuk menilai generalisasi model
        #         Ini menunjukkan seberapa baik model bekerja pada data baru/real-world
        # Output: Array 1D dengan 600 label prediksi (0 atau 1)

        test_proba = model.predict_proba(X_test)[:, 1]
        # ↑ Prediksi probabilitas kelas positif untuk data testing
        #
        # Fungsi: Mendapatkan probabilitas mentah (bukan hanya label 0/1)
        # Proses:
        #   1. predict_proba() output: array 2D shape (600, 2)
        #      Kolom 0 = probabilitas kelas 0 (negatif)
        #      Kolom 1 = probabilitas kelas 1 (positif)
        #   2. [:, 1] mengambil kolom kedua (probabilitas positif)
        #   3. Contoh output: [0.83, 0.12, 0.67, 0.91, ...]
        # Alasan: Diperlukan untuk menghitung ROC-AUC score yang membutuhkan probabilitas
        #         (bukan hanya label biner), karena ROC curve plot TPR vs FPR di berbagai threshold
        # Output: Array 1D dengan 600 probabilitas [0.0-1.0]

        # ------------------------------------------------------------------------
        # TAHAP 7: EVALUASI MODEL DENGAN METRIK KLASIFIKASI
        # ------------------------------------------------------------------------
        # Bagian ini menghitung berbagai metrik untuk mengukur performa model
        # dalam memprediksi sentimen. Setiap metrik mengukur aspek berbeda.
        # ------------------------------------------------------------------------

        train_acc = float(accuracy_score(y_train, train_pred))
        # ↑ Hitung ACCURACY pada data training
        #
        # Fungsi: Mengukur proporsi prediksi yang benar pada data training
        # Proses:
        #   Formula: Accuracy = (TP + TN) / (TP + TN + FP + FN)
        #   
        #   Komponen:
        #   - TP (True Positive): prediksi positif, aktual positif ✓
        #   - TN (True Negative): prediksi negatif, aktual negatif ✓
        #   - FP (False Positive): prediksi positif, aktual negatif ✗
        #   - FN (False Negative): prediksi negatif, aktual positif ✗
        #   
        #   Contoh: dari 2400 sampel, 2100 benar → Accuracy = 2100/2400 = 0.875
        #   
        #   Interpretasi:
        #   - 0.875 = 87.5% prediksi training benar
        #   - Jika train_acc = 0.99 dan test_acc = 0.75 → OVERFITTING
        #   - Jika train_acc ≈ test_acc = 0.85 → model generalize dengan baik
        #
        # Alasan: Training accuracy digunakan untuk deteksi overfitting
        #         (bandingkan dengan test accuracy)
        # Output: Float [0.0-1.0], contoh: 0.8750

        test_acc = float(accuracy_score(y_test, test_pred))
        # ↑ Hitung ACCURACY pada data testing
        #
        # Fungsi: Mengukur proporsi prediksi yang benar pada data testing
        # Proses: Formula sama dengan train_acc, tapi pada data test (600 sampel)
        #   Contoh: dari 600 sampel, 512 benar → Accuracy = 512/600 = 0.8533
        # Interpretasi:
        #   - 0.8533 = 85.33% prediksi test benar
        #   - Ini adalah metrik utama untuk performa model pada data baru
        #   - Accuracy baik untuk dataset seimbang (jumlah positif ≈ negatif)
        #   - Jika dataset tidak seimbang (90% positif), accuracy bisa misleading
        # Alasan: Test accuracy adalah metrik objektif performa model
        # Output: Float [0.0-1.0], contoh: 0.8533

        test_prec = float(precision_score(y_test, test_pred, zero_division=0))
        # ↑ Hitung PRECISION pada data testing
        #
        # Fungsi: Mengukur akurasi prediksi positif → dari yang diprediksi positif,
        #         berapa persen yang benar-benar positif?
        # Proses:
        #   Formula: Precision = TP / (TP + FP)
        #   
        #   TP (True Positive): model prediksi positif, aktual positif ✓
        #   FP (False Positive): model prediksi positif, aktual negatif ✗
        #   
        #   Contoh confusion matrix:
        #                 Prediksi Neg   Prediksi Pos
        #   Aktual Neg        250            50      ← 50 FP
        #   Aktual Pos         38           262      ← 262 TP
        #   
        #   Precision = 262 / (262 + 50) = 262/312 = 0.8397
        #   
        #   Interpretasi:
        #   - 0.8397 = 83.97% dari yang diprediksi positif BENAR positif
        #   - Precision tinggi → sedikit false positive (sedikit salah cap positif)
        #   - Precision penting saat cost FP tinggi
        #     Contoh: deteksi spam email → FP = email penting masuk spam (BAD!)
        #   
        #   Kapan precision penting?
        #   - Ketika salah mengatakan "positif" itu berbahaya/mahal
        #   - Contoh e-commerce: FP = ulasan negatif dicap positif → bisa misleading
        #
        # Parameter zero_division=0: jika TP+FP=0 (tidak ada prediksi positif),
        #   return 0 instead of error/warning
        # Alasan: Precision mengukur reliabilitas prediksi positif
        # Output: Float [0.0-1.0], contoh: 0.8397

        test_rec = float(recall_score(y_test, test_pred, zero_division=0))
        # ↑ Hitung RECALL (Sensitivity) pada data testing
        #
        # Fungsi: Mengukur kemampuan model mendeteksi kasus positif →
        #         dari semua yang AKTUAL positif, berapa persen yang tertangkap?
        # Proses:
        #   Formula: Recall = TP / (TP + FN)
        #   
        #   TP (True Positive): model prediksi positif, aktual positif ✓
        #   FN (False Negative): model prediksi negatif, aktual positif ✗
        #   
        #   Contoh (confusion matrix yang sama):
        #                 Prediksi Neg   Prediksi Pos
        #   Aktual Neg        250            50
        #   Aktual Pos         38           262      ← 262 TP, 38 FN
        #   
        #   Recall = 262 / (262 + 38) = 262/300 = 0.8733
        #   
        #   Interpretasi:
        #   - 0.8733 = 87.33% dari ulasan positif aktual BERHASIL dideteksi
        #   - Recall tinggi → sedikit false negative (sedikit positif yang terlewat)
        #   - Recall penting saat cost FN tinggi
        #     Contoh: deteksi penyakit → FN = penyakit tidak terdeteksi (BAHAYA!)
        #   
        #   Kapan recall penting?
        #   - Ketika melewatkan kasus positif itu berbahaya/merugikan
        #   - Contoh e-commerce: FN = ulasan positif dicap negatif → customer tersinggung
        #
        # Trade-off Precision vs Recall:
        #   - Model konservatif (threshold tinggi) → Precision↑ Recall↓
        #     Hanya prediksi positif jika sangat yakin → sedikit FP, banyak FN
        #   - Model agresif (threshold rendah) → Precision↓ Recall↑
        #     Prediksi positif meski kurang yakin → banyak FP, sedikit FN
        #
        # Alasan: Recall mengukur kelengkapan deteksi kasus positif
        # Output: Float [0.0-1.0], contoh: 0.8733

        test_f1 = float(f1_score(y_test, test_pred, zero_division=0))
        # ↑ Hitung F1-SCORE pada data testing (harmonic mean dari Precision dan Recall)
        #
        # Fungsi: Metrik gabungan yang menyeimbangkan Precision dan Recall
        # Proses:
        #   Formula: F1 = 2 × (Precision × Recall) / (Precision + Recall)
        #   
        #   Contoh dengan Precision=0.8397, Recall=0.8733:
        #   F1 = 2 × (0.8397 × 0.8733) / (0.8397 + 0.8733)
        #   F1 = 2 × 0.7334 / 1.7130
        #   F1 = 1.4668 / 1.7130 = 0.8562
        #   
        #   Kenapa harmonic mean (bukan arithmetic mean)?
        #   - Arithmetic mean = (0.8397 + 0.8733) / 2 = 0.8565 (hampir sama)
        #   - Harmonic mean LEBIH SENSITIF terhadap nilai rendah
        #   - Contoh: Precision=0.9, Recall=0.1
        #     Arithmetic = 0.5 (terlihat OK)
        #     Harmonic (F1) = 0.18 (lebih mencerminkan bahwa model jelek)
        #   
        #   Interpretasi:
        #   - F1 = 0.8562 → performa seimbang antara precision dan recall
        #   - F1 tinggi = model baik mendeteksi positif DAN tidak banyak salah cap
        #   - F1 = 1.0 → perfect precision dan recall (sangat jarang)
        #   - F1 rendah → salah satu (atau kedua) precision/recall rendah
        #   
        #   Kapan F1 digunakan?
        #   - Dataset tidak seimbang (accuracy misleading)
        #   - Precision dan recall sama-sama penting
        #   - Sebagai single metric untuk model comparison
        #   
        #   Contoh kasus:
        #   Model A: Precision=0.95, Recall=0.70, F1=0.81
        #   Model B: Precision=0.85, Recall=0.88, F1=0.86
        #   → Model B lebih seimbang (F1 lebih tinggi) meski precision lebih rendah
        #
        # Alasan: F1-Score adalah metrik PRIMARY untuk memilih model terbaik karena
        #         menyeimbangkan precision dan recall, cocok untuk binary classification
        # Output: Float [0.0-1.0], contoh: 0.8562

        test_auc = float(roc_auc_score(y_test, test_proba))
        # ↑ Hitung ROC-AUC SCORE pada data testing
        #
        # Fungsi: Mengukur kemampuan model memisahkan kelas positif dan negatif
        #         di berbagai threshold probabilitas
        # Proses:
        #   ROC (Receiver Operating Characteristic) Curve:
        #   - Sumbu X = False Positive Rate (FPR) = FP / (FP + TN)
        #   - Sumbu Y = True Positive Rate (TPR) = Recall = TP / (TP + FN)
        #   - Curve dibuat dengan menghitung TPR dan FPR di berbagai threshold
        #   
        #   Contoh threshold dan hasil:
        #   Threshold  TP   FP   FN   TN   TPR      FPR
        #   0.9        180  10   120  290  0.600    0.033
        #   0.7        230  25    70  275  0.767    0.083
        #   0.5        262  50    38  250  0.873    0.167  ← default threshold
        #   0.3        285  90    15  210  0.950    0.300
        #   0.1        295  150    5  150  0.983    0.500
        #   
        #   ROC Curve: plot (FPR, TPR) → kurva dari (0,0) ke (1,1)
        #   
        #   AUC (Area Under Curve) = luas di bawah ROC curve
        #   - AUC = 1.0 → perfect classifier (TPR=1, FPR=0 untuk semua threshold)
        #   - AUC = 0.5 → random guess (garis diagonal dari (0,0) ke (1,1))
        #   - AUC = 0.0 → worst classifier (selalu salah)
        #   
        #   Interpretasi:
        #   - AUC = 0.9144 → 91.44% kemungkinan model memberi skor lebih tinggi
        #     untuk sampel positif random dibanding sampel negatif random
        #   - AUC > 0.9 → excellent model
        #   - AUC 0.8-0.9 → good model
        #   - AUC 0.7-0.8 → acceptable model
        #   - AUC < 0.7 → poor model
        #   
        #   Keunggulan AUC:
        #   - Threshold-independent (tidak bergantung pada threshold 0.5)
        #   - Cocok untuk dataset tidak seimbang
        #   - Mengukur discriminative power model
        #   
        #   Kapan AUC penting?
        #   - Ketika threshold bisa disesuaikan tergantung use case
        #   - Contoh: threshold rendah (0.3) jika lebih baik FP daripada FN
        #   - Sebagai metrik tambahan bersama F1-Score
        #
        # Alasan: ROC-AUC mengukur overall discriminative ability model
        #         dan tidak terpengaruh class imbalance
        # Output: Float [0.0-1.0], contoh: 0.9144

        cm = confusion_matrix(y_test, test_pred)
        # ↑ Buat CONFUSION MATRIX untuk data testing
        #
        # Fungsi: Matriks 2×2 yang menampilkan breakdown prediksi vs aktual
        # Proses:
        #   Input: y_test (label aktual), test_pred (label prediksi)
        #   Output: Array 2D shape (2, 2)
        #   
        #   Format confusion matrix:
        #                 Prediksi Neg   Prediksi Pos
        #   Aktual Neg        TN             FP
        #   Aktual Pos        FN             TP
        #   
        #   Contoh untuk Model 3 (terbaik):
        #                 Prediksi Neg   Prediksi Pos
        #   Aktual Neg        250            50
        #   Aktual Pos         38           262
        #   
        #   cm = [[250,  50],
        #         [ 38, 262]]
        #   
        #   Interpretasi setiap sel:
        #   - TN = 250: 250 ulasan negatif diprediksi negatif ✓ (benar)
        #   - FP = 50:   50 ulasan negatif diprediksi positif ✗ (salah, Type I error)
        #   - FN = 38:   38 ulasan positif diprediksi negatif ✗ (salah, Type II error)
        #   - TP = 262: 262 ulasan positif diprediksi positif ✓ (benar)
        #   
        #   Total = 250+50+38+262 = 600 (sama dengan jumlah test samples)
        #   
        #   Dari confusion matrix bisa dihitung semua metrik:
        #   - Accuracy = (TN+TP) / Total = (250+262) / 600 = 0.8533
        #   - Precision = TP / (TP+FP) = 262 / (262+50) = 0.8397
        #   - Recall = TP / (TP+FN) = 262 / (262+38) = 0.8733
        #   - Specificity = TN / (TN+FP) = 250 / (250+50) = 0.8333
        #   
        #   Visualisasi confusion matrix (heatmap) memudahkan interpretasi:
        #   - Diagonal (TN dan TP) harus tinggi → prediksi benar
        #   - Off-diagonal (FP dan FN) harus rendah → prediksi salah
        #
        # Alasan: Confusion matrix memberikan gambaran lengkap error model
        #         dan digunakan untuk visualisasi performa
        # Output: Array 2D shape (2,2), contoh: [[250, 50], [38, 262]]

        row = {
            "Model": cfg["name"],
            "Hidden Layer": cfg["hidden_label"],
            "Activation": cfg["activation_label"],
            "Learning Rate": cfg["learning_rate_init"],
            "Max Epoch": cfg["max_iter"],
            "Epochs Run": int(model.n_iter_),
            "Batch Size": cfg["batch_size"],
            "Optimizer": cfg["optimizer_label"],
            "Train Acc": round(train_acc, 4),
            "Accuracy": round(test_acc, 4),
            "Precision": round(test_prec, 4),
            "Recall": round(test_rec, 4),
            "F1-Score": round(test_f1, 4),
            "ROC-AUC": round(test_auc, 4),
            "Train Time (s)": round(elapsed, 2),
        }
        # ↑ Buat dictionary berisi hasil evaluasi model saat ini
        #
        # Fungsi: Mengumpulkan semua informasi konfigurasi dan metrik dalam 1 struktur
        # Proses: Dictionary berisi 15 key-value pairs:
        #   - Identitas: Model name, Hidden layer, Activation, Optimizer
        #   - Hyperparameter: Learning rate, Max epoch, Batch size
        #   - Training info: Epochs run (actual), Train time
        #   - Metrik training: Train accuracy
        #   - Metrik testing: Accuracy, Precision, Recall, F1-Score, ROC-AUC
        #
        # Contoh output untuk Model 3:
        #   {
        #     "Model": "Model 3: BPNN 3-Layer ReLU+Adam (Best)",
        #     "Hidden Layer": "(128, 64, 32)",
        #     "Activation": "ReLU",
        #     "Learning Rate": 0.001,
        #     "Max Epoch": 500,
        #     "Epochs Run": 500,          ← training sampai max (tidak early stop)
        #     "Batch Size": 32,
        #     "Optimizer": "Adam",
        #     "Train Acc": 0.8750,         ← 87.5% accuracy pada training data
        #     "Accuracy": 0.8533,          ← 85.33% accuracy pada test data
        #     "Precision": 0.8397,
        #     "Recall": 0.8733,
        #     "F1-Score": 0.8562,          ← METRIK UTAMA untuk ranking
        #     "ROC-AUC": 0.9144,
        #     "Train Time (s)": 60.42      ← 60.42 detik training time
        #   }
        #
        # Alasan: Format terstruktur ini memudahkan perbandingan antar model
        #         dan akan disimpan dalam JSON untuk dokumentasi
        # Output: Dictionary dengan 15 key-value pairs

        experiments_table.append(row)
        # ↑ Tambahkan hasil model saat ini ke tabel eksperimen
        #
        # Fungsi: Menyimpan row dictionary ke list experiments_table
        # Proses: List append → experiments_table sekarang punya 1 row lebih banyak
        #   Iterasi 1: experiments_table = [row_model1]
        #   Iterasi 2: experiments_table = [row_model1, row_model2]
        #   Iterasi 3: experiments_table = [row_model1, row_model2, row_model3]
        #   Iterasi 4: experiments_table = [row_model1, row_model2, row_model3, row_model4]
        # Alasan: Mengumpulkan hasil semua eksperimen dalam 1 list untuk comparison
        # Output: List bertambah 1 elemen

        trained_records.append(
            {
                "cfg": cfg,
                "row": row,
                "model": model,
                "cm": cm,
            }
        )
        # ↑ Simpan record lengkap model terlatih (objek model + hasil evaluasi)
        #
        # Fungsi: Menyimpan semua data penting model untuk seleksi model terbaik
        # Proses: Dictionary berisi 4 komponen:
        #   - "cfg": konfigurasi model (dari EXPERIMENT_CONFIGS)
        #   - "row": hasil evaluasi (dictionary dari baris sebelumnya)
        #   - "model": objek MLPClassifier terlatih (dengan bobot ter-optimasi)
        #   - "cm": confusion matrix (array 2×2)
        #
        # Alasan: Kita perlu menyimpan objek model (bukan hanya metrik) karena:
        #   1. Nanti akan memilih model terbaik berdasarkan metrik
        #   2. Model terbaik akan disimpan ke file .joblib untuk deployment
        #   3. Jika hanya simpan metrik, kita tidak bisa simpan model terbaiknya
        # Output: List trained_records bertambah 1 elemen per iterasi

    # === AKHIR LOOP TRAINING ===
    # Setelah loop selesai, kita punya:
    # - experiments_table: list 4 dictionary dengan metrik semua model
    # - trained_records: list 4 dictionary dengan objek model terlatih + evaluasi

    # ------------------------------------------------------------------------
    # TAHAP 6c: PEMILIHAN MODEL TERBAIK
    # ------------------------------------------------------------------------
    # Dari 4 model yang telah dilatih, pilih 1 model terbaik berdasarkan
    # metrik F1-Score (primary), lalu Accuracy, lalu ROC-AUC (tie-breaker).
    # ------------------------------------------------------------------------

    best_rec = max(
        trained_records,
        key=lambda item: (
            item["row"]["F1-Score"],
            item["row"]["Accuracy"],
            item["row"]["ROC-AUC"],
        ),
    )
    # ↑ Pilih model terbaik berdasarkan F1-Score, tie-break dengan Accuracy lalu ROC-AUC
    #
    # Fungsi: Mencari model dengan performa terbaik dari 4 model yang dilatih
    # Proses DETAIL:
    #   1. max() function mencari elemen dengan nilai terbesar
    #   2. key= menentukan nilai apa yang dibandingkan
    #   3. lambda item: tuple dari 3 metrik
    #      → Python membandingkan tuple secara berurutan (lexicographic order)
    #   
    #   Contoh perbandingan 4 model:
    #   Model 1: (F1=0.8333, Acc=0.8217, AUC=0.8942)
    #   Model 2: (F1=0.8491, Acc=0.8367, AUC=0.9075)
    #   Model 3: (F1=0.8562, Acc=0.8533, AUC=0.9144)  ← TERBESAR F1!
    #   Model 4: (F1=0.8491, Acc=0.8367, AUC=0.9064)
    #   
    #   Proses seleksi:
    #   - Bandingkan F1-Score semua model → Model 3 tertinggi (0.8562)
    #   - Jika ada tie (contoh Model 2 dan 4 F1 sama), bandingkan Accuracy
    #   - Jika Accuracy juga sama, bandingkan ROC-AUC
    #   - Model 3 menang dengan F1=0.8562 (tidak perlu tie-break)
    #   
    #   Kenapa F1-Score sebagai primary metric?
    #   - F1 menyeimbangkan Precision dan Recall
    #   - Cocok untuk binary classification dengan dataset tidak terlalu imbalance
    #   - Accuracy bisa misleading jika dataset tidak seimbang
    #   - ROC-AUC bagus tapi F1 lebih intuitive untuk business interpretation
    #   
    #   Kenapa Accuracy dan ROC-AUC sebagai tie-breaker?
    #   - Jika F1 sama, pilih yang accuracy lebih tinggi (lebih banyak prediksi benar)
    #   - Jika F1 dan accuracy sama, pilih yang ROC-AUC lebih tinggi (separability lebih baik)
    #
    # Alasan: Pemilihan sistematis berdasarkan metrik objektif (bukan manual)
    #         memastikan model terbaik dipilih untuk deployment
    # Output: best_rec = dictionary berisi {"cfg", "row", "model", "cm"} dari Model 3

    best_model = best_rec["model"]
    # ↑ Ekstrak objek MLPClassifier terbaik
    #
    # Fungsi: Mengambil model terlatih dari best_rec
    # Proses: best_rec["model"] adalah objek MLPClassifier yang sudah fit
    # Alasan: Objek ini akan disimpan ke file untuk deployment/produksi
    # Output: MLPClassifier object dengan bobot ter-optimasi

    best_cfg = best_rec["cfg"]
    # ↑ Ekstrak konfigurasi model terbaik
    #
    # Fungsi: Mengambil dictionary konfigurasi (dari EXPERIMENT_CONFIGS)
    # Proses: Berisi name, hidden_layer_sizes, activation, learning_rate, dll
    # Alasan: Informasi ini akan disertakan dalam laporan akhir
    # Output: Dictionary konfigurasi Model 3

    best_row = best_rec["row"]
    # ↑ Ekstrak hasil evaluasi model terbaik
    #
    # Fungsi: Mengambil dictionary metrik (accuracy, precision, recall, F1, dll)
    # Proses: best_row berisi 15 key-value dari hasil evaluasi
    # Alasan: Metrik ini akan ditampilkan sebagai "best metrics" dalam laporan
    # Output: Dictionary dengan semua metrik Model 3

    best_cm = best_rec["cm"]
    # ↑ Ekstrak confusion matrix model terbaik
    #
    # Fungsi: Mengambil array 2×2 confusion matrix
    # Proses: best_cm = [[TN, FP], [FN, TP]] untuk Model 3
    # Alasan: Confusion matrix akan divisualisasi sebagai heatmap
    # Output: Array 2D shape (2,2), contoh: [[250, 50], [38, 262]]

    # ------------------------------------------------------------------------
    # TAHAP 8: PENYIMPANAN MODEL DAN HASIL EKSPERIMEN
    # ------------------------------------------------------------------------
    # Simpan model terbaik, visualisasi, dan laporan lengkap untuk dokumentasi
    # dan deployment.
    # ------------------------------------------------------------------------

    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")
    # ↑ Simpan model terbaik ke file .joblib
    #
    # Fungsi: Serialisasi objek MLPClassifier ke file binary untuk deployment
    # Proses:
    #   1. joblib.dump() mengonversi objek Python ke binary format
    #   2. File disimpan di: artifacts/best_model.joblib
    #   3. File berisi:
    #      - Semua bobot (weights) dan bias dari trained model
    #      - Konfigurasi model (hidden layers, activation, solver, dll)
    #      - Internal state (n_iter_, loss_curve_, dll)
    #   4. Ukuran file: ~beberapa MB tergantung kompleksitas model
    #   
    #   Contoh isi file (secara konseptual):
    #   {
    #     "coefs_": [array(5000x128), array(128x64), array(64x32), array(32x1)],
    #     "intercepts_": [array(128), array(64), array(32), array(1)],
    #     "n_iter_": 500,
    #     "loss_": 0.234,
    #     ...
    #   }
    #   
    #   Cara load model nanti (untuk deployment):
    #   ```python
    #   import joblib
    #   model = joblib.load("artifacts/best_model.joblib")
    #   prediction = model.predict(new_data_tfidf)
    #   ```
    #
    # Alasan: Model perlu disimpan agar bisa digunakan untuk prediksi ulasan baru
    #         tanpa perlu re-training (sangat memakan waktu)
    # Output: File "artifacts/best_model.joblib" berisi model terlatih

    _save_evaluation_plots(experiments_table, best_cm, best_cfg["name"])
    # ↑ Buat dan simpan visualisasi hasil eksperimen
    #
    # Fungsi: Memanggil helper function untuk membuat 2 grafik:
    #   1. Bar chart perbandingan Accuracy dan F1-Score dari 4 model
    #   2. Heatmap confusion matrix dari model terbaik
    # Proses:
    #   Input:
    #   - experiments_table: list 4 dictionary dengan metrik semua model
    #   - best_cm: confusion matrix Model 3 [[250, 50], [38, 262]]
    #   - best_cfg["name"]: "Model 3: BPNN 3-Layer ReLU+Adam (Best)"
    #   
    #   Output (2 file PNG):
    #   - screenshots/model_comparison_metrics.png
    #     → Bar chart dengan 4 bar (1 per model)
    #     → Sumbu Y: Skor evaluasi (0.75-1.0)
    #     → Blue bar: Accuracy, Green bar: F1-Score
    #     → Menunjukkan Model 3 punya skor tertinggi
    #   
    #   - screenshots/best_model_confusion_matrix.png
    #     → Heatmap 2×2 confusion matrix Model 3
    #     → Warna biru gradient (lebih gelap = nilai lebih besar)
    #     → Angka TN, FP, FN, TP ditampilkan di setiap sel
    #     → Label axis: "Prediksi Model" (X), "Label Aktual" (Y)
    #
    # Alasan: Visualisasi memudahkan interpretasi hasil dan presentasi
    #         kepada stakeholder (lebih mudah dipahami daripada angka mentah)
    # Output: 2 file PNG di folder screenshots/

    tn, fp, fn, tp = (int(v) for v in best_cm.ravel())
    # ↑ Ekstrak nilai TN, FP, FN, TP dari confusion matrix
    #
    # Fungsi: Mengurai confusion matrix 2×2 menjadi 4 variabel terpisah
    # Proses:
    #   1. best_cm.ravel() flatten array 2D menjadi 1D
    #      [[250, 50], [38, 262]] → [250, 50, 38, 262]
    #   2. Urutan: TN (top-left), FP (top-right), FN (bottom-left), TP (bottom-right)
    #   3. Unpack ke 4 variabel: tn=250, fp=50, fn=38, tp=262
    #   4. Convert ke int (kadang numpy return int64, kita normalize ke int Python)
    #
    # Interpretasi nilai:
    #   TN (True Negative) = 250: ulasan negatif diprediksi negatif ✓
    #   FP (False Positive) = 50: ulasan negatif diprediksi positif ✗
    #   FN (False Negative) = 38: ulasan positif diprediksi negatif ✗
    #   TP (True Positive) = 262: ulasan positif diprediksi positif ✓
    #
    # Alasan: Nilai TN, FP, FN, TP akan disimpan terpisah dalam JSON untuk
    #         memudahkan akses dan perhitungan metrik manual jika diperlukan
    # Output: 4 variabel integer: tn=250, fp=50, fn=38, tp=262

    output_neurons = int(getattr(best_model, "n_outputs_", 1))
    # ↑ Dapatkan jumlah neuron output layer
    #
    # Fungsi: Mengambil atribut n_outputs_ dari model terlatih
    # Proses:
    #   - getattr(obj, "attr", default) → ambil attribute atau return default
    #   - best_model.n_outputs_ = 1 untuk binary classification (1 neuron output)
    #   - Jika atribut tidak ada (edge case), default = 1
    # Alasan: Informasi arsitektur lengkap diperlukan untuk dokumentasi model
    # Output: Integer 1 (untuk binary classification)

    raw_out_act = str(getattr(best_model, "out_activation_", "logistic"))
    # ↑ Dapatkan fungsi aktivasi output layer
    #
    # Fungsi: Mengambil nama fungsi aktivasi yang digunakan di output layer
    # Proses:
    #   - MLPClassifier default menggunakan "logistic" (sigmoid) untuk classification
    #   - out_activation_ adalah internal attribute dari scikit-learn
    #   - Convert ke string untuk konsistensi
    # Alasan: Aktivasi output berbeda dengan hidden layer, perlu dokumentasi terpisah
    # Output: String "logistic"

    output_act_label = "Logistic (Sigmoid)" if raw_out_act == "logistic" else raw_out_act.capitalize()
    # ↑ Convert nama aktivasi output ke label yang lebih deskriptif
    #
    # Fungsi: Membuat label user-friendly untuk fungsi aktivasi output
    # Proses:
    #   - Jika "logistic" → "Logistic (Sigmoid)" (tambah penjelasan)
    #   - Jika bukan (contoh: "softmax") → Capitalize saja
    #   - Sigmoid formula: σ(x) = 1 / (1 + e^(-x)), output range [0, 1]
    # Alasan: "Logistic (Sigmoid)" lebih jelas untuk pembaca yang kurang familiar
    #         dengan terminologi machine learning
    # Output: String "Logistic (Sigmoid)"

    summary = {
        "is_dummy": False,
        "task_type": "classification",
        "best_model_name": best_cfg["name"],
        # ↑ Metadata dasar eksperimen
        #
        # Fungsi: Informasi umum tentang task dan model yang dipilih
        # Proses:
        #   - is_dummy=False: ini bukan dummy model (real BPNN training)
        #   - task_type="classification": task adalah klasifikasi (bukan regression)
        #   - best_model_name: nama model terbaik dari config
        # Output: Contoh best_model_name = "Model 3: BPNN 3-Layer ReLU+Adam (Best)"

        "architecture": {
            "input_neurons": n_features,
            "hidden_layers": list(best_cfg["hidden_layer_sizes"]),
            "hidden_activation": best_cfg["activation_label"],
            "output_neurons": output_neurons,
            "output_activation": output_act_label,
            "learning_rate": best_cfg["learning_rate_init"],
            "epochs": best_cfg["max_iter"],
            "epochs_converged": int(best_model.n_iter_),
            "batch_size": best_cfg["batch_size"],
            "optimizer": best_cfg["optimizer_label"],
            "framework": "scikit-learn (MLPClassifier)",
            "other_params": (
                f"alpha={best_cfg['alpha']}, early_stopping=True, "
                "validation_fraction=0.1, n_iter_no_change=10, random_state=42"
            ),
        },
        # ↑ Arsitektur dan hyperparameter model terbaik secara lengkap
        #
        # Fungsi: Dokumentasi lengkap arsitektur BPNN untuk reproducibility
        # Proses: Dictionary berisi 12 key yang menjelaskan seluruh konfigurasi model
        #   
        # Contoh output untuk Model 3:
        #   "architecture": {
        #     "input_neurons": 5000,            ← 5000 fitur TF-IDF
        #     "hidden_layers": [128, 64, 32],   ← 3 hidden layer
        #     "hidden_activation": "ReLU",      ← aktivasi hidden layer
        #     "output_neurons": 1,              ← 1 neuron output (binary)
        #     "output_activation": "Logistic (Sigmoid)",  ← aktivasi output
        #     "learning_rate": 0.001,           ← learning rate awal
        #     "epochs": 500,                    ← maksimum epoch
        #     "epochs_converged": 500,          ← actual epoch yang dijalankan
        #     "batch_size": 32,                 ← ukuran mini-batch
        #     "optimizer": "Adam",              ← algoritma optimasi
        #     "framework": "scikit-learn (MLPClassifier)",  ← library yang dipakai
        #     "other_params": "alpha=0.0001, early_stopping=True, ..."  ← parameter lain
        #   }
        #
        # Alasan: Informasi lengkap memastikan eksperimen dapat direproduksi
        #         dan model dapat dijelaskan secara teknis dalam laporan
        # Output: Dictionary dengan 12 key-value tentang arsitektur

        "primary_metric_name": "F1-Score",
        # ↑ Nama metrik utama yang digunakan untuk memilih model terbaik
        #
        # Fungsi: Mendeklarasikan F1-Score sebagai metrik primary
        # Alasan: Transparansi metodologi - pembaca tahu model dipilih berdasarkan F1
        # Output: String "F1-Score"

        "best_metrics": {
            "Accuracy": best_row["Accuracy"],
            "Precision": best_row["Precision"],
            "Recall": best_row["Recall"],
            "F1-Score": best_row["F1-Score"],
            "ROC-AUC": best_row["ROC-AUC"],
        },
        # ↑ Metrik evaluasi model terbaik pada data testing
        #
        # Fungsi: Ringkasan performa model terbaik dalam 5 metrik utama
        # Proses: Copy dari best_row dictionary (hasil evaluasi Model 3)
        #
        # Contoh output:
        #   "best_metrics": {
        #     "Accuracy": 0.8533,   ← 85.33% prediksi benar
        #     "Precision": 0.8397,  ← 83.97% prediksi positif BENAR positif
        #     "Recall": 0.8733,     ← 87.33% positif aktual BERHASIL dideteksi
        #     "F1-Score": 0.8562,   ← 85.62% harmonic mean Precision-Recall
        #     "ROC-AUC": 0.9144     ← 91.44% discriminative power
        #   }
        #
        # Interpretasi:
        #   - Semua metrik > 0.8 → model GOOD
        #   - F1 dan Accuracy seimbang (0.8562 vs 0.8533) → tidak overfitting
        #   - Recall > Precision (0.8733 > 0.8397) → model sedikit lebih "generous"
        #     dalam prediksi positif (lebih baik FP daripada FN untuk e-commerce)
        #   - ROC-AUC 0.9144 → excellent separability
        #
        # Alasan: Metrik-metrik ini adalah hasil utama yang akan dilaporkan
        # Output: Dictionary dengan 5 metrik float

        "confusion_matrix": {
            "labels": ["Negative (0)", "Positive (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        # ↑ Confusion matrix dalam berbagai format untuk kemudahan akses
        #
        # Fungsi: Menyediakan confusion matrix dalam 3 format:
        #   1. labels: nama kelas untuk interpretasi
        #   2. matrix: array 2×2 seperti format standar
        #   3. tn, fp, fn, tp: nilai individual untuk akses langsung
        #
        # Contoh output:
        #   "confusion_matrix": {
        #     "labels": ["Negative (0)", "Positive (1)"],
        #     "matrix": [[250, 50], [38, 262]],
        #     "tn": 250,  ← 250 negatif diprediksi negatif ✓
        #     "fp": 50,   ← 50 negatif diprediksi positif ✗ (Type I error)
        #     "fn": 38,   ← 38 positif diprediksi negatif ✗ (Type II error)
        #     "tp": 262   ← 262 positif diprediksi positif ✓
        #   }
        #
        # Interpretasi error:
        #   - FP=50: 50 ulasan negatif SALAH dicap positif
        #     Dampak: customer kecewa karena ekspektasi tinggi tidak terpenuhi
        #   - FN=38: 38 ulasan positif SALAH dicap negatif
        #     Dampak: ulasan bagus tidak disorot, penjual rugi exposure
        #   - FP > FN (50 > 38): model cenderung over-predict positive
        #
        # Alasan: Format multiple memudahkan berbagai use case
        #         (visualisasi, perhitungan manual, dll)
        # Output: Dictionary dengan 4 key (labels, matrix, tn, fp, fn, tp)

        "dataset_split_summary": {
            "train_rows": prep_report["train_rows"],
            "test_rows": prep_report["test_rows"],
            "split_ratio": prep_report["split_ratio"],
        },
        # ↑ Ringkasan pembagian dataset training dan testing
        #
        # Fungsi: Dokumentasi jumlah sampel dan rasio split dataset
        # Proses: Copy dari preprocessing_report.json
        #
        # Contoh output:
        #   "dataset_split_summary": {
        #     "train_rows": 2400,       ← 2400 ulasan untuk training
        #     "test_rows": 600,         ← 600 ulasan untuk testing
        #     "split_ratio": "80-20"    ← 80% train, 20% test
        #   }
        #
        # Alasan: Informasi ini penting untuk memahami skala dataset dan
        #         validitas evaluasi (test set size yang cukup)
        # Output: Dictionary dengan 3 key (train_rows, test_rows, split_ratio)

        "experiments": experiments_table,
        # ↑ Tabel lengkap hasil semua 4 eksperimen
        #
        # Fungsi: Menyimpan hasil evaluasi semua model untuk perbandingan
        # Proses: experiments_table adalah list of 4 dictionary (1 per model)
        #
        # Contoh output (abbreviated):
        #   "experiments": [
        #     {"Model": "Model 1", "Accuracy": 0.8217, "F1-Score": 0.8333, ...},
        #     {"Model": "Model 2", "Accuracy": 0.8367, "F1-Score": 0.8491, ...},
        #     {"Model": "Model 3", "Accuracy": 0.8533, "F1-Score": 0.8562, ...},  ← BEST
        #     {"Model": "Model 4", "Accuracy": 0.8367, "F1-Score": 0.8491, ...}
        #   ]
        #
        # Alasan: Pembaca dapat melihat perbandingan lengkap semua konfigurasi
        #         untuk memahami kenapa Model 3 dipilih
        # Output: List of 4 dictionary

        "conclusion": (
            f"{best_cfg['name']} dengan arsitektur {n_features} -> {best_cfg['hidden_label']} -> {output_neurons}, "
            f"aktivasi {best_cfg['activation_label']} / {output_act_label}, optimizer {best_cfg['optimizer_label']}, "
            f"dan learning rate {best_cfg['learning_rate_init']} menghasilkan kinerja terbaik pada data uji "
            f"(F1-Score {best_row['F1-Score']:.4f}, Accuracy {best_row['Accuracy']:.4f}, "
            f"Precision {best_row['Precision']:.4f}, Recall {best_row['Recall']:.4f}, ROC-AUC {best_row['ROC-AUC']:.4f})."
        ),
        # ↑ Kesimpulan eksperimen dalam 1 kalimat lengkap (Bahasa Indonesia)
        #
        # Fungsi: Ringkasan eksekutif hasil eksperimen dalam format naratif
        # Proses: Format string dengan f-string interpolation
        #
        # Contoh output:
        #   "conclusion": "Model 3: BPNN 3-Layer ReLU+Adam (Best) dengan arsitektur
        #   5000 -> (128, 64, 32) -> 1, aktivasi ReLU / Logistic (Sigmoid),
        #   optimizer Adam, dan learning rate 0.001 menghasilkan kinerja terbaik
        #   pada data uji (F1-Score 0.8562, Accuracy 0.8533, Precision 0.8397,
        #   Recall 0.8733, ROC-AUC 0.9144)."
        #
        # Alasan: Kesimpulan naratif memudahkan pembaca non-teknis memahami
        #         hasil utama tanpa perlu parse angka-angka
        # Output: String panjang (1 kalimat lengkap)
    }
    # ↑ Dictionary summary berisi seluruh hasil eksperimen secara terstruktur
    #
    # Fungsi: Struktur data lengkap untuk dokumentasi dan reporting
    # Proses: 8 key utama yang mencakup:
    #   1. Metadata task (is_dummy, task_type, best_model_name)
    #   2. Arsitektur model (12 parameter)
    #   3. Primary metric (F1-Score)
    #   4. Metrik terbaik (5 metrik)
    #   5. Confusion matrix (4 format)
    #   6. Dataset split info (3 info)
    #   7. Tabel semua eksperimen (4 model)
    #   8. Kesimpulan naratif (1 kalimat)
    # Alasan: Format JSON terstruktur memudahkan parsing oleh program lain
    #         dan juga human-readable untuk review manual
    # Output: Dictionary dengan 8 key utama

    with (ARTIFACTS_DIR / "experiments_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    # ↑ Simpan summary dictionary ke file JSON
    #
    # Fungsi: Serialisasi dictionary Python ke file JSON untuk dokumentasi
    # Proses:
    #   1. Buka file artifacts/experiments_summary.json dengan mode write
    #   2. encoding="utf-8" agar karakter Indonesia (é, á, dll) tersimpan benar
    #   3. json.dump() convert dictionary ke JSON format
    #   4. indent=2 → format dengan indentasi 2 spasi (pretty-print, human-readable)
    #   5. ensure_ascii=False → simpan karakter Unicode asli (tidak escape \u...)
    #
    # Contoh isi file JSON (abbreviated):
    #   {
    #     "is_dummy": false,
    #     "task_type": "classification",
    #     "best_model_name": "Model 3: BPNN 3-Layer ReLU+Adam (Best)",
    #     "architecture": {
    #       "input_neurons": 5000,
    #       ...
    #     },
    #     "best_metrics": {
    #       "Accuracy": 0.8533,
    #       ...
    #     },
    #     ...
    #   }
    #
    # Alasan: File JSON adalah format standar untuk dokumentasi hasil eksperimen
    #         yang dapat dibaca manusia dan di-parse oleh program (dashboard, app)
    # Output: File "artifacts/experiments_summary.json" (~2-3 KB)

    return summary
    # ↑ Return dictionary summary sebagai output function
    #
    # Fungsi: Mengembalikan hasil eksperimen ke caller (main script)
    # Proses: summary dictionary di-return untuk digunakan lebih lanjut
    # Alasan: Caller mungkin ingin menampilkan summary di console atau
    #         melakukan processing tambahan
    # Output: Dictionary summary yang sama dengan yang disimpan ke JSON


if __name__ == "__main__":
    result = run_experiments()
    print(json.dumps(result, indent=2, ensure_ascii=False))
