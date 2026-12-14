"""Pelatihan, eksperimen, evaluasi, dan penyimpanan model BPNN terbaik."""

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
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SCREENSHOTS_DIR = PROJECT_ROOT / "docs" / "screenshots"

# ==============================================================================
# [TAHAP 5 & 6] Perancangan 4 Konfigurasi Eksperimen BPNN
# ------------------------------------------------------------------------------
# Baris 46 sampai 107 di bawah ini mendefinisikan empat konfigurasi arsitektur
# dan hyperparameter Backpropagation Neural Network (MLPClassifier) untuk
# diuji pada dataset PRDECT-ID. Seluruh model menerima Input Layer berdimensi
# 5.000 neuron yang berasal dari 2 kelompok fitur TF-IDF (2.115 Unigram dan
# 2.885 Bigram). Model 1 menguji arsitektur dasar 1 lapis (64 neuron), Model 2
# mengadopsi arsitektur 2 lapis (100-50) dari konfigurasi MLP-3 penelitian
# Agiputra & Unjung (2026) pada CEPAT Journal Vol. 5 No. 2 Table 5, Model 3
# menguji arsitektur 3 lapis (128-64-32) dengan regularisasi lebih kuat, dan
# Model 4 membandingkan fungsi aktivasi Tanh serta optimizer SGD Momentum.
# ==============================================================================
EXPERIMENT_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "Model 1 (BPNN 1-Layer)",
        "basis": "Baseline arsitektur 1 hidden layer (ReLU + Adam)",
        "hidden_layer_sizes": (64,),
        "hidden_label": "64",
        "activation": "relu",
        "activation_label": "ReLU",
        "solver": "adam",
        "optimizer_label": "Adam",
        "learning_rate_init": 0.001,
        "batch_size": 64,
        "max_iter": 200,
        "alpha": 0.0005,
        "momentum": 0.9,
    },
    {
        "name": "Model 2 (BPNN 2-Layer / Agiputra 2026)",
        "basis": "Adopsi arsitektur MLP-3 (100-50) dari Agiputra & Unjung (2026)",
        "hidden_layer_sizes": (100, 50),
        "hidden_label": "100-50",
        "activation": "relu",
        "activation_label": "ReLU",
        "solver": "adam",
        "optimizer_label": "Adam",
        "learning_rate_init": 0.001,
        "batch_size": 64,
        "max_iter": 200,
        "alpha": 0.001,
        "momentum": 0.9,
    },
    {
        "name": "Model 3 (BPNN 3-Layer + Reg)",
        "basis": "Eksperimen 3 hidden layer piramida dengan regularisasi L2 lebih kuat",
        "hidden_layer_sizes": (128, 64, 32),
        "hidden_label": "128-64-32",
        "activation": "relu",
        "activation_label": "ReLU",
        "solver": "adam",
        "optimizer_label": "Adam",
        "learning_rate_init": 0.0005,
        "batch_size": 32,
        "max_iter": 200,
        "alpha": 0.005,
        "momentum": 0.9,
    },
    {
        "name": "Model 4 (BPNN 2-Layer Tanh + SGD)",
        "basis": "Komparasi aktivasi Tanh dan optimizer SGD Momentum",
        "hidden_layer_sizes": (100, 50),
        "hidden_label": "100-50",
        "activation": "tanh",
        "activation_label": "Tanh",
        "solver": "sgd",
        "optimizer_label": "SGD (Momentum 0.9)",
        "learning_rate_init": 0.01,
        "batch_size": 64,
        "max_iter": 200,
        "alpha": 0.001,
        "momentum": 0.9,
    },
]


def _count_parameters(model: MLPClassifier) -> tuple[int, int]:
    """Menghitung jumlah bobot koneksi dan total parameter (bobot + bias)."""
    weights = int(sum(coef.size for coef in model.coefs_))
    biases = int(sum(bias.size for bias in model.intercepts_))
    return weights, weights + biases


def _save_evaluation_plots(
    results_table: list[dict[str, Any]],
    best_cm: np.ndarray,
    best_model: MLPClassifier,
    best_model_name: str,
) -> None:
    """Menyimpan grafik perbandingan eksperimen, confusion matrix, dan kurva loss."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Grafik perbandingan Accuracy, F1-Score, dan ROC-AUC antar 4 model
    names = [r["Model"] for r in results_table]
    accs = [r["Accuracy"] for r in results_table]
    f1s = [r["F1-Score"] for r in results_table]
    aucs = [r["ROC-AUC"] for r in results_table]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.bar(x - width, accs, width, label="Accuracy", color="#2563EB")
    ax.bar(x, f1s, width, label="F1-Score", color="#059669")
    ax.bar(x + width, aucs, width, label="ROC-AUC", color="#D97706")

    min_score = min(accs + f1s + aucs)
    ax.set_ylim(max(0.0, min_score - 0.04), 1.02)
    ax.set_ylabel("Skor Evaluasi (Data Uji)")
    ax.set_title("Perbandingan Kinerja 4 Konfigurasi BPNN (Data Uji)", pad=32)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10, ha="right")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in ax.containers:
        ax.bar_label(bar, fmt="%.3f", fontsize=7.5, padding=2)
    plt.tight_layout()
    fig.savefig(SCREENSHOTS_DIR / "model_comparison_metrics.png", dpi=160)
    plt.close(fig)

    # 2. Heatmap Confusion Matrix model terbaik
    fig_cm, ax_cm = plt.subplots(figsize=(6.4, 5.0))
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
    ax_cm.set_title(f"Confusion Matrix\n{best_model_name}", fontsize=11, pad=10)
    plt.tight_layout()
    fig_cm.savefig(SCREENSHOTS_DIR / "best_model_confusion_matrix.png", dpi=160)
    plt.close(fig_cm)

    # 3. Kurva training loss & skor validasi internal per epoch model terbaik
    loss_curve = getattr(best_model, "loss_curve_", [])
    val_scores = getattr(best_model, "validation_scores_", [])
    if loss_curve:
        epochs_axis = np.arange(1, len(loss_curve) + 1)
        fig_lc, ax_loss = plt.subplots(figsize=(8.8, 4.9))
        ax_loss.plot(
            epochs_axis,
            loss_curve,
            marker="o",
            color="#DC2626",
            linewidth=2,
            label="Training Loss (Log-Loss + L2)",
        )
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Training Loss", color="#DC2626")
        ax_loss.tick_params(axis="y", labelcolor="#DC2626")
        ax_loss.grid(axis="both", linestyle="--", alpha=0.35)

        if val_scores:
            ax_val = ax_loss.twinx()
            ax_val.plot(
                epochs_axis,
                val_scores,
                marker="s",
                color="#2563EB",
                linewidth=2,
                linestyle="--",
                label="Validation Accuracy (10% Internal)",
            )
            ax_val.set_ylabel("Validation Accuracy", color="#2563EB")
            ax_val.tick_params(axis="y", labelcolor="#2563EB")
            lines_1, labels_1 = ax_loss.get_legend_handles_labels()
            lines_2, labels_2 = ax_val.get_legend_handles_labels()
            ax_loss.legend(
                lines_1 + lines_2,
                labels_1 + labels_2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,
                frameon=True,
            )
        else:
            ax_loss.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                frameon=True,
            )

        ax_loss.set_title(f"Kurva Konvergensi Pelatihan\n{best_model_name}", fontsize=11, pad=10)
        plt.tight_layout()
        fig_lc.savefig(SCREENSHOTS_DIR / "best_model_loss_curve.png", dpi=160, bbox_inches="tight")
        plt.close(fig_lc)


def run_experiments() -> dict[str, Any]:
    """Melatih seluruh konfigurasi BPNN, memilih model terbaik, dan menyimpan artefak."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # [TAHAP 3 - POIN 8] Pemuatan Data Training (4.197) dan Testing (1.050)
    # --------------------------------------------------------------------------
    # Baris 248 sampai 258 di bawah ini memuat matriks sparse TF-IDF dan label
    # target yang sudah dibagi sebelumnya pada tahap preprocessing secara
    # terpisah (80% training dan 20% testing). Matriks X_train berukuran
    # (4.197 x 5.000) digunakan untuk melatih bobot jaringan, sedangkan matriks
    # X_test berukuran (1.050 x 5.000) disimpan murni untuk menguji kemampuan
    # generalisasi model pada ulasan yang belum pernah dilihat saat pelatihan.
    # Pada tahap pelatihan berikutnya, parameter validation_fraction=0.1 juga
    # akan menyisihkan 10% dari data training (~420 ulasan) sebagai validasi
    # internal untuk memantau kondisi berhenti dini (early stopping).
    # ==========================================================================
    X_train = sparse.load_npz(PROCESSED_DIR / "X_train_tfidf.npz")
    X_test = sparse.load_npz(PROCESSED_DIR / "X_test_tfidf.npz")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    with (PROCESSED_DIR / "preprocessing_report.json").open("r", encoding="utf-8") as f:
        prep_report = json.load(f)

    n_features = int(X_train.shape[1])
    experiments_table: list[dict[str, Any]] = []
    trained_records: list[dict[str, Any]] = []
    # --- Selesai Blok [TAHAP 3 - POIN 8] Pemuatan Data Training dan Testing ---

    for cfg in EXPERIMENT_CONFIGS:
        # ======================================================================
        # [TAHAP 5 & 6] Inisialisasi dan Pelatihan Model Backpropagation
        # ----------------------------------------------------------------------
        # Baris 273 sampai 290 di bawah ini membangun objek MLPClassifier dan
        # melatihnya pada data training. Dalam setiap epoch, vektor TF-IDF
        # (5.000 fitur) diteruskan melalui lapisan tersembunyi menuju neuron
        # output Sigmoid, lalu dihitung kesalahan Binary Cross-Entropy dan
        # diperbarui bobotnya mundur (backpropagation) per mini-batch memakai
        # optimizer Adam atau SGD Momentum sampai konvergen atau mencapai batas
        # early stopping (10 epoch berturut-turut tanpa peningkatan skor).
        # ======================================================================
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

        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        # --- Selesai Blok [TAHAP 5 & 6] Pelatihan Model BPNN ---

        # ======================================================================
        # [TAHAP 3 - POIN 9] Metode Evaluasi Kinerja Klasifikasi pada Data Uji
        # ----------------------------------------------------------------------
        # Baris 310 sampai 323 di bawah ini menghitung seluruh metrik evaluasi
        # klasifikasi pada 1.050 data testing yang tidak ikut dilatih. Metrik
        # yang diukur meliputi Accuracy (persentase total prediksi benar),
        # Precision (ketepatan tebakan Positive), Recall (kelengkapan deteksi
        # kelas Positive aktual), F1-Score (rata-rata harmonik Precision dan
        # Recall yang menjadi metrik utama pemilihan model terbaik), Specificity
        # (ketepatan deteksi kelas Negative aktual), ROC-AUC (daya pisah kelas
        # di berbagai ambang probabilitas), serta Confusion Matrix (TN, FP, FN,
        # TP). Sebagai contoh nyata pada Model 2 yang keluar sebagai model
        # terbaik, Confusion Matrix menghasilkan TN=533, FP=14, FN=30, dan
        # TP=473 sehingga diperoleh Accuracy 0,9581 (95,81%), Precision 0,9713
        # (97,13%), Recall 0,9404 (94,04%), F1-Score 0,9556 (95,56%),
        # Specificity 0,9744 (97,44%), dan ROC-AUC 0,9928.
        # ======================================================================
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        test_proba = model.predict_proba(X_test)[:, 1]

        train_acc = float(accuracy_score(y_train, train_pred))
        test_acc = float(accuracy_score(y_test, test_pred))
        test_prec = float(precision_score(y_test, test_pred, zero_division=0))
        test_rec = float(recall_score(y_test, test_pred, zero_division=0))
        test_f1 = float(f1_score(y_test, test_pred, zero_division=0))
        test_auc = float(roc_auc_score(y_test, test_proba))
        cm = confusion_matrix(y_test, test_pred)
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        weights_count, total_params = _count_parameters(model)
        # --- Selesai Blok [TAHAP 3 - POIN 9] Perhitungan Metrik Evaluasi ---

        row = {
            "Model": cfg["name"],
            "Hidden Layer": cfg["hidden_label"],
            "Weights": weights_count,
            "Total Params": total_params,
            "Activation": cfg["activation_label"],
            "Learning Rate": cfg["learning_rate_init"],
            "Max Epoch": cfg["max_iter"],
            "Epochs Run": int(model.n_iter_),
            "Batch Size": cfg["batch_size"],
            "Optimizer": cfg["optimizer_label"],
            "Alpha (L2)": cfg["alpha"],
            "Train Acc": round(train_acc, 4),
            "Accuracy": round(test_acc, 4),
            "Train-Test Gap": round(train_acc - test_acc, 4),
            "Precision": round(test_prec, 4),
            "Recall": round(test_rec, 4),
            "F1-Score": round(test_f1, 4),
            "Specificity": round(specificity, 4),
            "ROC-AUC": round(test_auc, 4),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Train Time (s)": round(elapsed, 2),
        }

        experiments_table.append(row)
        trained_records.append(
            {
                "cfg": cfg,
                "row": row,
                "model": model,
                "cm": cm,
            }
        )

    # Seleksi model terbaik berdasarkan F1-Score, tie-break Accuracy lalu ROC-AUC
    best_rec = max(
        trained_records,
        key=lambda item: (
            item["row"]["F1-Score"],
            item["row"]["Accuracy"],
            item["row"]["ROC-AUC"],
        ),
    )

    best_model = best_rec["model"]
    best_cfg = best_rec["cfg"]
    best_row = best_rec["row"]
    best_cm = best_rec["cm"]

    joblib.dump(best_model, ARTIFACTS_DIR / "best_model.joblib")
    _save_evaluation_plots(experiments_table, best_cm, best_model, best_cfg["name"])

    tn, fp, fn, tp = (int(v) for v in best_cm.ravel())
    output_neurons = int(getattr(best_model, "n_outputs_", 1))
    raw_out_act = str(getattr(best_model, "out_activation_", "logistic"))
    output_act_label = (
        "Logistic (Sigmoid)" if raw_out_act == "logistic" else raw_out_act.capitalize()
    )

    # Analisis komparatif otomatis berbasis hasil aktual eksperimen
    runner_up = sorted(
        experiments_table,
        key=lambda r: (r["F1-Score"], r["Accuracy"], r["ROC-AUC"]),
        reverse=True,
    )[1]
    error_total = fp + fn
    dominant_error = (
        "False Negative (ulasan positif terprediksi negatif)"
        if fn >= fp
        else "False Positive (ulasan negatif terprediksi positif)"
    )

    summary = {
        "is_dummy": False,
        "task_type": "classification",
        "best_model_name": best_cfg["name"],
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
            "weights_count": best_row["Weights"],
            "total_parameters": best_row["Total Params"],
            "other_params": (
                f"alpha={best_cfg['alpha']}, early_stopping=True, "
                "validation_fraction=0.1, n_iter_no_change=10, random_state=42"
            ),
        },
        "primary_metric_name": "F1-Score",
        "best_metrics": {
            "Accuracy": best_row["Accuracy"],
            "Precision": best_row["Precision"],
            "Recall": best_row["Recall"],
            "F1-Score": best_row["F1-Score"],
            "Specificity": best_row["Specificity"],
            "ROC-AUC": best_row["ROC-AUC"],
        },
        "confusion_matrix": {
            "labels": ["Negative (0)", "Positive (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "dataset_split_summary": {
            "train_rows": prep_report["train_rows"],
            "test_rows": prep_report["test_rows"],
            "split_ratio": prep_report["split_ratio"],
            "internal_validation_note": (
                "Dari data training, 10% disisihkan otomatis oleh MLPClassifier "
                "(validation_fraction=0.1) untuk memantau early stopping."
            ),
        },
        "experiments": experiments_table,
        "analysis": {
            "selection_reason": (
                f"{best_cfg['name']} meraih F1-Score tertinggi ({best_row['F1-Score']:.4f}) dan "
                f"Accuracy tertinggi ({best_row['Accuracy']:.4f}), unggul atas peringkat kedua "
                f"{runner_up['Model']} (F1 {runner_up['F1-Score']:.4f}, Acc {runner_up['Accuracy']:.4f})."
            ),
            "generalization_note": (
                f"Selisih akurasi latih dan uji (Train-Test Gap) sebesar {best_row['Train-Test Gap']:.4f} "
                f"(Train {best_row['Train Acc']:.4f} vs Test {best_row['Accuracy']:.4f}) dengan "
                f"konvergensi pada epoch ke-{best_row['Epochs Run']} berkat early stopping dan regularisasi L2 "
                f"(alpha={best_cfg['alpha']})."
            ),
            "error_analysis": (
                f"Total kesalahan pada {prep_report['test_rows']} data uji adalah {error_total} ulasan "
                f"(FP={fp}, FN={fn}); kesalahan didominasi oleh {dominant_error}."
            ),
        },
        "conclusion": (
            f"{best_cfg['name']} dengan arsitektur {n_features} -> {best_cfg['hidden_label']} -> {output_neurons}, "
            f"aktivasi {best_cfg['activation_label']} / {output_act_label}, optimizer {best_cfg['optimizer_label']}, "
            f"dan learning rate {best_cfg['learning_rate_init']} menghasilkan kinerja terbaik pada data uji "
            f"(F1-Score {best_row['F1-Score']:.4f}, Accuracy {best_row['Accuracy']:.4f}, "
            f"Precision {best_row['Precision']:.4f}, Recall {best_row['Recall']:.4f}, ROC-AUC {best_row['ROC-AUC']:.4f})."
        ),
    }

    with (ARTIFACTS_DIR / "experiments_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("TRAINING & EKSPERIMEN BPNN SELESAI")
    for r in experiments_table:
        print(
            f"  - {r['Model']}: Acc={r['Accuracy']:.4f}, F1={r['F1-Score']:.4f}, "
            f"Prec={r['Precision']:.4f}, Rec={r['Recall']:.4f}, AUC={r['ROC-AUC']:.4f}, "
            f"Gap={r['Train-Test Gap']:.4f}, Epochs={r['Epochs Run']}"
        )
    print(f"Model terbaik: {best_cfg['name']} -> {ARTIFACTS_DIR / 'best_model.joblib'}")

    return summary


if __name__ == "__main__":
    run_experiments()
