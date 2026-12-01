"""Aplikasi utama Streamlit untuk Project 3 Data Sains (BPNN)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Pastikan folder root project ada di sys.path agar import `app.*` selalu valid
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config_loader import (
    get_artifact_status,
    load_experiments_summary,
    load_features_config,
)
from app.predictor import PredictionResult, predict_sample


def _render_sidebar(
    features_cfg: dict[str, Any],
    exp_summary: dict[str, Any],
    artifact_status: dict[str, bool],
) -> None:
    """Menampilkan status integrasi artefak dan ringkasan arsitektur pada sidebar."""
    with st.sidebar:
        st.header("Status Integrasi")

        if artifact_status["best_model"] and artifact_status["preprocessor"]:
            st.success("Model & Preprocessor Terintegrasi")
        elif artifact_status["best_model"]:
            st.warning("Model Terpasang (Tanpa Preprocessor)")
        else:
            st.info("Mode Simulasi (Dummy Model)")

        st.caption("Kelengkapan file `artifacts/`:")
        labels = {
            "features_config": "features_config.json",
            "experiments_summary": "experiments_summary.json",
            "preprocessor": "preprocessor.joblib (Orang 2)",
            "best_model": "best_model.joblib (Orang 3)",
        }
        for key, display_name in labels.items():
            icon = "✅" if artifact_status.get(key) else "⏳"
            st.write(f"{icon} `{display_name}`")

        st.divider()
        st.subheader("Ringkasan Model")
        arch = exp_summary.get("architecture", {})
        hidden = "-".join(str(n) for n in arch.get("hidden_layers", [])) or "-"
        st.write(f"**Model:** {exp_summary.get('best_model_name', '-')}")
        st.write(f"**Jenis:** {features_cfg.get('task_type', '-').capitalize()}")
        st.write(
            f"**Topologi:** `{arch.get('input_neurons', '?')} → {hidden} → {arch.get('output_neurons', '?')}`"
        )
        st.write(f"**Framework:** {arch.get('framework', '-')}")


def _render_feature_input(feat: dict[str, Any]) -> Any:
    """Merender komponen input Streamlit sesuai tipe fitur pada features_config.json."""
    label = feat.get("label", feat["name"])
    unit = feat.get("unit", "").strip()
    display_label = f"{label} ({unit})" if unit else label
    help_text = feat.get("description", "")
    ftype = feat.get("type", "float")

    if ftype == "select":
        options = feat.get("options", [])
        default_val = feat.get("default")
        default_idx = options.index(default_val) if default_val in options else 0
        return st.selectbox(
            display_label,
            options=options,
            index=default_idx,
            key=f"input_{feat['name']}",
            help=help_text,
        )

    if ftype == "int":
        return st.number_input(
            display_label,
            min_value=int(feat.get("min", 0)),
            max_value=int(feat.get("max", 1000000)),
            value=int(feat.get("default", 0)),
            step=int(feat.get("step", 1)),
            key=f"input_{feat['name']}",
            help=help_text,
        )

    return st.number_input(
        display_label,
        min_value=float(feat.get("min", 0.0)),
        max_value=float(feat.get("max", 1000000.0)),
        value=float(feat.get("default", 0.0)),
        step=float(feat.get("step", 0.1)),
        key=f"input_{feat['name']}",
        help=help_text,
    )


def _render_prediction_result(result: PredictionResult, features_cfg: dict[str, Any]) -> None:
    """Menampilkan hasil prediksi/klasifikasi serta detail pendukungnya."""
    if result.is_dummy:
        st.warning(
            "Aplikasi masih berjalan dalam **Mode Simulasi (Dummy Model)** karena file "
            "`artifacts/best_model.joblib` belum tersedia."
        )

    task_type = features_cfg.get("task_type", "classification")
    target_name = features_cfg.get("dataset_info", {}).get("target_name", "Target")

    col_res, col_meta = st.columns([2, 1])
    with col_res:
        st.metric(label=f"Hasil Prediksi ({target_name})", value=result.prediction_label)
    with col_meta:
        st.metric(label="Sumber Model", value="Real BPNN" if not result.is_dummy else "Dummy Mode")

    if task_type == "classification" and result.probabilities:
        st.subheader("Distribusi Probabilitas Kelas")
        prob_df = pd.DataFrame(
            [
                {"Kelas": cls_name, "Probabilitas": prob, "Persentase (%)": round(prob * 100, 2)}
                for cls_name, prob in result.probabilities.items()
            ]
        )
        st.bar_chart(prob_df.set_index("Kelas")["Persentase (%)"])
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with st.expander("Lihat Detail Data Input"):
        st.write("**Input Mentah Pengguna:**")
        st.dataframe(result.input_df, use_container_width=True, hide_index=True)
        if result.transformed_values is not None:
            st.write("**Hasil Transformasi Preprocessor (input ke BPNN):**")
            st.code(str(result.transformed_values))


def _render_prediction_tab(features_cfg: dict[str, Any]) -> None:
    """Tab 1: Formulir input fitur dinamis dan output prediksi."""
    st.subheader("Simulasi & Prediksi Data Baru")

    if features_cfg.get("is_dummy"):
        st.info(
            "Saat ini form masih menggunakan **contoh fitur placeholder** (`artifacts/features_config.json`). "
            "Setelah Orang 1 menetapkan dataset & fitur final, perbarui file konfigurasi tersebut."
        )

    features = features_cfg.get("features", [])
    if not features:
        st.error("Belum ada fitur yang didefinisikan pada `artifacts/features_config.json`.")
        return

    with st.form("prediction_form"):
        cols = st.columns(2)
        input_values: dict[str, Any] = {}
        for idx, feat in enumerate(features):
            with cols[idx % 2]:
                input_values[feat["name"]] = _render_feature_input(feat)

        submitted = st.form_submit_button(
            "Jalankan Prediksi",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            result = predict_sample(input_values, features_cfg)
            st.divider()
            _render_prediction_result(result, features_cfg)
        except Exception as exc:
            st.error(
                "Gagal menjalankan prediksi. Pastikan urutan fitur pada `features_config.json`, "
                f"`preprocessor.joblib`, dan `best_model.joblib` sudah sesuai.\n\nDetail: `{exc}`"
            )


def _render_model_tab(features_cfg: dict[str, Any], exp_summary: dict[str, Any]) -> None:
    """Tab 2: Spesifikasi arsitektur BPNN dan tabel perbandingan >= 3 eksperimen."""
    st.subheader("Arsitektur Backpropagation Neural Network (BPNN)")

    if exp_summary.get("is_dummy"):
        st.info(
            "Data di halaman ini masih berupa **contoh eksperimen** (`artifacts/experiments_summary.json`). "
            "Orang 3 akan memperbaruinya setelah 3+ eksperimen model selesai."
        )

    arch = exp_summary.get("architecture", {})
    hidden_list = arch.get("hidden_layers", [])
    hidden_str = " → ".join(f"{n} neuron" for n in hidden_list) if hidden_list else "-"

    st.markdown(
        f"**Topologi Jaringan:** `{arch.get('input_neurons', '?')} Input` → "
        f"`{hidden_str}` → `{arch.get('output_neurons', '?')} Output`"
    )

    spec_rows = [
        ("Model Terbaik", str(exp_summary.get("best_model_name", "-"))),
        ("Framework", str(arch.get("framework", "-"))),
        ("Jumlah Input Neuron", str(arch.get("input_neurons", "-"))),
        ("Jumlah Hidden Layer", str(len(hidden_list))),
        ("Neuron per Hidden Layer", str(hidden_list)),
        ("Fungsi Aktivasi Hidden", str(arch.get("hidden_activation", "-"))),
        ("Jumlah Output Neuron", str(arch.get("output_neurons", "-"))),
        ("Fungsi Aktivasi Output", str(arch.get("output_activation", "-"))),
        ("Learning Rate", str(arch.get("learning_rate", "-"))),
        ("Epoch", str(arch.get("epochs", "-"))),
        ("Batch Size", str(arch.get("batch_size", "-"))),
        ("Optimizer", str(arch.get("optimizer", "-"))),
        ("Pembagian Data", str(features_cfg.get("dataset_info", {}).get("split_ratio", "-"))),
        ("Parameter Tambahan", str(arch.get("other_params", "-"))),
    ]
    spec_df = pd.DataFrame(spec_rows, columns=["Komponen", "Konfigurasi"])
    st.dataframe(spec_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Metrik Evaluasi Model Terbaik")
    best_metrics = exp_summary.get("best_metrics", {})
    if best_metrics:
        metric_cols = st.columns(len(best_metrics))
        for col, (m_name, m_val) in zip(metric_cols, best_metrics.items()):
            col.metric(label=m_name, value=str(m_val))

    st.divider()
    st.subheader("Perbandingan Eksperimen Model (Minimal 3 Konfigurasi)")
    experiments = exp_summary.get("experiments", [])
    if experiments:
        exp_df = pd.DataFrame(experiments)
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

        primary_metric = exp_summary.get("primary_metric_name", "")
        if primary_metric in exp_df.columns and "Model" in exp_df.columns:
            st.caption(f"Perbandingan Metrik Utama ({primary_metric})")
            st.bar_chart(exp_df.set_index("Model")[primary_metric])

    conclusion = exp_summary.get("conclusion", "")
    if conclusion:
        st.success(f"**Kesimpulan Pemilihan Model:** {conclusion}")


def _render_dataset_tab(features_cfg: dict[str, Any]) -> None:
    """Tab 3: Identifikasi masalah, metadata dataset, dan referensi setiap fitur."""
    st.subheader("Identifikasi Masalah")
    prob = features_cfg.get("problem_identification", {})
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Permasalahan:**\n{prob.get('problem', '-')}")
        st.markdown(f"**Mengapa Penting:**\n{prob.get('importance', '-')}")
    with col2:
        st.markdown(f"**Pihak yang Membutuhkan:**\n{prob.get('target_users', '-')}")
        st.markdown(f"**Tujuan Aplikasi:**\n{prob.get('goal', '-')}")

    st.divider()
    st.subheader("Informasi Dataset & Target")
    ds = features_cfg.get("dataset_info", {})
    ds_rows = [
        ("Nama Dataset", str(ds.get("name", "-"))),
        ("Sumber Dataset", str(ds.get("source", "-"))),
        ("Jumlah Baris", str(ds.get("total_rows", "-"))),
        ("Jumlah Fitur", str(ds.get("total_features", len(features_cfg.get("features", []))))),
        ("Periode Data", str(ds.get("period", "-"))),
        ("Pembagian Data", str(ds.get("split_ratio", "-"))),
        ("Variabel Target", str(ds.get("target_name", "-"))),
        ("Penjelasan Target", str(ds.get("target_description", "-"))),
    ]
    st.dataframe(pd.DataFrame(ds_rows, columns=["Atribut", "Keterangan"]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Daftar Fitur & Referensi Pendukung")
    st.caption("Setiap fitur wajib memiliki alasan pemilihan dan referensi pendukung yang jelas.")
    features = features_cfg.get("features", [])
    if features:
        feat_rows = [
            {
                "Nama Variabel": f.get("name", "-"),
                "Label UI": f.get("label", "-"),
                "Tipe": f.get("type", "-"),
                "Deskripsi": f.get("description", "-"),
                "Alasan Digunakan": f.get("reason", "-"),
                "Referensi Pendukung": f.get("reference", "-"),
            }
            for f in features
        ]
        st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)


def main() -> None:
    """Titik masuk utama aplikasi Streamlit."""
    st.set_page_config(
        page_title="Project 3 Data Sains — BPNN",
        page_icon="🧠",
        layout="wide",
    )

    try:
        features_cfg = load_features_config()
        exp_summary = load_experiments_summary()
    except Exception as exc:
        st.error(f"Gagal memuat konfigurasi di `artifacts/`: {exc}")
        st.stop()

    artifact_status = get_artifact_status()
    _render_sidebar(features_cfg, exp_summary, artifact_status)

    st.title(features_cfg.get("project_title", "Aplikasi BPNN"))
    st.caption(features_cfg.get("project_subtitle", "Implementasi Backpropagation Neural Network"))

    tab_predict, tab_model, tab_dataset = st.tabs(
        [
            "Prediksi / Klasifikasi",
            "Informasi Model & Eksperimen",
            "Dataset & Referensi Fitur",
        ]
    )

    with tab_predict:
        _render_prediction_tab(features_cfg)
    with tab_model:
        _render_model_tab(features_cfg, exp_summary)
    with tab_dataset:
        _render_dataset_tab(features_cfg)


if __name__ == "__main__":
    main()
