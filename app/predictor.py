"""Lapisan inferensi untuk menghubungkan aplikasi dengan preprocessor dan model BPNN."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd

from app.config_loader import find_existing_artifact


@dataclass
class PredictionResult:
    """Hasil prediksi terstruktur untuk klasifikasi maupun regresi."""

    prediction_label: str
    raw_prediction: Any
    probabilities: dict[str, float] | None
    is_dummy: bool
    model_source: str
    input_df: pd.DataFrame
    transformed_values: list[float] | None = None


def _map_class_label(raw_value: Any, class_labels: dict[str, str]) -> str:
    """Memetakan nilai kelas mentah ke label yang mudah dibaca."""
    key = str(raw_value)
    if key in class_labels:
        return class_labels[key]
    return key


def _extract_numeric_signal(input_values: dict[str, Any], features: list[dict[str, Any]]) -> float:
    """Menghitung skor ternormalisasi [0, 1] dari input pengguna untuk mode simulasi."""
    scores: list[float] = []
    for feat in features:
        name = feat["name"]
        value = input_values[name]
        ftype = feat.get("type", "float")

        if ftype in ("int", "float"):
            min_val = float(feat.get("min", 0.0))
            max_val = float(feat.get("max", 1.0))
            span = max(max_val - min_val, 1e-9)
            norm = (float(value) - min_val) / span
            scores.append(min(max(norm, 0.0), 1.0))
        elif ftype == "select":
            options = feat.get("options", [])
            if len(options) > 1 and value in options:
                scores.append(options.index(value) / (len(options) - 1))
            else:
                scores.append(0.5)

    return sum(scores) / len(scores) if scores else 0.5


def _run_dummy_prediction(
    input_values: dict[str, Any],
    features_cfg: dict[str, Any],
    input_df: pd.DataFrame,
) -> PredictionResult:
    """Menjalankan prediksi simulasi ketika best_model belum tersedia di artifacts/."""
    task_type = features_cfg.get("task_type", "classification")
    dataset_info = features_cfg.get("dataset_info", {})
    features = features_cfg.get("features", [])
    signal = _extract_numeric_signal(input_values, features)

    if task_type == "regression":
        predicted_val = round(signal * 100.0, 2)
        unit = dataset_info.get("unit", "").strip()
        label = f"{predicted_val} {unit}".strip()
        return PredictionResult(
            prediction_label=label,
            raw_prediction=predicted_val,
            probabilities=None,
            is_dummy=True,
            model_source="Dummy Regressor (Simulasi Hari 1–3)",
            input_df=input_df,
        )

    class_labels = dataset_info.get("class_labels") or {"0": "Kelas 0", "1": "Kelas 1"}
    keys = list(class_labels.keys())

    if len(keys) == 2:
        # Kurva logistik sederhana agar perubahan input langsung terlihat pada confidence
        p_pos = 1.0 / (1.0 + math.exp(-5.0 * (signal - 0.5)))
        probs = {
            class_labels[keys[0]]: round(1.0 - p_pos, 4),
            class_labels[keys[1]]: round(p_pos, 4),
        }
        best_idx = 1 if p_pos >= 0.5 else 0
        raw_pred = keys[best_idx]
        pred_label = class_labels[raw_pred]
    else:
        weights = [1.0 / (1.0 + abs(signal - (i / max(len(keys) - 1, 1)))) for i in range(len(keys))]
        total = sum(weights)
        probs = {class_labels[k]: round(w / total, 4) for k, w in zip(keys, weights)}
        best_key = max(keys, key=lambda k: probs[class_labels[k]])
        raw_pred = best_key
        pred_label = class_labels[best_key]

    return PredictionResult(
        prediction_label=pred_label,
        raw_prediction=raw_pred,
        probabilities=probs,
        is_dummy=True,
        model_source="Dummy Classifier (Simulasi Hari 1–3)",
        input_df=input_df,
    )


def predict_sample(input_values: dict[str, Any], features_cfg: dict[str, Any]) -> PredictionResult:
    """Memprediksi satu sampel input menggunakan model nyata (jika tersedia) atau dummy model."""
    features = features_cfg.get("features", [])
    ordered_columns = [feat["name"] for feat in features]
    input_df = pd.DataFrame([{col: input_values[col] for col in ordered_columns}])

    model_path = find_existing_artifact("best_model")
    if model_path is None:
        return _run_dummy_prediction(input_values, features_cfg, input_df)

    model = joblib.load(model_path)
    preprocessor_path = find_existing_artifact("preprocessor")

    transformed_preview: list[float] | None = None
    if preprocessor_path is not None:
        preprocessor = joblib.load(preprocessor_path)
        model_input = preprocessor.transform(input_df)
        dense_row = model_input.toarray()[0] if hasattr(model_input, "toarray") else model_input[0]
        transformed_preview = [round(float(v), 4) for v in dense_row]
    else:
        model_input = input_df

    raw_pred = model.predict(model_input)[0]
    task_type = features_cfg.get("task_type", "classification")
    dataset_info = features_cfg.get("dataset_info", {})

    if task_type == "regression":
        numeric_pred = round(float(raw_pred), 4)
        unit = dataset_info.get("unit", "").strip()
        label = f"{numeric_pred} {unit}".strip()
        return PredictionResult(
            prediction_label=label,
            raw_prediction=numeric_pred,
            probabilities=None,
            is_dummy=False,
            model_source=f"Model Terintegrasi ({model_path.name})",
            input_df=input_df,
            transformed_values=transformed_preview,
        )

    class_labels = dataset_info.get("class_labels") or {}
    pred_label = _map_class_label(raw_pred, class_labels)

    probabilities: dict[str, float] | None = None
    if hasattr(model, "predict_proba"):
        proba_row = model.predict_proba(model_input)[0]
        model_classes = getattr(model, "classes_", list(range(len(proba_row))))
        probabilities = {
            _map_class_label(cls_val, class_labels): round(float(prob), 4)
            for cls_val, prob in zip(model_classes, proba_row)
        }

    return PredictionResult(
        prediction_label=pred_label,
        raw_prediction=raw_pred,
        probabilities=probabilities,
        is_dummy=False,
        model_source=f"Model Terintegrasi ({model_path.name})",
        input_df=input_df,
        transformed_values=transformed_preview,
    )
