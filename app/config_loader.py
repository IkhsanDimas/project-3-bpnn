"""Utilitas pemuatan konfigurasi dan pemeriksaan status artefak model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _load_json_file(path: Path) -> dict[str, Any]:
    """Memuat file JSON UTF-8 dan mengembalikan dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_features_config() -> dict[str, Any]:
    """Memuat skema fitur, informasi dataset, dan referensi dari artifacts/features_config.json."""
    return _load_json_file(ARTIFACTS_DIR / "features_config.json")


def load_experiments_summary() -> dict[str, Any]:
    """Memuat spesifikasi arsitektur BPNN dan tabel eksperimen dari artifacts/experiments_summary.json."""
    return _load_json_file(ARTIFACTS_DIR / "experiments_summary.json")


def find_existing_artifact(stem: str) -> Path | None:
    """Mencari file artefak berformat .joblib atau .pkl berdasarkan nama dasar."""
    for ext in (".joblib", ".pkl"):
        candidate = ARTIFACTS_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def get_artifact_status() -> dict[str, bool]:
    """Mengembalikan status ketersediaan seluruh file kontrak di folder artifacts/."""
    return {
        "features_config": (ARTIFACTS_DIR / "features_config.json").exists(),
        "experiments_summary": (ARTIFACTS_DIR / "experiments_summary.json").exists(),
        "preprocessor": find_existing_artifact("preprocessor") is not None,
        "best_model": find_existing_artifact("best_model") is not None,
    }
