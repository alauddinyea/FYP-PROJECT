"""Shared helpers for the training/evaluation command-line scripts."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import Settings, default_artifacts_dir, default_db_path, default_log_dir
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.utils.logging_config import setup_logging


def open_environment() -> tuple[DatabaseManager, Settings, Path]:
    """Configure logging, open the database and return (db, settings, artifacts_dir)."""
    setup_logging(default_log_dir())
    db = DatabaseManager(default_db_path())
    db.initialize()
    return db, db.load_settings(), default_artifacts_dir()


def timestamp_version() -> str:
    return datetime.now().strftime("v%Y%m%d-%H%M%S")


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def print_progress(done: int, total: int) -> None:
    sys.stdout.write(f"\r  features: {done}/{total} ({done / total:.0%})")
    sys.stdout.flush()
    if done == total:
        sys.stdout.write("\n")


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def headline(report: dict[str, Any]) -> dict[str, Any]:
    """The subset of a classification report stored in the model registry."""
    keys = ("n", "eer", "eer_threshold", "roc_auc", "threshold", "accuracy", "precision", "recall",
            "f1", "far", "frr", "confusion_matrix")
    return {k: report[k] for k in keys if k in report}
