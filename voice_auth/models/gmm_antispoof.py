"""LFCC-GMM anti-spoofing backend (experimental, selectable, fail-closed).

The A1 LFCC-GMM baseline (two 512-component diagonal-covariance GMMs over
60-dim LFCC + deltas + delta-deltas) can replace the CNN behind the same
``predict()`` interface. The score is the mean frame log-likelihood ratio
(LLR) ``log p(x|bona fide) - log p(x|spoof)``; higher = more bona fide; the
check passes when ``LLR >= threshold``.

Selection: an optional ``antispoof_backend.json`` in the artifacts directory::

    {"backend": "lfcc_gmm",
     "model_path": "antispoof_gmm/heldout_A01-v20261119-173556",
     "llr_threshold": 0.0}

Without the file the CNN is used, exactly as before. An unreadable or
invalid file never falls back to the CNN: anti-spoofing is NOT READY.

Model package (``artifacts/<model_path>/``): ``config.json`` (kind, score
type, version, feature settings and the SHA-256 of each parameter file) and
the two ``.npz`` parameter files, copied unchanged from the experiment.
Every file hash is verified before the package is accepted.

Readiness (strict, same policy as the CNN): files verified is NOT enough.
The configured LLR threshold must have a registered dev calibration and an
evaluation at that threshold with an acceptable EER (registry record
``antispoof_lfcc_gmm``). No such record exists, so the threshold is
UNCALIBRATED and the backend is NOT READY: it never grants anything.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from voice_auth.config.settings import Settings, SettingsError
from voice_auth.features.mfcc_extractor import antispoof_features
from voice_auth.models.antispoof_model import AntiSpoofResult, ModelNotReadyError

logger = logging.getLogger(__name__)

BACKEND_FILE = "antispoof_backend.json"
CNN, LFCC_GMM = "cnn", "lfcc_gmm"
BACKENDS = (CNN, LFCC_GMM)
GMM_MODEL_NAME = "antispoof_lfcc_gmm"  # registry name a future calibration/evaluation would use
CONFIG_FILE = "config.json"
KIND = "lfcc_gmm"
SCORE_TYPE = "llr"
# Settings that change the signal the app passes in, or the frames; they must equal the model's.
COMPATIBILITY_KEYS = ("sample_rate", "vad_top_db", "n_fft", "win_length", "hop_length")


class BackendConfigError(ValueError):
    """``antispoof_backend.json`` exists but cannot be used."""


@dataclass(frozen=True)
class BackendConfig:
    backend: str = CNN
    model_path: str = ""       # relative to the artifacts directory (LFCC-GMM only)
    llr_threshold: float = 0.0  # LFCC-GMM decision threshold; UNCALIBRATED unless registered
    note: str = ""


def load_backend_config(artifacts_dir: Path) -> BackendConfig:
    """The selected backend; the CNN default if the file is absent. Raises BackendConfigError."""
    path = Path(artifacts_dir) / BACKEND_FILE
    if not path.exists():
        return BackendConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackendConfigError(f"{BACKEND_FILE} cannot be read: {exc}") from None
    if not isinstance(raw, dict):
        raise BackendConfigError(f"{BACKEND_FILE} must contain a JSON object.")
    unknown = set(raw) - {f.name for f in fields(BackendConfig)}
    if unknown:
        raise BackendConfigError(f"{BACKEND_FILE} has unknown key(s): {', '.join(sorted(unknown))}.")
    backend = raw.get("backend")
    if backend not in BACKENDS:
        raise BackendConfigError(f"{BACKEND_FILE}: backend must be one of {', '.join(BACKENDS)} (got {backend!r}).")
    if backend == CNN:
        return BackendConfig(note=str(raw.get("note", "")))
    model_path = raw.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise BackendConfigError(f"{BACKEND_FILE}: model_path is required for {LFCC_GMM}.")
    parts = PurePosixPath(model_path.replace("\\", "/")).parts
    if Path(model_path).is_absolute() or ":" in model_path or ".." in parts:
        raise BackendConfigError(f"{BACKEND_FILE}: model_path must be relative to the artifacts directory.")
    threshold = raw.get("llr_threshold", 0.0)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise BackendConfigError(f"{BACKEND_FILE}: llr_threshold must be a finite number.")
    return BackendConfig(LFCC_GMM, "/".join(parts), float(threshold), str(raw.get("note", "")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class DiagGmm:
    """Diagonal-covariance GMM rebuilt from saved parameters (same formula as the experiment)."""

    weights: np.ndarray      # (k,)
    means: np.ndarray        # (k, d)
    covariances: np.ndarray  # (k, d)

    @classmethod
    def load(cls, path: Path) -> "DiagGmm":
        try:
            with np.load(path, allow_pickle=False) as z:
                gmm = cls(np.asarray(z["weights"], np.float64), np.asarray(z["means"], np.float64),
                          np.asarray(z["covariances"], np.float64))
        except Exception as exc:  # missing keys, corrupt archive
            raise ModelNotReadyError(f"Cannot read GMM parameters {path.name}: {exc}") from None
        if gmm.means.ndim != 2:
            raise ModelNotReadyError(f"Invalid GMM parameters in {path.name}")
        k, d = gmm.means.shape
        if (gmm.weights.shape != (k,) or gmm.covariances.shape != (k, d) or not np.all(np.isfinite(gmm.means))
                or not np.all(gmm.covariances > 0) or not np.all(gmm.weights > 0)
                or not math.isclose(float(gmm.weights.sum()), 1.0, abs_tol=1e-6)):
            raise ModelNotReadyError(f"Invalid GMM parameters in {path.name}")
        return gmm

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Per-frame log-likelihood ``(n,)``."""
        precision = 1.0 / self.covariances
        d = self.means.shape[1]
        log_det = np.sum(np.log(self.covariances), axis=1)
        maha = (x ** 2) @ precision.T - 2.0 * x @ (self.means * precision).T + np.sum(self.means ** 2 * precision, axis=1)
        log_prob = -0.5 * (d * np.log(2.0 * np.pi) + log_det + maha) + np.log(self.weights)
        top = log_prob.max(axis=1, keepdims=True)
        return (top + np.log(np.exp(log_prob - top).sum(axis=1, keepdims=True))).ravel()


def read_gmm_config(model_dir: Path) -> dict[str, Any]:
    path = Path(model_dir) / CONFIG_FILE
    if not path.is_file():
        raise ModelNotReadyError(f"LFCC-GMM model configuration not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelNotReadyError(f"LFCC-GMM model configuration is corrupt: {exc}") from None
    if not isinstance(config, dict):
        raise ModelNotReadyError("LFCC-GMM model configuration must be a JSON object.")
    return config


def model_feature_settings(config: dict[str, Any]) -> Settings:
    values = config.get("feature_settings")
    if not isinstance(values, dict):
        raise ModelNotReadyError("LFCC-GMM configuration is missing 'feature_settings'.")
    try:
        settings = Settings.from_dict(values)
    except (SettingsError, TypeError, ValueError) as exc:
        raise ModelNotReadyError(f"LFCC-GMM feature settings are invalid: {exc}") from None
    if settings.antispoof_feature != "lfcc":
        raise ModelNotReadyError("LFCC-GMM feature settings must use antispoof_feature 'lfcc'.")
    return settings


def check_gmm_dir(model_dir: Path, settings: Settings) -> str | None:
    """A human-readable problem with the package, or None if every file is present and verified."""
    model_dir = Path(model_dir)
    try:
        config = read_gmm_config(model_dir)
        feature = model_feature_settings(config)
    except ModelNotReadyError as exc:
        return str(exc)
    if config.get("kind") != KIND or config.get("score_type") != SCORE_TYPE:
        return f"{model_dir.name} is not an LFCC-GMM package (kind/score_type)."
    if config.get("status") != "trained" or not isinstance(config.get("version"), str):
        return f"LFCC-GMM package {model_dir.name} is not marked as trained or has no version."
    files = config.get("files")
    if not isinstance(files, dict) or set(files) != {"bonafide", "spoof"}:
        return "LFCC-GMM configuration must list exactly the 'bonafide' and 'spoof' parameter files."
    for role, entry in files.items():
        name = entry.get("file") if isinstance(entry, dict) else None
        digest = entry.get("sha256") if isinstance(entry, dict) else None
        if not isinstance(name, str) or Path(name).name != name or not isinstance(digest, str):
            return f"LFCC-GMM configuration has an invalid '{role}' file entry."
        path = model_dir / name
        if not path.is_file():
            return f"LFCC-GMM parameter file not found: {path}"
        if sha256_file(path) != digest.lower():
            return f"LFCC-GMM parameter file {name} does not match its recorded SHA-256 (altered or corrupt)."
    differing = [k for k in COMPATIBILITY_KEYS if getattr(feature, k) != getattr(settings, k)]
    if differing:
        return ("Current audio settings differ from those the LFCC-GMM was trained with "
                f"({', '.join(differing)}).")
    return None


class GmmAntiSpoofDetector:
    """A verified LFCC-GMM pair behind the AntiSpoofDetector ``predict()`` interface."""

    kind = LFCC_GMM

    def __init__(self, bonafide: DiagGmm, spoof: DiagGmm, feature_settings: Settings, threshold: float,
                 version: str, model_dir: Path | None = None) -> None:
        if not math.isfinite(threshold):
            raise ModelNotReadyError("The LLR threshold must be finite.")
        self.bonafide, self.spoof = bonafide, spoof
        self.feature_settings = feature_settings
        self.threshold = float(threshold)
        self.version = version
        self.model_dir = model_dir

    @classmethod
    def load(cls, model_dir: Path | str, settings: Settings, threshold: float) -> "GmmAntiSpoofDetector":
        model_dir = Path(model_dir)
        problem = check_gmm_dir(model_dir, settings)
        if problem:
            raise ModelNotReadyError(problem)
        config = read_gmm_config(model_dir)
        feature = model_feature_settings(config)
        bonafide = DiagGmm.load(model_dir / config["files"]["bonafide"]["file"])
        spoof = DiagGmm.load(model_dir / config["files"]["spoof"]["file"])
        dim = 3 * feature.n_mfcc
        if bonafide.means.shape[1] != dim or spoof.means.shape[1] != dim:
            raise ModelNotReadyError(f"LFCC-GMM dimension mismatch: expected {dim} features per frame.")
        logger.info("Loaded LFCC-GMM anti-spoofing model %s", config["version"])
        return cls(bonafide, spoof, feature, threshold, config["version"], model_dir)

    def frames(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """``(frames, 60)`` features exactly as in the experiment (float16 values, float64 array)."""
        feats = antispoof_features(signal, sample_rate, self.feature_settings)
        return np.ascontiguousarray(feats.T, dtype=np.float16).astype(np.float64)

    def score_signal(self, signal: np.ndarray, sample_rate: int) -> tuple[float, int]:
        x = self.frames(signal, sample_rate)
        if x.shape[0] == 0:
            raise ValueError("No feature frames: the signal is too short for LFCC-GMM scoring.")
        return float(np.mean(self.bonafide.score_samples(x) - self.spoof.score_samples(x))), int(x.shape[0])

    def predict(self, signal: np.ndarray, sample_rate: int, settings: Settings,
                threshold: float | None = None) -> AntiSpoofResult:
        """Classify a *preprocessed* speech signal; ``score`` is the LLR (not a probability)."""
        threshold = self.threshold if threshold is None else float(threshold)
        llr, n_frames = self.score_signal(signal, sample_rate)
        passed = math.isfinite(llr) and llr >= threshold
        return AntiSpoofResult(llr, threshold, passed, "bonafide" if passed else "spoof", n_frames, self.version)


def gmm_readiness_problem(record: dict[str, Any] | None, version: str, threshold: float,
                          max_eval_eer: float) -> str | None:
    """Why the configured LLR threshold may not be used, or None (same rules as the CNN)."""
    if record is None:
        return (f"LLR threshold {threshold:g} is UNCALIBRATED: no dev calibration or evaluation is "
                "registered for this model, so it is not used (fail-closed).")
    if record.get("version") != version:
        return (f"The registered LFCC-GMM record is for version {record.get('version')!r}, "
                f"not {version!r}; threshold UNCALIBRATED for this model.")
    metrics = record.get("metrics") or {}

    def same(value: Any) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                and math.isclose(value, threshold, rel_tol=0.0, abs_tol=1e-6))

    cal = metrics.get("calibration")
    if not isinstance(cal, dict) or cal.get("partition") != "dev" or not cal.get("n") or not same(cal.get("threshold")):
        return f"LLR threshold {threshold:g} is UNCALIBRATED: it is not the registered dev-calibrated threshold."
    ev = metrics.get("eval")
    if not isinstance(ev, dict) or not ev.get("n") or not same(ev.get("threshold")):
        return f"LLR threshold {threshold:g} was NOT evaluated (dev results do not count)."
    eer = ev.get("eer")
    if not isinstance(eer, (int, float)) or not math.isfinite(eer):
        return "Evaluation record has no valid EER; the model cannot be accepted."
    if eer > max_eval_eer:
        return f"Eval EER {eer:.2%} exceeds the maximum acceptable {max_eval_eer:.0%}; this model must not be used."
    return None
