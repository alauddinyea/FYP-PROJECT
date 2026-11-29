"""CNN anti-spoofing model (Module C).

Architectures: ``cnn`` (the default, :func:`build_cnn`) and ``lcnn``
(:func:`build_lcnn`, a light CNN with max-feature-map activations, used for
dev-only experiments).

Input: MFCC or LFCC (``antispoof_feature``) + delta + delta-delta, shape
``(3 * n_mfcc, antispoof_frames, 1)`` (60 x 400 with default settings: ~4 s
of speech), or the full log-power spectrogram, ``(n_fft // 2 + 1,
antispoof_frames, 1)`` (257 x 400), standardized with per-row mean/std
computed on the *training* partition only. For the spectrogram neither
filterbank size (``n_mels``, ``n_lfcc_filters``) is part of the
compatibility check.

Output: sigmoid probability that the audio is **bona fide** (label 1).

A model directory (``artifacts/antispoof/<version>/``) contains:

* ``model.keras``  : Keras weights + architecture
* ``config.json``  : feature settings, normalization stats, training metadata

A model is only usable if ``config.json`` says ``"status": "trained"`` (a
model whose dev scores collapsed is saved as ``"collapsed"``) and its
feature settings match the current application settings. Otherwise
:class:`ModelNotReadyError` is raised and authentication must fail.

TensorFlow/Keras is imported lazily so that the rest of the application (and
feature-extraction worker processes) do not pay its start-up cost.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import antispoof_features, sliding_windows

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
logger = logging.getLogger(__name__)

MODEL_NAME = "antispoof_cnn"
MODEL_FILE = "model.keras"
CONFIG_FILE = "config.json"
STATUS_TRAINED = "trained"
# Saved for diagnosis but never loadable: inference-mode dev scores have no usable spread.
STATUS_COLLAPSED = "collapsed"
# Keras' default (0.99) leaves the running statistics near their initial values
# after a few hundred steps, so inference-mode outputs differ from training mode.
BN_MOMENTUM = 0.9
# Minimum dev p95 - p5 of inference-mode scores for a model to be accepted.
MIN_SCORE_SPREAD = 0.10
# Settings that change the CNN input; they must match between training and inference.
FEATURE_KEYS = ("sample_rate", "n_mfcc", "n_mels", "n_fft", "win_length", "hop_length",
                "antispoof_frames", "vad_top_db", "antispoof_feature", "n_lfcc_filters")
# The filterbank size that matters for each feature type; the other one is ignored.
FILTERBANK_KEYS = {"mfcc": "n_mels", "lfcc": "n_lfcc_filters"}
# Models trained before LFCC existed recorded no feature type: they used MFCC.
LEGACY_FEATURE_SETTINGS = {"antispoof_feature": "mfcc"}
# Network architectures; "cnn" is the default (and the only one for registered models so far).
ARCHITECTURES = ("cnn", "lcnn")


class ModelNotReadyError(RuntimeError):
    """The model is missing, untrained, corrupt or incompatible."""


def feature_settings(settings: Settings) -> dict[str, Any]:
    return {key: getattr(settings, key) for key in FEATURE_KEYS}


def incompatible_settings(config: dict[str, Any], settings: Settings) -> list[str]:
    """Names of feature settings that differ from those used in training."""
    trained = LEGACY_FEATURE_SETTINGS | config.get("feature_settings", {})
    unused = set(FILTERBANK_KEYS.values()) - {FILTERBANK_KEYS.get(settings.antispoof_feature)}
    return [k for k in FEATURE_KEYS if k not in unused and trained.get(k) != getattr(settings, k)]


def build_cnn(n_coeffs: int, n_frames: int, seed: int = 42, dropout: float = 0.3) -> Any:
    """Compact 2-D CNN (~70k parameters) suitable for CPU training.

    4 x [Conv3x3 -> BatchNorm -> ReLU -> MaxPool] with 16/32/64/64 filters,
    global average pooling, a 64-unit dense layer and a sigmoid output.
    """
    import keras
    from keras import layers

    keras.utils.set_random_seed(seed)
    inputs = keras.Input(shape=(n_coeffs, n_frames, 1), name="mfcc_d_dd")
    x = inputs
    for filters in (16, 32, 64, 64):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_bonafide")(x)
    model = keras.Model(inputs, outputs, name=MODEL_NAME)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


_MFM: type | None = None


def max_feature_map() -> type:
    """The max-feature-map layer class, defined and registered with Keras on first use.

    It splits the channels into two halves and keeps their element-wise
    maximum, halving the channel count. Registration lets saved LCNN models
    be loaded (:meth:`AntiSpoofDetector.load` calls this first).
    """
    global _MFM
    if _MFM is None:
        import keras

        @keras.saving.register_keras_serializable(package="voice_auth")
        class MaxFeatureMap(keras.layers.Layer):
            def build(self, input_shape):
                if input_shape[-1] % 2:
                    raise ValueError(f"MaxFeatureMap needs an even channel count, got {input_shape[-1]}.")
                super().build(input_shape)

            def call(self, x):
                a, b = keras.ops.split(x, 2, axis=-1)
                return keras.ops.maximum(a, b)

            def compute_output_shape(self, input_shape):
                return (*input_shape[:-1], input_shape[-1] // 2)

        _MFM = MaxFeatureMap
    return _MFM


def build_lcnn(n_coeffs: int, n_frames: int, seed: int = 42, dropout: float = 0.5,
               weight_decay: float = 1e-4) -> Any:
    """Light CNN with max-feature-map (LCNN), sized for CPU training.

    Conv5x5/MFM -> MaxPool, then 3 x [Conv1x1/MFM -> BatchNorm -> Conv3x3/MFM
    -> MaxPool] with 16/24/32/32 channels after MFM, global average pooling,
    dropout and a sigmoid output. L2 weight decay on the conv kernels; the
    hyperparameters were fixed before any experiment.
    """
    import keras
    from keras import layers, regularizers

    mfm = max_feature_map()
    keras.utils.set_random_seed(seed)

    def conv_mfm(x, channels: int, size: int):
        x = layers.Conv2D(2 * channels, size, padding="same", use_bias=False,
                          kernel_regularizer=regularizers.L2(weight_decay))(x)
        return mfm()(x)

    inputs = keras.Input(shape=(n_coeffs, n_frames, 1), name="mfcc_d_dd")
    x = layers.MaxPooling2D(2, padding="same")(conv_mfm(inputs, 16, 5))
    for in_channels, channels in ((16, 24), (24, 32), (32, 32)):
        x = conv_mfm(x, in_channels, 1)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
        x = conv_mfm(x, channels, 3)
        x = layers.MaxPooling2D(2, padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="p_bonafide")(x)
    model = keras.Model(inputs, outputs, name="antispoof_lcnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"), keras.metrics.AUC(name="auc")],
    )
    return model


def build_model(architecture: str, n_coeffs: int, n_frames: int, seed: int = 42) -> Any:
    """Build one of :data:`ARCHITECTURES` with its fixed hyperparameters."""
    if architecture == "cnn":
        return build_cnn(n_coeffs, n_frames, seed=seed)
    if architecture == "lcnn":
        return build_lcnn(n_coeffs, n_frames, seed=seed)
    raise ValueError(f"Unknown architecture {architecture!r}; expected one of {', '.join(ARCHITECTURES)}.")


def score_diagnostics(scores: Any) -> dict[str, float]:
    """Distribution summary of inference-mode scores (used to detect collapse)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0:
        return {"n": 0}
    p1, p5, p50, p95, p99 = np.percentile(s, [1, 5, 50, 95, 99])
    return {"n": int(s.size), "min": float(s.min()), "p1": float(p1), "p5": float(p5),
            "median": float(p50), "p95": float(p95), "p99": float(p99), "max": float(s.max()),
            "std": float(s.std()), "spread": float(p95 - p5)}


def collapse_problem(diagnostics: dict[str, Any], min_spread: float = MIN_SCORE_SPREAD) -> str | None:
    """A message if the scores are too concentrated to be meaningful, else None."""
    if not diagnostics.get("n"):
        return "No scores to check."
    spread = diagnostics["spread"]
    if not np.isfinite(spread) or spread < min_spread:
        return (f"Inference scores collapsed: p95 - p5 = {spread:.4f} < {min_spread} "
                f"(range {diagnostics['min']:.3f}-{diagnostics['max']:.3f}).")
    return None


def normalize(batch: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardize ``(n, coeffs, frames)`` and add the channel axis."""
    out = (batch.astype(np.float32) - mean[None, :, None]) / std[None, :, None]
    return out[..., np.newaxis]


@dataclass(frozen=True)
class AntiSpoofResult:
    score: float          # P(bona fide) in [0, 1]
    threshold: float
    passed: bool          # score >= threshold
    label: str            # "bonafide" or "spoof"
    n_windows: int
    model_version: str


class AntiSpoofDetector:
    """A loaded, trained anti-spoofing model ready for inference."""

    def __init__(self, keras_model: Any, config: dict[str, Any], model_dir: Path) -> None:
        self.model = keras_model
        self.config = config
        self.model_dir = model_dir
        self.version: str = config.get("version", model_dir.name)
        self.mean = np.asarray(config["norm_mean"], dtype=np.float32)
        self.std = np.asarray(config["norm_std"], dtype=np.float32)
        self.n_frames = int(config["feature_settings"]["antispoof_frames"])

    @classmethod
    def load(cls, model_dir: Path | str, settings: Settings) -> "AntiSpoofDetector":
        model_dir = Path(model_dir)
        config = read_config(model_dir)
        problem = check_model_dir(model_dir, config, settings)
        if problem:
            raise ModelNotReadyError(problem)
        import keras

        max_feature_map()  # register the LCNN layer before loading
        try:
            model = keras.models.load_model(model_dir / MODEL_FILE, compile=False)
        except Exception as exc:  # corrupt/incompatible file
            raise ModelNotReadyError(f"Could not load anti-spoofing model: {exc}") from exc
        logger.info("Loaded anti-spoofing model %s", config.get("version"))
        return cls(model, config, model_dir)

    def score_features(self, features: np.ndarray) -> tuple[float, int]:
        """Mean P(bona fide) over sliding windows of a ``(coeffs, frames)`` matrix."""
        windows = sliding_windows(features, self.n_frames)
        probs = self.model.predict(normalize(windows, self.mean, self.std), verbose=0, batch_size=32)
        return float(np.mean(probs)), int(windows.shape[0])

    def score_many(self, features: list[np.ndarray], batch_size: int = 256) -> np.ndarray:
        """Score several utterances with batched inference (used for evaluation).

        Produces the same per-utterance scores as :meth:`score_features`.
        """
        windows = [sliding_windows(f, self.n_frames) for f in features]
        owners = np.concatenate([np.full(w.shape[0], i) for i, w in enumerate(windows)])
        stacked = normalize(np.concatenate(windows), self.mean, self.std)
        probs = self.model.predict(stacked, verbose=0, batch_size=batch_size).ravel()
        sums = np.bincount(owners, weights=probs, minlength=len(features))
        return sums / np.bincount(owners, minlength=len(features))

    def predict(self, signal: np.ndarray, sample_rate: int, settings: Settings,
                threshold: float | None = None) -> AntiSpoofResult:
        """Classify a *preprocessed* speech signal (output of ``preprocess``)."""
        threshold = settings.antispoof_threshold if threshold is None else threshold
        score, n_windows = self.score_features(antispoof_features(signal, sample_rate, settings))
        passed = score >= threshold
        return AntiSpoofResult(score, threshold, passed, "bonafide" if passed else "spoof",
                               n_windows, self.version)


def read_config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / CONFIG_FILE
    if not path.is_file():
        raise ModelNotReadyError(f"Model configuration not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelNotReadyError(f"Model configuration is corrupt: {exc}") from exc


def check_model_dir(model_dir: Path, config: dict[str, Any], settings: Settings) -> str | None:
    """Return a human-readable problem description, or None if usable."""
    if not (model_dir / MODEL_FILE).is_file():
        return f"Model weights not found: {model_dir / MODEL_FILE}"
    if config.get("status") != STATUS_TRAINED:
        return f"Model {model_dir.name} is not marked as trained (status={config.get('status')!r})."
    for key in ("norm_mean", "norm_std", "feature_settings"):
        if key not in config:
            return f"Model configuration is missing '{key}'."
    mismatched = incompatible_settings(config, settings)
    if mismatched:
        return ("Current feature settings differ from those used to train the model "
                f"({', '.join(mismatched)}). Restore them or retrain the model.")
    return None


def save_model(model: Any, model_dir: Path, config: dict[str, Any]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / MODEL_FILE)
    (model_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")
