"""Label-preserving audio augmentation for anti-spoofing training.

Applied to the *standardized* training audio (mono, 16 kHz, DC removed)
before the VAD and peak normalization, so augmented files then follow the
same preprocessing as live audio. Bona fide and spoof files are augmented
with the same random distribution, so the augmentation itself carries no
label information. Dev and eval audio is never augmented.

Each augmented copy gets at least one of:

* additive white noise at a random SNR (relative to the file's RMS),
* a gentle random filter: a high-pass (microphone/handling rumble removed)
  or a low-pass (band-limited channel).

Gain changes are deliberately not used: the VAD threshold is relative to
the peak and the signal is peak-normalized afterwards, so a gain change is
removed by preprocessing (verified by the tests).

Random draws come from ``default_rng([seed, file_index])``, so a copy is
reproducible and independent of the number of worker processes. This module
must not import TensorFlow (it runs in worker processes).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt


@dataclass(frozen=True)
class AugmentConfig:
    """Augmentation parameters (fixed before any experiment, not tuned)."""

    seed: int = 42
    noise_prob: float = 0.6
    snr_db: tuple[float, float] = (15.0, 40.0)
    filter_prob: float = 0.5
    highpass_hz: tuple[float, float] = (60.0, 250.0)   # 2nd-order Butterworth
    lowpass_hz: tuple[float, float] = (5000.0, 7500.0)  # 4th-order Butterworth

    def to_dict(self) -> dict[str, Any]:
        # Lists, not tuples, so the dict equals itself after a JSON round trip (cache keys).
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}


def add_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at ``snr_db`` relative to the signal power."""
    power = float(np.mean(np.square(audio, dtype=np.float64)))
    if power <= 0.0:
        return audio
    noise = rng.standard_normal(audio.size) * np.sqrt(power / 10 ** (snr_db / 10))
    return (audio + noise).astype(np.float32)


def apply_filter(audio: np.ndarray, sample_rate: int, kind: str, cutoff_hz: float) -> np.ndarray:
    """Butterworth high-pass (order 2) or low-pass (order 4) filter."""
    order = 2 if kind == "highpass" else 4
    sos = butter(order, cutoff_hz, btype=kind, fs=sample_rate, output="sos")
    return sosfilt(sos, audio).astype(np.float32)


def augment(audio: np.ndarray, sample_rate: int, config: AugmentConfig, index: int) -> tuple[np.ndarray, dict]:
    """Return the augmented audio and a description of what was applied."""
    rng = np.random.default_rng([config.seed, index])
    use_noise = rng.random() < config.noise_prob
    use_filter = rng.random() < config.filter_prob
    if not (use_noise or use_filter):
        use_noise = True  # every augmented copy differs from the original
    applied: dict[str, Any] = {}
    out = np.asarray(audio, dtype=np.float32)
    if use_filter:
        kind = "highpass" if rng.random() < 0.5 else "lowpass"
        low, high = config.highpass_hz if kind == "highpass" else config.lowpass_hz
        cutoff = float(rng.uniform(low, high))
        out = apply_filter(out, sample_rate, kind, cutoff)
        applied[kind] = cutoff
    if use_noise:
        snr = float(rng.uniform(*config.snr_db))
        out = add_noise(out, snr, rng)
        applied["snr_db"] = snr
    return out, applied
