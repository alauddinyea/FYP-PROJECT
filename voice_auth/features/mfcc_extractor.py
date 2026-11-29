"""MFCC feature extraction.

The parameters come from :class:`~voice_auth.config.settings.Settings` so
that training, enrollment and authentication use identical features.
"""

from __future__ import annotations

import librosa
import numpy as np

from voice_auth.config.settings import Settings


class FeatureError(ValueError):
    """Raised when features cannot be extracted from a signal."""


def extract_mfcc(signal: np.ndarray, sample_rate: int, settings: Settings, deltas: bool = False) -> np.ndarray:
    """Return MFCCs shaped ``(n_coeffs, n_frames)``.

    With ``deltas=True`` the first and second time-derivatives are stacked,
    giving ``3 * n_mfcc`` rows.
    """
    if signal.size < settings.win_length:
        raise FeatureError("Signal is too short for feature extraction.")
    mfcc = librosa.feature.mfcc(
        y=np.asarray(signal, dtype=np.float32),
        sr=sample_rate,
        n_mfcc=settings.n_mfcc,
        n_fft=settings.n_fft,
        win_length=settings.win_length,
        hop_length=settings.hop_length,
        n_mels=settings.n_mels,
        fmin=20.0,
        fmax=sample_rate / 2,
    )
    if deltas:
        mfcc = add_deltas(mfcc)
    return mfcc.astype(np.float32)


def add_deltas(features: np.ndarray) -> np.ndarray:
    """Stack first and second time-derivatives under ``(coeffs, frames)``."""
    # librosa.feature.delta needs at least ``width`` (default 9) frames.
    width = min(9, features.shape[1] if features.shape[1] % 2 else features.shape[1] - 1)
    if width < 3:
        raise FeatureError("Signal is too short to compute delta features.")
    return np.vstack([
        features,
        librosa.feature.delta(features, width=width, order=1),
        librosa.feature.delta(features, width=width, order=2),
    ])


def apply_cmvn(features: np.ndarray, variance: bool = True) -> np.ndarray:
    """Per-utterance cepstral mean (and variance) normalization over time."""
    normalized = features - features.mean(axis=1, keepdims=True)
    if variance:
        normalized = normalized / (features.std(axis=1, keepdims=True) + 1e-8)
    return normalized.astype(np.float32)


def antispoof_features(signal: np.ndarray, sample_rate: int, settings: Settings) -> np.ndarray:
    """Anti-spoofing CNN representation: MFCC or LFCC + delta + delta-delta,
    or the full log-power spectrogram.

    ``settings.antispoof_feature`` selects the feature. Returns
    ``(antispoof_feature_dim(settings), n_frames)`` of variable length. No
    per-utterance CMVN is applied, because channel/spectral offsets can be spoofing cues.
    Instead, the model applies global normalization statistics computed
    on the training partition only.
    """
    if settings.antispoof_feature == "mfcc":
        return extract_mfcc(signal, sample_rate, settings, deltas=True)
    if settings.antispoof_feature == "lfcc":
        from voice_auth.features.lfcc_extractor import extract_lfcc

        return extract_lfcc(signal, sample_rate, settings, deltas=True)
    if settings.antispoof_feature == "spectrogram":
        from voice_auth.features.spectrogram_extractor import extract_log_spectrogram

        return extract_log_spectrogram(signal, sample_rate, settings)
    raise FeatureError(f"Unknown anti-spoofing feature {settings.antispoof_feature!r}.")


def antispoof_feature_dim(settings: Settings) -> int:
    """Number of rows returned by :func:`antispoof_features` (CNN input height)."""
    if settings.antispoof_feature == "spectrogram":
        return settings.n_fft // 2 + 1
    return 3 * settings.n_mfcc


def sliding_windows(features: np.ndarray, n_frames: int, hop: int | None = None) -> np.ndarray:
    """Split ``(coeffs, frames)`` into ``(n_windows, coeffs, n_frames)``.

    Shorter inputs are padded by repetition into a single window, and the last
    window is aligned to the end so that no frames are dropped.
    """
    hop = hop or max(1, n_frames // 2)
    total = features.shape[1]
    if total <= n_frames:
        return fix_frames(features, n_frames)[np.newaxis]
    starts = list(range(0, total - n_frames + 1, hop))
    if starts[-1] != total - n_frames:
        starts.append(total - n_frames)
    return np.stack([features[:, s:s + n_frames] for s in starts])


def fix_frames(features: np.ndarray, n_frames: int, offset: int | None = None) -> np.ndarray:
    """Pad (by repetition) or crop ``(coeffs, frames)`` to exactly ``n_frames``.

    Cropping is centred unless an explicit ``offset`` is given (training can
    pass a random offset for augmentation).
    """
    current = features.shape[1]
    if current == 0:
        raise FeatureError("Feature matrix has no frames.")
    if current < n_frames:
        reps = int(np.ceil(n_frames / current))
        return np.tile(features, (1, reps))[:, :n_frames]
    start = (current - n_frames) // 2 if offset is None else int(np.clip(offset, 0, current - n_frames))
    return features[:, start:start + n_frames]
