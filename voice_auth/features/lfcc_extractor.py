"""LFCC feature extraction (linear-frequency cepstral coefficients).

Same framing and log compression as the MFCC path (``n_fft``,
``win_length``, ``hop_length``, power spectrum in dB, orthonormal DCT-II),
but the triangular filters are spaced *linearly* from 0 Hz to Nyquist
instead of on the mel scale. This keeps the high-frequency resolution where
many TTS/VC artefacts lie; LFCC is the front end of the ASVspoof 2019
LFCC-GMM baseline.
"""

from __future__ import annotations

import librosa
import numpy as np
from scipy.fft import dct

from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import FeatureError, add_deltas


def linear_filterbank(sample_rate: int, n_fft: int, n_filters: int) -> np.ndarray:
    """Triangular filters ``(n_filters, 1 + n_fft // 2)`` equally spaced over 0..Nyquist."""
    freqs = np.linspace(0.0, sample_rate / 2, 1 + n_fft // 2)
    edges = np.linspace(0.0, sample_rate / 2, n_filters + 2)
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - lower) / (centre - lower)
    falling = (upper - freqs) / (upper - centre)
    return np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)


def extract_lfcc(signal: np.ndarray, sample_rate: int, settings: Settings, deltas: bool = False) -> np.ndarray:
    """Return LFCCs shaped ``(n_mfcc, n_frames)`` (``3 * n_mfcc`` rows with deltas).

    Frames match :func:`~voice_auth.features.mfcc_extractor.extract_mfcc`
    for the same settings, so both features fill the same CNN input.
    """
    if signal.size < settings.win_length:
        raise FeatureError("Signal is too short for feature extraction.")
    power = np.abs(librosa.stft(
        y=np.asarray(signal, dtype=np.float32),
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
        win_length=settings.win_length,
    )) ** 2
    energies = linear_filterbank(sample_rate, settings.n_fft, settings.n_lfcc_filters) @ power
    lfcc = dct(librosa.power_to_db(energies), axis=0, type=2, norm="ortho")[:settings.n_mfcc]
    if deltas:
        lfcc = add_deltas(lfcc)
    return lfcc.astype(np.float32)
