"""Full log-power spectrogram (anti-spoofing CNN input).

Same framing and log compression as the LFCC path (``n_fft``,
``win_length``, ``hop_length``, power spectrum in dB), but every one of the
``n_fft // 2 + 1`` frequency bins is kept: there is no filterbank and no DCT
truncation, so fine harmonic structure and abrupt spectral changes (e.g. at
the joins of concatenated speech units) stay visible to the CNN. No deltas
are added: the CNN sees the time-frequency patterns directly.
"""

from __future__ import annotations

import librosa
import numpy as np

from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import FeatureError


def extract_log_spectrogram(signal: np.ndarray, sample_rate: int, settings: Settings) -> np.ndarray:
    """Return the log-power spectrogram in dB, shaped ``(n_fft // 2 + 1, n_frames)``.

    Frames match :func:`~voice_auth.features.lfcc_extractor.extract_lfcc`
    for the same settings. ``sample_rate`` is unused (bins are fixed by
    ``n_fft``) and kept for a uniform extractor signature.
    """
    if signal.size < settings.win_length:
        raise FeatureError("Signal is too short for feature extraction.")
    power = np.abs(librosa.stft(
        y=np.asarray(signal, dtype=np.float32),
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
        win_length=settings.win_length,
    )) ** 2
    return librosa.power_to_db(power).astype(np.float32)
