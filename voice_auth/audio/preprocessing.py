"""Audio preprocessing pipeline shared by enrollment, training and authentication.

Pipeline (:func:`preprocess`):
    1. convert to mono float32
    2. resample to ``settings.sample_rate``
    3. remove DC offset
    4. assess quality (level, clipping, VAD, SNR) on the un-normalized signal
    5. keep only voiced segments (energy-based VAD)
    6. peak-normalize to ``TARGET_PEAK``
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from voice_auth.audio.quality_check import QualityReport, assess_quality
from voice_auth.config.settings import Settings
from voice_auth.utils.validators import ValidationError, validate_audio_path

logger = logging.getLogger(__name__)

TARGET_PEAK = 0.95


class AudioError(RuntimeError):
    """Raised when audio cannot be loaded or is fundamentally invalid."""


@dataclass
class ProcessedAudio:
    """Output of :func:`preprocess`.

    ``signal`` holds voiced speech only and is empty when ``quality.ok`` is
    False and no speech was found.
    """

    signal: np.ndarray
    sample_rate: int
    quality: QualityReport

    @property
    def ok(self) -> bool:
        return self.quality.ok


def load_audio_file(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 (frames[, channels]) and its sample rate."""
    try:
        p = validate_audio_path(path)
    except ValidationError as exc:
        raise AudioError(str(exc)) from exc
    try:
        audio, sr = sf.read(p, dtype="float32", always_2d=False)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioError(f"Could not decode audio file '{p.name}': {exc}") from exc
    return audio, int(sr)


def save_audio_file(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write mono float audio to a 16-bit PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    return p


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (frames,) or (frames, channels)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1, dtype=np.float32)
    raise AudioError(f"Unsupported audio array shape {audio.shape}.")


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr <= 0:
        raise AudioError(f"Invalid sample rate {orig_sr}.")
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_hq").astype(
        np.float32
    )


def normalize_peak(audio: np.ndarray, target: float = TARGET_PEAK) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-8:
        return audio
    return (audio * (target / peak)).astype(np.float32)


def keep_speech(audio: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    """Concatenate the voiced intervals found by the VAD."""
    if intervals.size == 0:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([audio[start:end] for start, end in intervals]).astype(np.float32)


def standardize(audio: np.ndarray, sample_rate: int, settings: Settings) -> np.ndarray:
    """Steps 1-3: mono, resample and remove DC. Raises :class:`AudioError`."""
    mono = to_mono(audio)
    if mono.size == 0:
        raise AudioError("Audio contains no samples.")
    if not np.all(np.isfinite(mono)):
        raise AudioError("Audio contains invalid (NaN/Inf) samples.")
    mono = resample(mono, sample_rate, settings.sample_rate)
    return (mono - np.mean(mono)).astype(np.float32)


def preprocess(audio: np.ndarray, sample_rate: int, settings: Settings) -> ProcessedAudio:
    """Run the full pipeline. Check ``result.ok`` before using ``result.signal``."""
    standardized = standardize(audio, sample_rate, settings)
    quality = assess_quality(standardized, settings.sample_rate, settings)
    speech = normalize_peak(keep_speech(standardized, quality.speech_intervals))
    logger.debug("Preprocessed audio: %s", quality.summary())
    return ProcessedAudio(signal=speech, sample_rate=settings.sample_rate, quality=quality)


def preprocess_file(path: str | Path, settings: Settings) -> ProcessedAudio:
    audio, sr = load_audio_file(path)
    return preprocess(audio, sr, settings)
