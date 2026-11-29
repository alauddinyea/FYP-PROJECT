"""Recording-quality assessment.

All checks operate on mono float audio in [-1, 1] at the target sample rate,
before peak normalization (so that level and clipping are measured as
recorded). Voice activity is detected with an energy-based detector
(``librosa.effects.split``), which is simple and robust for quiet rooms but
is NOT a trained VAD; very noisy rooms will degrade it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import librosa
import numpy as np

from voice_auth.config.settings import Settings

CLIP_LEVEL = 0.99
# Gaussian white noise has a power-spectrum flatness of about 0.56, voiced
# speech is typically well below 0.2. Above this value the "speech" is most
# likely broadband noise. Heuristic, documented in docs/limitations.md.
MAX_SPECTRAL_FLATNESS = 0.45
_MIN_FRAMES = 20
_EPS = 1e-12


@dataclass
class QualityReport:
    """Result of :func:`assess_quality`. ``ok`` is False if any error exists."""

    duration_s: float
    speech_s: float
    level_dbfs: float
    peak: float
    clipping_ratio: float
    snr_db: float | None
    spectral_flatness: float | None
    speech_intervals: np.ndarray = field(repr=False)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> dict[str, Any]:
        """Scalar metrics only (safe to log / store; contains no audio)."""
        return {
            "duration_s": round(self.duration_s, 3),
            "speech_s": round(self.speech_s, 3),
            "level_dbfs": round(self.level_dbfs, 1),
            "peak": round(self.peak, 3),
            "clipping_ratio": round(self.clipping_ratio, 4),
            "snr_db": None if self.snr_db is None else round(self.snr_db, 1),
            "spectral_flatness": None if self.spectral_flatness is None else round(self.spectral_flatness, 3),
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def detect_speech_intervals(audio: np.ndarray, settings: Settings) -> np.ndarray:
    """Return an ``(n, 2)`` array of [start, end) sample indices of speech."""
    if audio.size < settings.n_fft or float(np.max(np.abs(audio))) < _EPS:
        return np.empty((0, 2), dtype=int)
    return librosa.effects.split(
        audio, top_db=settings.vad_top_db, frame_length=settings.n_fft, hop_length=settings.hop_length
    )


def _frame_power(audio: np.ndarray, settings: Settings) -> np.ndarray:
    rms = librosa.feature.rms(
        y=audio, frame_length=settings.n_fft, hop_length=settings.hop_length, center=True
    )[0]
    return rms.astype(np.float64) ** 2


def estimate_snr_db(audio: np.ndarray, settings: Settings) -> float | None:
    """Estimate SNR from the distribution of frame energies.

    The noise floor is the 10th-percentile frame power and the speech level
    the 90th percentile. This does not depend on the VAD, which fails exactly
    when noise is loud (everything looks like speech). It underestimates SNR
    for recordings with no pauses at all, which errs on the side of rejection.
    Returns ``None`` if the recording has too few frames.
    """
    power = _frame_power(audio, settings)
    if power.size < _MIN_FRAMES:
        return None
    noise = float(np.percentile(power, 10))
    speech = float(np.percentile(power, 90))
    snr = 10.0 * np.log10(max(speech - noise, _EPS) / (noise + _EPS))
    return float(min(snr, 99.0))


def mean_spectral_flatness(audio: np.ndarray, intervals: np.ndarray, settings: Settings) -> float | None:
    if intervals.size == 0:
        return None
    speech = np.concatenate([audio[s:e] for s, e in intervals])
    if speech.size < settings.n_fft:
        return None
    flatness = librosa.feature.spectral_flatness(
        y=speech, n_fft=settings.n_fft, hop_length=settings.hop_length
    )[0]
    return float(np.mean(flatness))


def assess_quality(audio: np.ndarray, sample_rate: int, settings: Settings) -> QualityReport:
    """Measure level, clipping, speech duration and noise; flag problems."""
    duration = audio.size / sample_rate
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0
    level_dbfs = 20.0 * np.log10(rms + _EPS)
    clipping_ratio = float(np.mean(np.abs(audio) >= CLIP_LEVEL)) if audio.size else 0.0

    intervals = detect_speech_intervals(audio, settings)
    speech_s = float(np.sum(intervals[:, 1] - intervals[:, 0])) / sample_rate if intervals.size else 0.0
    snr_db = estimate_snr_db(audio, settings) if intervals.size else None
    flatness = mean_spectral_flatness(audio, intervals, settings)

    report = QualityReport(
        duration_s=duration,
        speech_s=speech_s,
        level_dbfs=float(level_dbfs),
        peak=peak,
        clipping_ratio=clipping_ratio,
        snr_db=snr_db,
        spectral_flatness=flatness,
        speech_intervals=intervals,
    )

    if duration > settings.max_duration_seconds:
        report.errors.append(
            f"Recording is too long ({duration:.1f} s > {settings.max_duration_seconds:.0f} s)."
        )
    if level_dbfs < settings.min_level_dbfs or speech_s == 0.0:
        report.errors.append("Recording is silent or too quiet. Speak closer to the microphone.")
    elif speech_s < settings.min_speech_seconds:
        report.errors.append(
            f"Too little speech detected ({speech_s:.1f} s < {settings.min_speech_seconds:.1f} s)."
        )
    if clipping_ratio > settings.max_clipping_ratio:
        report.errors.append(
            f"Audio is clipping ({clipping_ratio:.1%} of samples). Lower the input volume."
        )
    if snr_db is None:
        if speech_s > 0:
            report.warnings.append("Background noise could not be estimated (recording too short).")
    elif snr_db < settings.min_snr_db:
        report.errors.append(
            f"Too much background noise (estimated SNR {snr_db:.1f} dB < {settings.min_snr_db:.0f} dB)."
        )
    if flatness is not None and flatness > MAX_SPECTRAL_FLATNESS:
        report.errors.append("No speech-like signal detected (audio resembles broadband noise).")
    return report
