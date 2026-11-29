"""LFCC-GMM anti-spoofing DIAGNOSTIC (experimental; never an authentication decision).

Runs the selected LFCC-GMM detector on one recording and reports the LLR and
the BONAFIDE / SPOOF label at the configured (UNCALIBRATED) LLR threshold, so
the model can be demonstrated while the formal readiness gate keeps
anti-spoofing NOT READY.

It reuses the application's components, not a second implementation:

* audio: :func:`voice_auth.audio.preprocessing.preprocess` (standardize to
  16 kHz mono, quality check, VAD, peak normalization) with the application
  settings, exactly as :class:`AuthenticationService` does; a recording that
  fails the quality check (too short, silent, clipped, noisy, ...) is rejected
  and NOT scored;
* model: :meth:`ModelManager.load_antispoof_diagnostic`, i.e.
  :class:`~voice_auth.models.gmm_antispoof.GmmAntiSpoofDetector` from the
  configured package, whose files are SHA-256 verified on every run;
* score: ``GmmAntiSpoofDetector.predict`` (mean frame LLR, bona fide - spoof).

Safety: nothing is written (no database row, no log entry, no audio, no
setting); the threshold is only read; the result type is not an
``AuthResult`` and no authentication code path accepts it. The detector is
never returned by :meth:`ModelManager.load_antispoof`, which still refuses
while the backend is NOT READY, so authentication keeps failing closed.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from voice_auth.audio.preprocessing import AudioError, preprocess
from voice_auth.config.settings import Settings
from voice_auth.models.gmm_antispoof import LFCC_GMM

logger = logging.getLogger(__name__)

BONAFIDE, SPOOF, NOT_SCORED = "BONAFIDE", "SPOOF", "NOT SCORED"
UNCALIBRATED, CALIBRATED = "UNCALIBRATED", "calibrated"
DIAGNOSTIC_NOTE = ("Diagnostic only: this is NOT an authentication decision and grants nothing. "
                   "Nothing is logged or stored.")
DECISION_RULE = "BONAFIDE if LLR >= threshold, otherwise SPOOF"


@dataclass(frozen=True)
class DiagnosticResult:
    """One diagnostic run. ``scored`` is True only when a finite LLR was produced."""

    source: str                          # e.g. a file name or "microphone recording"
    label: str                           # BONAFIDE, SPOOF or NOT SCORED
    error: str = ""                      # why it was not scored ("" when scored)
    llr: float | None = None
    threshold: float | None = None
    threshold_status: str = UNCALIBRATED
    model: str = ""                      # package version, e.g. heldout_A01-v20261119-173556
    readiness: str = ""                  # formal readiness message (stays NOT READY while uncalibrated)
    ready: bool = False
    n_frames: int = 0
    duration_s: float | None = None
    speech_s: float | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.label in (BONAFIDE, SPOOF) and self.llr is not None and math.isfinite(self.llr)

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "label": self.label, "llr": self.llr, "threshold": self.threshold,
                "threshold_status": self.threshold_status, "decision_rule": DECISION_RULE, "model": self.model,
                "formal_readiness": "READY" if self.ready else "NOT READY", "readiness_message": self.readiness,
                "n_frames": self.n_frames, "duration_s": self.duration_s, "speech_s": self.speech_s,
                "quality": self.quality, "timings_ms": self.timings_ms, "error": self.error,
                "note": DIAGNOSTIC_NOTE}


def run_diagnostic(models: Any, settings: Settings, audio: np.ndarray, sample_rate: int,
                   source: str = "recording", clock=time.perf_counter) -> DiagnosticResult:
    """Score one recording with the selected LFCC-GMM; never raises (errors become NOT SCORED)."""
    start = clock()
    timings: dict[str, float] = {}
    base: dict[str, Any] = {"source": source}
    try:
        status = models.antispoof_status()
        base.update(readiness=status.message, ready=bool(status.ready),
                    threshold_status=CALIBRATED if (status.ready and status.calibrated) else UNCALIBRATED)
        backend = models.backend
        if backend is None:
            return _not_scored(base, timings, start, clock,
                               f"anti-spoofing backend configuration is invalid: {models.backend_problem}")
        if backend.backend != LFCC_GMM:
            return _not_scored(base, timings, start, clock,
                               "the diagnostic is available only when the LFCC-GMM backend is selected "
                               "(artifacts/antispoof_backend.json)")
        base["threshold"] = float(backend.llr_threshold)

        t = clock()
        detector = models.load_antispoof_diagnostic()  # verifies the package; raises ModelNotReadyError
        timings["model"] = 1000.0 * (clock() - t)
        base["model"] = detector.version

        t = clock()
        try:
            processed = preprocess(np.asarray(audio), int(sample_rate), settings)
        except AudioError as exc:
            return _not_scored(base, timings, start, clock, f"invalid audio: {exc}")
        timings["preprocess"] = 1000.0 * (clock() - t)
        quality = processed.quality.summary()
        base.update(quality=quality, duration_s=quality["duration_s"], speech_s=quality["speech_s"])
        if not processed.ok:
            return _not_scored(base, timings, start, clock,
                               "recording rejected by the quality check: " + "; ".join(processed.quality.errors))

        t = clock()
        result = detector.predict(processed.signal, processed.sample_rate, settings)
        timings["score"] = 1000.0 * (clock() - t)
        llr, threshold = float(result.score), float(result.threshold)
        if not math.isfinite(llr) or not math.isfinite(threshold):
            return _not_scored(base, timings, start, clock, "the model produced a non-finite score")
        base.update(llr=llr, threshold=threshold, n_frames=int(result.n_windows))
        timings["total"] = 1000.0 * (clock() - start)
        return DiagnosticResult(label=BONAFIDE if llr >= threshold else SPOOF, timings_ms=timings, **base)
    except Exception as exc:  # missing/altered model files, unexpected errors: report, never crash
        logger.warning("Anti-spoofing diagnostic not scored: %s", exc)
        return _not_scored(base, timings, start, clock, f"{type(exc).__name__}: {exc}")


def _not_scored(base: dict[str, Any], timings: dict[str, float], start: float, clock, error: str) -> DiagnosticResult:
    timings["total"] = 1000.0 * (clock() - start)
    base = {k: v for k, v in base.items() if k not in ("llr", "n_frames")}
    return DiagnosticResult(label=NOT_SCORED, error=error, timings_ms=timings, **base)
