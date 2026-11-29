"""Speaker-verification DIAGNOSTIC (never an authentication decision).

Scores one recording against an enrolled user's stored template and reports
the cosine similarity and MATCH / NO MATCH at the configured speaker threshold,
so speaker verification can be demonstrated while the authentication engine
stops at the anti-spoofing readiness gate.

It reuses the application's components:

* audio: :func:`voice_auth.audio.preprocessing.preprocess` with the application
  settings, exactly as authentication (recordings failing the quality check
  are NOT SCORED);
* representation: the embedder that matches the template's method
  (:meth:`ModelManager.speaker_embedder_for`): ``mfcc_stats_v1``, or an
  experimental S2 version whose verified background statistics exist;
* score: :class:`SpeakerVerifier` (cosine similarity, ``score >= threshold``),
  which refuses a template made with another method.

Safety: the database is only read (user, enrollment); nothing is written (no
authentication log, no template, no setting); anti-spoofing is NOT run and
NOT bypassed; the result is not an ``AuthResult`` and authentication never
calls this module. Speaker readiness and threshold are reported, never changed.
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
from voice_auth.models.speaker_verification import MfccStatsEmbedder, SpeakerVerifier
from voice_auth.utils.validators import ValidationError, validate_user_id

logger = logging.getLogger(__name__)

MATCH, NO_MATCH, NOT_SCORED = "MATCH", "NO MATCH", "NOT SCORED"
SPEAKER_NOTE = ("Diagnostic only: speaker match score, NOT an authentication decision. Anti-spoofing is not "
                "checked here; nothing is logged or stored.")
SPEAKER_RULE = "MATCH if cosine similarity >= threshold, otherwise NO MATCH"


@dataclass(frozen=True)
class SpeakerDiagnosticResult:
    source: str
    user_id: str
    label: str                              # MATCH, NO MATCH or NOT SCORED
    error: str = ""
    score: float | None = None              # cosine similarity in [-1, 1]; higher = more similar
    threshold: float | None = None
    threshold_status: str = "UNCALIBRATED"
    method: str = ""                        # method used to score (= the template's method)
    active_method: str = MfccStatsEmbedder.method
    threshold_note: str = ""                # e.g. the threshold was not chosen for this method
    enrollment: dict[str, Any] = field(default_factory=dict)  # samples, consistency, screened, created
    readiness: str = ""
    ready: bool = False
    duration_s: float | None = None
    speech_s: float | None = None
    quality: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def scored(self) -> bool:
        return self.label in (MATCH, NO_MATCH) and self.score is not None and math.isfinite(self.score)

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "user_id": self.user_id, "label": self.label, "score": self.score,
                "threshold": self.threshold, "threshold_status": self.threshold_status,
                "threshold_note": self.threshold_note, "decision_rule": SPEAKER_RULE, "method": self.method,
                "active_method": self.active_method, "enrollment": self.enrollment,
                "formal_readiness": "READY" if self.ready else "NOT READY", "readiness_message": self.readiness,
                "duration_s": self.duration_s, "speech_s": self.speech_s, "quality": self.quality,
                "timings_ms": self.timings_ms, "error": self.error, "note": SPEAKER_NOTE}


def run_speaker_diagnostic(db: Any, models: Any, settings: Settings, user_id: str, audio: np.ndarray,
                           sample_rate: int, source: str = "recording",
                           clock=time.perf_counter) -> SpeakerDiagnosticResult:
    """Score one recording against ``user_id``'s template; never raises (errors become NOT SCORED)."""
    start = clock()
    timings: dict[str, float] = {}
    base: dict[str, Any] = {"source": source, "user_id": str(user_id),
                            "threshold": float(settings.speaker_threshold)}

    def not_scored(error: str) -> SpeakerDiagnosticResult:
        timings["total"] = 1000.0 * (clock() - start)
        return SpeakerDiagnosticResult(label=NOT_SCORED, error=error, timings_ms=timings, **base)

    try:
        status = models.speaker_status()
        base.update(readiness=status.message, ready=bool(status.ready),
                    threshold_status="calibrated" if status.ready and status.calibrated else "UNCALIBRATED")
        try:
            uid = validate_user_id(user_id)
        except ValidationError as exc:
            return not_scored(f"invalid user ID: {exc}")
        base["user_id"] = uid
        if db.get_user(uid) is None:
            return not_scored(f"user '{uid}' is not registered")
        enrollment = db.get_enrollment(uid)
        if enrollment is None:
            return not_scored(f"user '{uid}' has no enrollment")
        base["method"] = enrollment.embedding_method
        base["enrollment"] = {"samples": enrollment.sample_count, "consistency": enrollment.consistency,
                              "antispoof_screened": enrollment.quality.get("antispoof_screened") is True,
                              "created_at": enrollment.created_at, "dim": int(enrollment.embedding.size)}
        ecapa = bool(getattr(models, "ecapa_active", lambda: False)())
        template, template_method, threshold = enrollment.embedding, enrollment.embedding_method, \
            float(settings.speaker_threshold)
        t = clock()
        if ecapa:  # EXPERIMENTAL primary method: score the ECAPA template of the current enrollment
            threshold = float(models.speaker_threshold())
            try:
                active = models.ecapa_method()
                record = db.get_speaker_template(uid, active)
            except Exception as exc:
                return not_scored(f"ECAPA template unavailable: {exc}")
            validation = getattr(models, "ecapa_validation", None)
            invalid = validation()[1] if callable(validation) else "validation status unknown"
            base.update(active_method=active, threshold=threshold, method=active,
                        threshold_note=("ECAPA threshold validated on held-out speakers (docs/sv_scope.md)"
                                        if invalid is None else f"ECAPA threshold NOT VALIDATED: {invalid}"))
            if record is None:
                return not_scored(f"user '{uid}' has no {active} template (enrolled before ECAPA): re-enroll")
            base["enrollment"]["template_consistency"] = record.consistency
            template, template_method = record.embedding, record.method
            try:
                embedder = models.ecapa_embedder()
            except Exception as exc:
                return not_scored(f"ECAPA model unavailable: {exc}")
        else:
            active = models.speaker_embedder().method
            base["active_method"] = active
            if enrollment.embedding_method != active:
                base["threshold_note"] = (f"the threshold {settings.speaker_threshold:g} was set for {active}, not "
                                          f"for {enrollment.embedding_method}; its scores are on a different scale")
            try:
                embedder = models.speaker_embedder_for(enrollment.embedding_method)
            except ValueError as exc:  # BackgroundStatsError is a ValueError
                return not_scored(f"cannot score this template: {exc}")
        timings["model"] = 1000.0 * (clock() - t)

        t = clock()
        try:
            processed = preprocess(np.asarray(audio), int(sample_rate), settings)
        except AudioError as exc:
            return not_scored(f"invalid audio: {exc}")
        timings["preprocess"] = 1000.0 * (clock() - t)
        quality = processed.quality.summary()
        base.update(quality=quality, duration_s=quality["duration_s"], speech_s=quality["speech_s"])
        if not processed.ok:
            return not_scored("recording rejected by the quality check: " + "; ".join(processed.quality.errors))

        t = clock()
        verifier = SpeakerVerifier(embedder, threshold)
        try:
            result = verifier.verify(embedder.embed(processed.signal, processed.sample_rate),
                                     template, template_method)
        except ValueError as exc:  # method mismatch, size mismatch, zero vector, ECAPA worker error
            return not_scored(f"speaker comparison failed: {exc}")
        timings["score"] = 1000.0 * (clock() - t)
        if not math.isfinite(result.score):
            return not_scored("the speaker score is not finite")
        base["score"] = float(result.score)
        timings["total"] = 1000.0 * (clock() - start)
        return SpeakerDiagnosticResult(label=MATCH if result.passed else NO_MATCH, timings_ms=timings, **base)
    except Exception as exc:  # unexpected: report, never crash
        logger.warning("Speaker diagnostic not scored: %s", exc)
        return not_scored(f"{type(exc).__name__}: {exc}")
