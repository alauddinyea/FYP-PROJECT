"""User authentication (Module E): the fail-closed decision engine.

Pipeline for one attempt::

    claimed user valid and enrolled -> both checks READY -> enrollment was
    anti-spoof screened -> preprocess + quality check -> anti-spoofing (CNN, or the selected LFCC-GMM)
    -> speaker verification against the stored template -> decision

With the EXPERIMENTAL ECAPA-TDNN method selected (``artifacts/speaker_ecapa.json``), the
speaker check runs only for audio the anti-spoofing check accepted, and compares an ECAPA
embedding with the ECAPA template of the user's current enrollment (``speaker_templates``) at
the ECAPA threshold from that file; a user without such a template is denied (re-enroll).

Access is granted only if both checks ran on the attempt and both passed.
Every other outcome (a check NOT READY, an unknown user, an unscreened
enrollment, poor audio, a non-finite score, any error) is a denial; there is
no fallback or default model. Thresholds are read from the settings and
never changed here. Every attempt is written to ``auth_logs`` (scores,
thresholds, decision, reason, processing time; never audio or embeddings),
and access is never granted unless its log entry was written.

``processing_ms`` runs from receiving the audio to the decision (recording
time is excluded); per-stage times are returned in :class:`AuthResult`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from voice_auth.audio.preprocessing import preprocess
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import AuthLogEntry, DatabaseManager
from voice_auth.models.speaker_verification import SpeakerEmbedder, SpeakerVerifier
from voice_auth.utils.validators import ValidationError, validate_user_id

logger = logging.getLogger(__name__)

GRANTED = "ACCESS GRANTED"
DENIED_SPOOF = "ACCESS DENIED: SPOOF SUSPECTED"
DENIED_VOICE = "ACCESS DENIED: VOICE MISMATCH"
FAILED = "AUTHENTICATION FAILED"
# Logged instead of a claimed user ID that fails validation.
INVALID_USER = "<invalid>"
# The only message shown to the person authenticating: it does not reveal
# whether the user exists, which check failed or whether the system is ready.
DENIED_MESSAGE = "Access denied."
GRANTED_MESSAGE = "Access granted."
# Enrollment quality key set by EnrollmentService when samples were screened.
SCREENED_KEY = "antispoof_screened"


@dataclass(frozen=True)
class AuthResult:
    decision: str
    reason: str                       # detailed; for the log and developers only
    claimed_user_id: str
    antispoof_score: float | None = None
    antispoof_threshold: float | None = None
    antispoof_passed: bool | None = None
    speaker_score: float | None = None
    speaker_threshold: float | None = None
    speaker_passed: bool | None = None
    processing_ms: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)
    log_id: int | None = None

    @property
    def granted(self) -> bool:
        return self.decision == GRANTED

    @property
    def message(self) -> str:
        return GRANTED_MESSAGE if self.granted else DENIED_MESSAGE


class _Denied(Exception):
    """Ends an attempt early with a decision and a reason."""

    def __init__(self, reason: str, decision: str = FAILED) -> None:
        super().__init__(reason)
        self.decision = decision
        self.reason = reason


class AuthenticationService:
    """Combines anti-spoofing and speaker verification into one decision.

    ``model_manager`` provides ``antispoof_status()``, ``speaker_status()``,
    ``load_antispoof()`` and ``speaker_embedder()`` (a
    :class:`~voice_auth.models.model_manager.ModelManager` in the application).
    """

    def __init__(self, db: DatabaseManager, settings: Settings, model_manager: Any,
                 embedder: SpeakerEmbedder | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.db = db
        self.settings = settings
        self.models = model_manager
        self.embedder = embedder if embedder is not None else model_manager.speaker_embedder()
        self.clock = clock

    def warm_up(self) -> bool:
        """Load the anti-spoofing model ahead of the first attempt if it is READY."""
        if not self.models.antispoof_status().ready:
            return False
        self.models.load_antispoof()
        return True

    def authenticate(self, user_id: str, audio: np.ndarray, sample_rate: int) -> AuthResult:
        start = self.clock()
        state: dict[str, Any] = {"claimed_user_id": INVALID_USER}
        timings: dict[str, float] = {}
        try:
            decision, reason = self._decide(user_id, audio, sample_rate, state, timings)
        except _Denied as denied:
            decision, reason = denied.decision, denied.reason
        except Exception as exc:  # fail closed on anything unexpected
            logger.exception("Authentication error")
            decision, reason = FAILED, f"internal error: {type(exc).__name__}: {exc}"
        processing_ms = 1000.0 * (self.clock() - start)
        timings["total"] = processing_ms
        if decision == GRANTED and not (state.get("antispoof_passed") is True
                                        and state.get("speaker_passed") is True):
            decision, reason = FAILED, "internal error: grant without two passed checks"  # defensive

        log_id = None
        log_start = self.clock()
        try:
            log_id = self.db.log_authentication(AuthLogEntry(
                decision=decision, reason=reason, processing_ms=round(processing_ms, 3), **state))
        except Exception as exc:
            logger.exception("Could not write the authentication log")
            if decision == GRANTED:
                decision, reason = FAILED, f"access not granted: the attempt could not be logged ({exc})"
        timings["log"] = 1000.0 * (self.clock() - log_start)
        logger.info("Authentication for %s: %s (%s)", state["claimed_user_id"], decision, reason)
        return AuthResult(decision=decision, reason=reason, processing_ms=processing_ms,
                          timings_ms=timings, log_id=log_id, **state)

    def _decide(self, user_id: str, audio: np.ndarray, sample_rate: int, state: dict[str, Any],
                timings: dict[str, float]) -> tuple[str, str]:
        try:
            user_id = validate_user_id(user_id)
        except ValidationError as exc:
            raise _Denied(f"invalid user ID: {exc}") from None
        state["claimed_user_id"] = user_id
        if self.db.get_user(user_id) is None:
            raise _Denied("unknown user")
        enrollment = self.db.get_enrollment(user_id)
        if enrollment is None:
            raise _Denied("user has no enrollment")

        # Readiness comes first: nothing below may run, or grant, while a check is NOT READY.
        antispoof_status, speaker_status = self.models.antispoof_status(), self.models.speaker_status()
        if not antispoof_status.ready:
            raise _Denied(f"anti-spoofing NOT READY: {antispoof_status.message}")
        if not speaker_status.ready:
            raise _Denied(f"speaker verification NOT READY: {speaker_status.message}")
        if enrollment.quality.get(SCREENED_KEY) is not True:
            raise _Denied("enrollment was not anti-spoof screened; the user must re-enroll")

        t = self.clock()
        processed = preprocess(audio, sample_rate, self.settings)
        timings["preprocess"] = 1000.0 * (self.clock() - t)
        if not processed.ok:
            raise _Denied("poor audio quality: " + "; ".join(processed.quality.errors))

        t = self.clock()
        # The active detector applies its own threshold: the CNN uses settings.antispoof_threshold
        # (as before), the LFCC-GMM its configured LLR threshold. The decision is still made here.
        spoof = self.models.load_antispoof().predict(processed.signal, processed.sample_rate, self.settings)
        score, threshold = float(spoof.score), float(spoof.threshold)
        timings["antispoof"] = 1000.0 * (self.clock() - t)
        if not math.isfinite(score):
            raise _Denied("anti-spoofing score is not finite")
        if not math.isfinite(threshold):
            raise _Denied("anti-spoofing threshold is not finite")
        state.update(antispoof_score=score, antispoof_threshold=threshold, antispoof_passed=score >= threshold)

        if _ecapa_selected(self.models):
            return self._decide_ecapa(user_id, processed, state, timings, score, threshold)

        t = self.clock()
        verifier = SpeakerVerifier(self.embedder, self.settings.speaker_threshold)
        try:
            result = verifier.verify(self.embedder.embed(processed.signal, processed.sample_rate),
                                     enrollment.embedding, enrollment.embedding_method)
        except ValueError as exc:  # method mismatch or unusable vectors
            raise _Denied(f"speaker verification failed: {exc}") from None
        timings["speaker"] = 1000.0 * (self.clock() - t)
        if not math.isfinite(result.score):
            raise _Denied("speaker score is not finite")
        state.update(speaker_score=float(result.score), speaker_threshold=self.settings.speaker_threshold,
                     speaker_passed=result.score >= self.settings.speaker_threshold)

        if state["antispoof_passed"] is True and state["speaker_passed"] is True:
            return GRANTED, "both checks passed"
        if not state["antispoof_passed"]:
            return DENIED_SPOOF, f"anti-spoofing score {score:.4f} < threshold {threshold}"
        return DENIED_VOICE, f"speaker score {result.score:.4f} < threshold {self.settings.speaker_threshold}"

    def _decide_ecapa(self, user_id: str, processed: Any, state: dict[str, Any], timings: dict[str, float],
                      spoof_score: float, spoof_threshold: float) -> tuple[str, str]:
        """EXPERIMENTAL ECAPA-TDNN speaker check, run only for bona fide audio (anti-spoofing first)."""
        if state["antispoof_passed"] is not True:
            return DENIED_SPOOF, (f"anti-spoofing score {spoof_score:.4f} < threshold {spoof_threshold}; "
                                  "speaker check not run")
        speaker_threshold = float(self.models.speaker_threshold())
        if not math.isfinite(speaker_threshold):
            raise _Denied("speaker threshold is not finite")
        t = self.clock()
        try:
            method = self.models.ecapa_method()
            template = self.db.get_speaker_template(user_id, method)
        except Exception as exc:  # not configured, corrupt template: deny
            raise _Denied(f"ECAPA template unavailable: {exc}") from None
        if template is None:
            raise _Denied(f"no {method} template for the current enrollment; the user must re-enroll")
        try:
            embedder = self.models.ecapa_embedder()
            result = SpeakerVerifier(embedder, speaker_threshold).verify(
                embedder.embed(processed.signal, processed.sample_rate), template.embedding, template.method)
        except Exception as exc:  # worker/model failure, method or size mismatch: deny, never accept
            raise _Denied(f"ECAPA speaker verification failed: {exc}") from None
        timings["speaker"] = 1000.0 * (self.clock() - t)
        if not math.isfinite(result.score):
            raise _Denied("speaker score is not finite")
        state.update(speaker_score=float(result.score), speaker_threshold=speaker_threshold,
                     speaker_passed=result.score >= speaker_threshold)
        if state["speaker_passed"] is True:
            return GRANTED, f"both checks passed (speaker method {method})"
        return DENIED_VOICE, f"ECAPA speaker score {result.score:.4f} < threshold {speaker_threshold}"


def _ecapa_selected(models: Any) -> bool:
    """True when the model manager selects the experimental ECAPA method (older managers: False)."""
    active = getattr(models, "ecapa_active", None)
    return bool(active()) if callable(active) else False
