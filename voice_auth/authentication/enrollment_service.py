"""User enrollment (Module A business logic, independent of the GUI).

Anti-spoofing screening: when a ``model_manager`` is given and its
anti-spoofing check is READY, every enrollment sample must also pass that
check, so synthetic or converted speech cannot be enrolled. While the check
is NOT READY (or no model manager is given), enrollment is still permitted
but is recorded as unscreened (``quality["antispoof_screened"] = False``) with
a warning. The authentication engine refuses unscreened enrollments, so such
a user must re-enroll once screening is available. If the check is READY but
the model cannot be used, enrollment fails.
"""

from __future__ import annotations

import itertools
import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.audio.preprocessing import AudioError, ProcessedAudio, preprocess, save_audio_file, standardize
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseError, DatabaseManager
from voice_auth.features.mfcc_extractor import FeatureError
from voice_auth.models.speaker_verification import SpeakerEmbedder, cosine_similarity, l2_normalize
from voice_auth.utils.validators import ValidationError, validate_display_name, validate_user_id

logger = logging.getLogger(__name__)

UNSCREENED_WARNING = (
    "This enrollment was NOT screened by the anti-spoofing check, which is NOT READY. "
    "It cannot be used to authenticate: re-enroll once anti-spoofing is READY."
)


@dataclass
class EnrollmentResult:
    success: bool
    message: str
    user_id: str = ""
    valid_samples: int = 0
    consistency: float | None = None
    sample_reports: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    screened: bool = False  # True only if every accepted sample passed anti-spoofing
    template_consistency: dict[str, float | None] = field(default_factory=dict)  # extra methods (e.g. ECAPA)


class EnrollmentService:
    """Validates enrollment recordings and stores the speaker template."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: Settings,
        embedder: SpeakerEmbedder,
        raw_audio_dir: Path | None = None,
        model_manager: Any = None,
        template_embedders: Sequence[tuple[SpeakerEmbedder, float]] = (),
    ) -> None:
        self.db = db
        self.settings = settings
        self.embedder = embedder
        self.raw_audio_dir = raw_audio_dir
        self.model_manager = model_manager
        # Additional speaker methods (e.g. EXPERIMENTAL ECAPA-TDNN) with their thresholds: each accepted
        # sample must ALSO be embedded by every one of them (a failure rejects the sample), and their
        # templates are stored with the enrollment (speaker_templates) in the same transaction.
        self.template_embedders = list(template_embedders)

    def check_sample(self, audio: np.ndarray, sample_rate: int) -> ProcessedAudio:
        """Preprocess one recording so the GUI can show quality feedback."""
        return preprocess(audio, sample_rate, self.settings)

    def enroll(
        self,
        user_id: str,
        samples: Sequence[tuple[np.ndarray, int]],
        display_name: str = "",
        replace_existing: bool = False,
    ) -> EnrollmentResult:
        """Enroll ``user_id`` from ``(audio, sample_rate)`` recordings.

        The user is only created if at least ``settings.enrollment_samples``
        recordings pass the quality checks.
        """
        try:
            user_id = validate_user_id(user_id)
            display_name = validate_display_name(display_name)
        except ValidationError as exc:
            return EnrollmentResult(False, str(exc))

        existing = self.db.get_user(user_id)
        if existing and not replace_existing:
            return EnrollmentResult(False, f"User '{user_id}' already exists.", user_id)

        detector = None
        if self.model_manager is not None and self.model_manager.antispoof_status().ready:
            try:
                detector = self.model_manager.load_antispoof()
            except Exception as exc:  # READY but unusable: fail closed
                return EnrollmentResult(False, f"Anti-spoofing screening is unavailable: {exc}", user_id)

        embeddings: list[np.ndarray] = []
        extra_embeddings: list[list[np.ndarray]] = []  # per accepted sample, one per template embedder
        reports: list[dict[str, Any]] = []
        standardized_ok: list[np.ndarray] = []
        for index, (audio, sr) in enumerate(samples, start=1):
            try:
                processed = preprocess(audio, sr, self.settings)
                report = processed.quality.summary()
                if processed.ok and detector is not None:
                    spoof = detector.predict(processed.signal, processed.sample_rate, self.settings)
                    report["antispoof_score"] = round(float(spoof.score), 4)
                    if not spoof.passed:
                        report["ok"] = False
                        report["errors"] = [*report.get("errors", []),
                                            "Rejected by the anti-spoofing check (possible synthetic speech)."]
                if report["ok"]:
                    primary = self.embedder.embed(processed.signal, processed.sample_rate)
                    extra = [e.embed(processed.signal, processed.sample_rate) for e, _ in self.template_embedders]
                    embeddings.append(primary)  # appended together: the lists always stay aligned
                    extra_embeddings.append(extra)
                    if self.settings.store_raw_audio:
                        standardized_ok.append(standardize(audio, sr, self.settings))
            except (AudioError, FeatureError, ValueError) as exc:
                report = {"ok": False, "errors": [str(exc)], "warnings": []}
            report["sample"] = index
            reports.append(report)

        needed = self.settings.enrollment_samples
        if len(embeddings) < needed:
            return EnrollmentResult(
                False,
                f"Only {len(embeddings)} of {len(samples)} recordings passed the quality checks; "
                f"{needed} are required.",
                user_id,
                valid_samples=len(embeddings),
                sample_reports=reports,
            )

        template = l2_normalize(np.mean(embeddings, axis=0))
        consistency = _mean_pairwise_cosine(embeddings)
        screened = detector is not None
        warnings: list[str] = [] if screened else [UNSCREENED_WARNING]
        if consistency is not None and consistency < self.settings.speaker_threshold:
            warnings.append(
                f"Enrollment samples are not very consistent (similarity {consistency:.2f}). "
                "Consider re-recording in a quiet room with the same microphone."
            )
        extra_templates: list[tuple[str, np.ndarray, float | None]] = []
        template_consistency: dict[str, float | None] = {}
        for j, (extra_embedder, extra_threshold) in enumerate(self.template_embedders):
            vectors = [sample[j] for sample in extra_embeddings]
            extra_consistency = _mean_pairwise_cosine(vectors)
            extra_templates.append((extra_embedder.method, l2_normalize(np.mean(vectors, axis=0)), extra_consistency))
            template_consistency[extra_embedder.method] = extra_consistency
            if extra_consistency is not None and extra_consistency < extra_threshold:
                warnings.append(
                    f"Enrollment samples are not very consistent for {extra_embedder.method} (similarity "
                    f"{extra_consistency:.2f} < threshold {extra_threshold:g}). Consider re-recording.")

        created = False
        try:
            if existing is None:
                self.db.add_user(user_id, display_name)
                created = True
            self.db.save_enrollment(
                user_id,
                template,
                self.embedder.method,
                sample_count=len(embeddings),
                consistency=consistency,
                quality={"samples": reports, "antispoof_screened": screened,
                         "antispoof_model": detector.version if screened else None,
                         **({"speaker_templates": {m: {"consistency": c} for m, c in template_consistency.items()}}
                            if template_consistency else {})},
                **({"extra_templates": extra_templates} if extra_templates else {}),
            )
        except DatabaseError as exc:
            if created:
                self.db.delete_user(user_id)
            return EnrollmentResult(False, str(exc), user_id, sample_reports=reports)

        if standardized_ok and self.raw_audio_dir is not None:
            self._store_raw_audio(user_id, standardized_ok)

        logger.info("Enrolled user %s from %d samples (anti-spoof screened: %s)",
                    user_id, len(embeddings), screened)
        return EnrollmentResult(
            True,
            f"User '{user_id}' enrolled successfully from {len(embeddings)} recordings"
            + ("." if screened else " (UNSCREENED: cannot authenticate until re-enrolled)."),
            user_id,
            valid_samples=len(embeddings),
            consistency=consistency,
            sample_reports=reports,
            warnings=warnings,
            screened=screened,
            template_consistency=template_consistency,
        )

    def delete_user(self, user_id: str) -> bool:
        """Remove the user, their template, their logs and any stored audio."""
        deleted = self.db.delete_user(user_id)
        user_dir = self._user_audio_dir(user_id)
        if user_dir is not None and user_dir.exists():
            shutil.rmtree(user_dir)
        return deleted

    def _user_audio_dir(self, user_id: str) -> Path | None:
        if self.raw_audio_dir is None:
            return None
        base = self.raw_audio_dir.resolve()
        target = (base / user_id).resolve()
        # user_id is validated, but never follow a path outside the base dir.
        return target if target.parent == base else None

    def _store_raw_audio(self, user_id: str, recordings: list[np.ndarray]) -> None:
        user_dir = self._user_audio_dir(user_id)
        if user_dir is None:
            return
        if user_dir.exists():
            shutil.rmtree(user_dir)
        for i, audio in enumerate(recordings, start=1):
            save_audio_file(user_dir / f"enroll_{i}.wav", audio, self.settings.sample_rate)
        logger.info("Stored %d raw enrollment recordings (research mode)", len(recordings))


def _mean_pairwise_cosine(embeddings: list[np.ndarray]) -> float | None:
    if len(embeddings) < 2:
        return None
    sims = [cosine_similarity(a, b) for a, b in itertools.combinations(embeddings, 2)]
    return float(np.mean(sims))
