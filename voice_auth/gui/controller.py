"""GUI controller: connects the desktop window to the existing services.

It contains no Tkinter code and no business logic of its own, so it can be
tested without a display. Every decision comes from
:class:`~voice_auth.authentication.authentication_service.AuthenticationService`
and every enrollment from
:class:`~voice_auth.authentication.enrollment_service.EnrollmentService`;
thresholds and readiness rules are read, never changed.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.audio.preprocessing import load_audio_file
from voice_auth.authentication.authentication_service import AuthenticationService, AuthResult
from voice_auth.authentication.enrollment_service import EnrollmentResult, EnrollmentService
from voice_auth.config.settings import Settings, app_home, default_artifacts_dir, default_db_path
from voice_auth.database.db_manager import DatabaseManager, UserRecord
from voice_auth.models.a01_readiness import SCOPE_STATEMENT
from voice_auth.models.antispoof_diagnostic import NOT_SCORED, DiagnosticResult, run_diagnostic
from voice_auth.models.model_manager import ModelManager
from voice_auth.models.speaker_diagnostic import NOT_SCORED as SPEAKER_NOT_SCORED
from voice_auth.models.speaker_diagnostic import SpeakerDiagnosticResult, run_speaker_diagnostic
from voice_auth.models.speaker_verification import MfccStatsEmbedder
from voice_auth.utils.validators import validate_audio_path

logger = logging.getLogger(__name__)

TRACE_LABEL = "DIAGNOSTIC ONLY — NOT USED FOR AUTHENTICATION"
# The engine's reason prefix for an attempt denied because anti-spoofing is NOT READY.
ANTISPOOF_NOT_READY = "anti-spoofing NOT READY"


EXPERIMENTS = Path(__file__).resolve().parents[2] / "artifacts" / "experiments"
EVIDENCE_NOTE = "validation run on file; readiness is decided only by the registry"


def _verified_json(run: Path, name: str) -> dict[str, Any] | None:
    """``run/name`` as JSON if its SHA-256 matches the run's OUTPUT_SHA256.txt, else None."""
    import hashlib
    import json

    try:
        listed = dict(reversed(line.split("  ", 1)) for line in
                      (run / "OUTPUT_SHA256.txt").read_text(encoding="utf-8").splitlines() if line.strip())
        data = (run / name).read_bytes()
        if listed.get(name) != hashlib.sha256(data).hexdigest():
            return None
        return json.loads(data)
    except (OSError, ValueError):
        return None


def validation_evidence(base: Path = EXPERIMENTS) -> dict[str, tuple[str, ...]]:
    """One-line summaries of the newest verified A01 and ECAPA validation runs (display only)."""
    out: dict[str, tuple[str, ...]] = {"antispoof": (), "speaker": ()}
    runs = sorted((base / "a01_scope").glob("step3_ind_spoof_*")) if (base / "a01_scope").is_dir() else []
    m = _verified_json(runs[-1], "metrics.json") if runs else None
    if m:
        c = m.get("criteria", {})
        out["antispoof"] = (f"Independent A01 test at LLR {m['threshold']:g}: EER {c['D2']['value']:.2%}, "
                            f"FAR {c['D3']['value']:.2%} ({'pass' if m.get('dataset_a01_ready') else 'fail'}; "
                            f"{EVIDENCE_NOTE})",)
    sv = base / "sv_ecapa"
    runs = ([r for pattern in ("librispeech_heldout_*", "librispeech_train100_heldout*_*") for r in sv.glob(pattern)
             if r.is_dir()] if sv.is_dir() else [])
    runs.sort(key=lambda r: r.name.rsplit("_", 1)[-1])  # newest decisive validation (timestamp suffix) last
    m = _verified_json(runs[-1], "metrics.json") if runs else None
    if m:
        x = m["metrics"]
        out["speaker"] = (f"Held-out test ({x['n_speakers']} speakers) at {m['threshold']:g}: FAR {x['far']:.2%}, FRR {x['frr']:.1%} "
                          f"({'pass' if m.get('passed') else 'FAIL: ' + ', '.join(k for k, v in m['criteria'].items() if not v['pass'])}"
                          f"; {EVIDENCE_NOTE})",)
    return out


@dataclass(frozen=True)
class PipelineTrace:
    """What each check says about the denied attempt's recording. DIAGNOSTIC ONLY.

    Produced only AFTER the authentication decision was made and logged, and only when that
    decision was a denial because anti-spoofing is NOT READY. It reuses the two existing
    diagnostics (which write nothing) and is never passed to, or read by, any authentication
    code: it cannot grant access or change the decision.
    """

    antispoof: DiagnosticResult
    speaker: SpeakerDiagnosticResult
    label: str = TRACE_LABEL


def trace_applies(result: AuthResult) -> bool:
    """True for a denial caused by anti-spoofing being NOT READY (the only case the trace is run for)."""
    return not result.granted and result.reason.startswith(ANTISPOOF_NOT_READY)


@dataclass(frozen=True)
class CheckStatus:
    """One row of the status screen."""

    title: str
    ready: bool
    threshold: float | None
    message: str
    threshold_text: str = ""  # how to show the threshold, e.g. "LLR 0 (UNCALIBRATED)"; "" = str(threshold)
    backend: str = ""         # non-default anti-spoofing backend label; "" for the CNN and other checks
    levels: tuple[str, ...] = ()  # validation levels / scope lines for the dashboard (display only)


class AppController:
    """Builds the services exactly as ``app.py`` does and exposes them to the GUI."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = Path(home) if home is not None else app_home()
        db_path = self.home / "data" / "voice_auth.db" if home is not None else default_db_path()
        artifacts = self.home / "artifacts" if home is not None else default_artifacts_dir()
        self.db = DatabaseManager(db_path)
        self.db.initialize()
        self.settings: Settings = self.db.load_settings()
        self.models = ModelManager(self.db, artifacts, self.settings)
        self.models.ecapa_log_path = self.home / "logs" / "ecapa_worker.log"
        if self.models.ecapa_active():  # experimental ECAPA selected: optional additive table
            self.db.ensure_speaker_templates_table()
        self.enrollment = EnrollmentService(
            self.db, self.settings, MfccStatsEmbedder(self.settings),
            raw_audio_dir=self.home / "data" / "raw_audio", model_manager=self.models,
            template_embedders=self.models.speaker_template_embedders())
        self.auth = AuthenticationService(self.db, self.settings, self.models)

    def warm_up_speaker_async(self) -> None:
        """Start the ECAPA worker in the background so the GUI never waits for the model load."""
        if not self.models.ecapa_active():
            return

        def target() -> None:
            try:
                self.models.warm_up_speaker()
            except Exception as exc:  # reported in the status; attempts fail closed
                logger.warning("ECAPA warm-up failed: %s", exc)

        threading.Thread(target=target, daemon=True).start()

    def close(self) -> None:
        self.models.close()

    # ------------------------------------------------------------- status
    def status(self) -> list[CheckStatus]:
        anti, speaker = self.models.antispoof_status(), self.models.speaker_status()
        shown = self.models.antispoof_display(anti)
        backend = "" if shown.backend == "cnn" else shown.label  # the default CNN display is unchanged
        evidence = validation_evidence()
        anti_levels: tuple[str, ...] = ()
        if shown.backend == "lfcc_gmm":
            a01 = anti.metrics.get("a01_readiness") if isinstance(anti.metrics, dict) else None
            anti_levels = (SCOPE_STATEMENT,) + (
                (f"Dataset A01: {'READY' if a01['dataset_ready'] else 'NOT READY'}",
                 f"Operational (microphone): {'READY' if a01['operational_ready'] else 'NOT READY'}")
                if a01 else ("Dataset A01: not registered", "Operational (microphone): not registered")
            ) + evidence["antispoof"]
        speaker_levels = evidence["speaker"] if self.models.ecapa_active() else ()
        return [
            CheckStatus("Anti-spoofing", anti.ready, shown.threshold, anti.message, shown.threshold_text, backend,
                        anti_levels),
            CheckStatus("Speaker verification", speaker.ready, self.models.speaker_threshold(), speaker.message,
                        self.models.speaker_threshold_text(),
                        "ECAPA-TDNN" if self.models.ecapa_active() else "", speaker_levels),
        ]

    def antispoof_display(self):
        """Backend label, score name and threshold text of the active anti-spoofing backend."""
        return self.models.antispoof_display()

    # -------------------------------------------------------------- audio
    @staticmethod
    def load_file(path: str | Path) -> tuple[np.ndarray, int]:
        """Validate and load an audio file (raises on a bad path or format)."""
        return load_audio_file(validate_audio_path(path))

    def check_sample(self, audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
        """Quality report for one recording (nothing is stored)."""
        return self.enrollment.check_sample(audio, sample_rate).quality.summary()

    # ------------------------------------------------ anti-spoof diagnostic
    def antispoof_diagnostic(self, audio: np.ndarray, sample_rate: int,
                             source: str = "recording") -> DiagnosticResult:
        """LFCC-GMM diagnostic on one recording: LLR + label; NOT an authentication (nothing stored)."""
        return run_diagnostic(self.models, self.settings, audio, sample_rate, source)

    def load_diagnostic_file(self, path: str | Path) -> tuple[np.ndarray, int]:
        """:meth:`load_file`, but files of the ASVspoof evaluation partition are refused unread."""
        from voice_auth.training.train_gmm_baseline import is_eval_path

        if is_eval_path(path):
            raise ValueError("Refused: files of the ASVspoof evaluation partition are not used.")
        return self.load_file(path)

    # --------------------------------------------------- speaker diagnostic
    def enrolled_user_ids(self) -> list[str]:
        return [u.user_id for u in self.db.list_users() if u.enrolled]

    def speaker_diagnostic(self, user_id: str, audio: np.ndarray, sample_rate: int,
                           source: str = "recording") -> SpeakerDiagnosticResult:
        """Cosine score against ``user_id``'s template: NOT an authentication (nothing stored)."""
        return run_speaker_diagnostic(self.db, self.models, self.settings, user_id, audio, sample_rate, source)

    def speaker_diagnostic_file(self, user_id: str, path: str | Path) -> SpeakerDiagnosticResult:
        name = Path(str(path)).name
        try:
            audio, sr = self.load_diagnostic_file(path)
        except Exception as exc:  # eval partition, bad path, unsupported format, unreadable file
            return SpeakerDiagnosticResult(source=name, user_id=str(user_id), label=SPEAKER_NOT_SCORED,
                                           error=f"invalid audio file: {exc}",
                                           threshold=float(self.models.speaker_threshold()))
        return self.speaker_diagnostic(user_id, audio, sr, name)

    def antispoof_diagnostic_file(self, path: str | Path) -> DiagnosticResult:
        """Same as :meth:`antispoof_diagnostic`, for an audio file (never raises)."""
        name = Path(str(path)).name
        try:
            audio, sr = self.load_diagnostic_file(path)
        except Exception as exc:  # eval partition, bad path, unsupported format, unreadable file
            return DiagnosticResult(source=name, label=NOT_SCORED, error=f"invalid audio file: {exc}")
        return self.antispoof_diagnostic(audio, sr, name)

    # --------------------------------------------------------- operations
    def enroll(self, user_id: str, display_name: str, samples: Sequence[tuple[np.ndarray, int]],
               replace_existing: bool = False) -> EnrollmentResult:
        return self.enrollment.enroll(user_id, list(samples), display_name=display_name,
                                      replace_existing=replace_existing)

    def authenticate(self, user_id: str, audio: np.ndarray, sample_rate: int) -> AuthResult:
        return self.auth.authenticate(user_id, audio, sample_rate)

    def pipeline_trace(self, user_id: str, audio: np.ndarray, sample_rate: int) -> PipelineTrace:
        """Both diagnostics on one recording (never raises; nothing written). NOT an authentication."""
        source = "authentication sample"
        return PipelineTrace(self.antispoof_diagnostic(audio, sample_rate, source),
                             self.speaker_diagnostic(user_id, audio, sample_rate, source))

    def authenticate_with_trace(self, user_id: str, audio: np.ndarray,
                                sample_rate: int) -> tuple[AuthResult, PipelineTrace | None]:
        """Authenticate (decision made and logged first), then, ONLY for a denial because
        anti-spoofing is NOT READY, add the diagnostic trace of the same recording.

        The returned AuthResult is the engine's own object, unchanged; the trace is separate.
        A failure of the trace never affects the decision (it is then simply omitted).
        """
        result = self.authenticate(user_id, audio, sample_rate)
        if not trace_applies(result):
            return result, None
        try:
            return result, self.pipeline_trace(user_id, audio, sample_rate)
        except Exception:  # the diagnostics never raise; this is defensive only
            logger.exception("Diagnostic trace failed (the authentication decision is unaffected)")
            return result, None

    def users(self) -> list[UserRecord]:
        return self.db.list_users()

    def auth_logs(self, user_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.db.get_auth_logs(user_id=user_id or None, limit=limit)

    def delete_user(self, user_id: str) -> bool:
        return self.enrollment.delete_user(user_id)
