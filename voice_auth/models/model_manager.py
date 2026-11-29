"""Model registry and readiness checks.

The database ``models`` table records which model version is active; the
artifacts directory holds the files. :meth:`ModelManager.antispoof_status`
checks readiness *without* importing TensorFlow (fast, for the dashboard);
:meth:`ModelManager.load_antispoof` loads it or raises
:class:`ModelNotReadyError`. Nothing here ever substitutes a default or
dummy model.

Fail-closed readiness: anti-spoofing is READY only for a valid trained model
whose configured threshold was calibrated on the dev partition with the live
(sliding-window) scoring path, and which has a full eval-partition record at
that threshold with an EER no higher than ``MAX_ANTISPOOF_EVAL_EER``. Speaker
verification is READY only if the configured threshold was *calibrated*
(a ``speaker_threshold`` record, written by ``evaluate_speaker --register
--apply-threshold`` on dev data, whose threshold equals the configured one)
**and** it was then evaluated at that threshold on *other* data (a
``speaker_baseline`` record with trials and a different source). The default
threshold has no calibration record, so it can never be READY. Training or
dev results alone never suffice.

Backend selection: an optional ``artifacts/antispoof_backend.json`` can select
the experimental LFCC-GMM detector (:mod:`voice_auth.models.gmm_antispoof`)
instead of the CNN. The same strict policy applies: verified files plus a
registered dev calibration and evaluation at the configured LLR threshold.
An invalid selection file makes anti-spoofing NOT READY (no CNN fallback).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.models.antispoof_model import (
    MODEL_NAME as ANTISPOOF_NAME,
    AntiSpoofDetector,
    ModelNotReadyError,
    check_model_dir,
    read_config,
)
from voice_auth.models.gmm_antispoof import (
    CNN,
    GMM_MODEL_NAME,
    LFCC_GMM,
    BackendConfig,
    BackendConfigError,
    GmmAntiSpoofDetector,
    check_gmm_dir,
    gmm_readiness_problem,
    load_backend_config,
    read_gmm_config,
)
from voice_auth.models.a01_readiness import (
    SCOPE_STATEMENT,
    SV_RECORD_NAME,
    a01_readiness,
    is_a01_record,
    sv_validation_problem,
)
from voice_auth.models.ecapa_speaker import (
    THRESHOLD_STATUS as ECAPA_THRESHOLD_STATUS,
    EcapaEmbedder,
    EcapaWorker,
    load_ecapa_config,
    package_problem as ecapa_package_problem,
)
from voice_auth.models.speaker_verification import (
    S2_DIR,
    BackgroundStats,
    MfccStatsEmbedder,
    SpeakerEmbedder,
    StandardizedMfccStatsEmbedder,
    s2_version,
)

logger = logging.getLogger(__name__)

# Registry name of speaker-verification *evaluation* records (name kept for existing databases).
SPEAKER_CALIBRATION_NAME = "speaker_baseline"
# Registry name of the dev calibration that set the current speaker_threshold.
SPEAKER_THRESHOLD_NAME = "speaker_threshold"
SPEAKER_CALIBRATE_CMD = ("python -m voice_auth.training.evaluate_speaker --asv-protocol dev "
                         "--register --apply-threshold")
SPEAKER_EVALUATE_CMD = ("python -m voice_auth.training.evaluate_speaker --partition train "
                        "--register (held-out speakers, at the calibrated threshold)")
# Thresholds are stored rounded to 4 decimals; anything closer counts as equal.
THRESHOLD_TOLERANCE = 1e-6
# Registry key of the dev calibration written by evaluate_antispoof --apply-threshold.
CALIBRATION_KEY = "calibration"
# Highest full-eval EER (inclusive) at which the anti-spoofing check may be used.
# A provisional project acceptance criterion fixed before any eval result was
# seen (docs/training.md), not a universal standard; never adjust it to fit a result.
MAX_ANTISPOOF_EVAL_EER = 0.15
CALIBRATE_CMD = "python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold"
EVALUATE_CMD = "python -m voice_auth.training.evaluate_antispoof --partition eval"


@dataclass(frozen=True)
class ModelStatus:
    name: str
    ready: bool
    message: str
    version: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    calibrated: bool = False


@dataclass(frozen=True)
class AntiSpoofDisplay:
    """How the active anti-spoofing backend's score and threshold should be shown."""

    backend: str              # "cnn", "lfcc_gmm" or "invalid"
    label: str                # e.g. "LFCC-GMM heldout_A01 (log-likelihood ratio)"
    score_name: str           # "score" (CNN probability) or "LLR"
    threshold: float | None   # None if the backend configuration is invalid
    threshold_text: str       # e.g. "0.6976" or "LLR 0 (UNCALIBRATED)"


class ModelManager:
    def __init__(self, db: DatabaseManager, artifacts_dir: Path, settings: Settings) -> None:
        self.db = db
        self.artifacts_dir = Path(artifacts_dir)
        self.settings = settings
        self._antispoof: AntiSpoofDetector | None = None
        self._gmm: GmmAntiSpoofDetector | None = None
        self._gmm_diagnostic: GmmAntiSpoofDetector | None = None  # diagnostic only; never used to authenticate
        # Optional backend selection; absent = CNN (unchanged behaviour); invalid = NOT READY.
        self.backend_problem: str | None = None
        try:
            self.backend: BackendConfig | None = load_backend_config(self.artifacts_dir)
        except BackendConfigError as exc:
            self.backend, self.backend_problem = None, str(exc)
        # Optional EXPERIMENTAL primary speaker method (artifacts/speaker_ecapa.json): absent = MFCC v1
        # (unchanged behaviour); present but invalid = speaker check NOT READY (no MFCC fallback).
        self._ecapa_present, self.ecapa_config, self.ecapa_problem = load_ecapa_config(self.artifacts_dir)
        self._ecapa: EcapaEmbedder | None = None
        self.ecapa_log_path: Path | None = None  # set by the application (worker stderr log)

    # ------------------------------------------------------------ anti-spoof
    def _antispoof_dir(self) -> tuple[Path | None, dict[str, Any] | None]:
        record = self.db.get_active_model(ANTISPOOF_NAME)
        if record is None:
            return None, None
        return self.artifacts_dir / record["path"], record

    def antispoof_threshold(self) -> float | None:
        """Decision threshold of the selected backend (CNN probability or LFCC-GMM LLR)."""
        if self.backend is None:
            return None
        return self.backend.llr_threshold if self.backend.backend == LFCC_GMM else self.settings.antispoof_threshold

    def antispoof_display(self, status: ModelStatus | None = None) -> AntiSpoofDisplay:
        if self.backend is None:
            return AntiSpoofDisplay("invalid", "invalid backend configuration", "score", None, "n/a")
        threshold = self.antispoof_threshold()
        if self.backend.backend == CNN:
            return AntiSpoofDisplay(CNN, "CNN (probability of bona fide)", "score", threshold, f"{threshold}")
        status = status if status is not None else self.antispoof_status()
        name = Path(self.backend.model_path).name.split("-v")[0] or "LFCC-GMM"
        note = "" if status.calibrated else " (UNCALIBRATED)"  # A01: calibrated once Dataset A01 READY
        return AntiSpoofDisplay(LFCC_GMM, f"LFCC-GMM {name} (log-likelihood ratio)", "LLR", threshold,
                                f"LLR {threshold:g}{note}")

    def antispoof_status(self) -> ModelStatus:
        """Status of the selected backend (CNN unless antispoof_backend.json selects LFCC-GMM)."""
        if self.backend is None:
            return ModelStatus(ANTISPOOF_NAME, False,
                               f"Anti-spoofing backend configuration is invalid: {self.backend_problem}")
        if self.backend.backend == LFCC_GMM:
            return self._gmm_status()
        return self._cnn_status()

    def _gmm_status(self) -> ModelStatus:
        """READY only if the package verifies AND its LLR threshold is registered as calibrated and evaluated."""
        assert self.backend is not None
        model_dir = self.artifacts_dir / self.backend.model_path
        problem = check_gmm_dir(model_dir, self.settings)
        if problem:
            return ModelStatus(GMM_MODEL_NAME, False, f"LFCC-GMM: {problem}")
        config = read_gmm_config(model_dir)
        version, threshold = config["version"], self.backend.llr_threshold
        record = self.db.get_active_model(GMM_MODEL_NAME)
        if is_a01_record(record):  # docs/a01_scope.md: two readiness levels, A01 criteria only
            a01 = a01_readiness(record, version, threshold)
            metrics = {**(record or {}).get("metrics", {}), "a01_readiness": {
                "dataset_ready": a01.dataset_ready, "operational_ready": a01.operational_ready,
                "summary": a01.summary(), **a01.details}}
            if not a01.operational_ready:
                return ModelStatus(GMM_MODEL_NAME, False, f"LFCC-GMM {version}: model files verified. {a01.problem}. "
                                   f"{SCOPE_STATEMENT}", version, metrics, calibrated=a01.dataset_ready)
            return ModelStatus(GMM_MODEL_NAME, True, f"LFCC-GMM {version}: {a01.summary()} {SCOPE_STATEMENT}",
                               version, metrics, calibrated=True)
        problem = gmm_readiness_problem(record, version, threshold, MAX_ANTISPOOF_EVAL_EER)
        dev = config.get("dev_metrics", {})
        if problem:
            return ModelStatus(GMM_MODEL_NAME, False, f"LFCC-GMM {version}: model files verified. {problem}",
                               version, dev if isinstance(dev, dict) else {})
        assert record is not None
        metrics = record["metrics"]
        return ModelStatus(GMM_MODEL_NAME, True,
                           f"LFCC-GMM {version}: dev-calibrated and evaluated at LLR threshold {threshold:g} "
                           f"(EER {metrics['eval']['eer']:.2%}).", version, metrics, calibrated=True)

    def _cnn_status(self) -> ModelStatus:
        """READY only for a valid model, dev-calibrated, with an acceptable full eval at that threshold."""
        model_dir, record = self._antispoof_dir()
        if model_dir is None or record is None:
            return ModelStatus(ANTISPOOF_NAME, False,
                               "Not trained. Train it with: python -m voice_auth.training.train_antispoof")
        try:
            problem = check_model_dir(model_dir, read_config(model_dir), self.settings)
        except ModelNotReadyError as exc:
            problem = str(exc)
        version, metrics = record["version"], record["metrics"]
        if problem:
            return ModelStatus(ANTISPOOF_NAME, False, problem, version, metrics)
        # Only the full eval partition counts; eval_subset<N> results do not.
        threshold = self.settings.antispoof_threshold
        problem = (calibration_problem(metrics, threshold)
                   or _threshold_problem(metrics.get("eval"), threshold, EVALUATE_CMD)
                   or _eer_problem(metrics["eval"], MAX_ANTISPOOF_EVAL_EER))
        if problem:
            return ModelStatus(ANTISPOOF_NAME, False, f"Trained ({version}). {problem}", version, metrics)
        return ModelStatus(ANTISPOOF_NAME, True,
                           f"Trained ({version}), dev-calibrated and evaluated on the full eval partition "
                           f"at the current threshold (EER {metrics['eval']['eer']:.2%}).",
                           version, metrics, calibrated=True)

    def load_antispoof(self) -> AntiSpoofDetector | GmmAntiSpoofDetector:
        """Return the active detector (cached) or raise ModelNotReadyError.

        Refuses unless :meth:`antispoof_status` is READY, so a model with only
        training/dev results, or an unevaluated threshold, is never used.
        """
        status = self.antispoof_status()
        if not status.ready:
            raise ModelNotReadyError(f"Anti-spoofing model not ready: {status.message}")
        if self.backend is not None and self.backend.backend == LFCC_GMM:
            threshold = self.backend.llr_threshold
            if (self._gmm is None or self._gmm.version != status.version
                    or self._gmm.threshold != threshold):
                self._gmm = GmmAntiSpoofDetector.load(self.artifacts_dir / self.backend.model_path,
                                                      self.settings, threshold)
            return self._gmm
        model_dir, record = self._antispoof_dir()
        if model_dir is None or record is None:
            raise ModelNotReadyError("No trained anti-spoofing model is registered.")
        if self._antispoof is None or self._antispoof.version != record["version"]:
            self._antispoof = AntiSpoofDetector.load(model_dir, self.settings)
        return self._antispoof

    def load_antispoof_diagnostic(self) -> GmmAntiSpoofDetector:
        """The selected LFCC-GMM for the DIAGNOSTIC screen/command only (any readiness state).

        The package is re-verified (files present, SHA-256, compatible audio
        settings) on every call; raises ModelNotReadyError otherwise. This is
        deliberately separate from :meth:`load_antispoof`: authentication never
        calls it, so the readiness gate still decides every authentication.
        """
        if self.backend is None:
            raise ModelNotReadyError(f"Anti-spoofing backend configuration is invalid: {self.backend_problem}")
        if self.backend.backend != LFCC_GMM:
            raise ModelNotReadyError("The anti-spoofing diagnostic needs the LFCC-GMM backend to be selected.")
        model_dir = self.artifacts_dir / self.backend.model_path
        problem = check_gmm_dir(model_dir, self.settings)
        if problem:
            self._gmm_diagnostic = None
            raise ModelNotReadyError(f"LFCC-GMM: {problem}")
        version, threshold = read_gmm_config(model_dir)["version"], self.backend.llr_threshold
        cached = self._gmm_diagnostic
        if cached is None or cached.version != version or cached.threshold != threshold:
            self._gmm_diagnostic = GmmAntiSpoofDetector.load(model_dir, self.settings, threshold)
        return self._gmm_diagnostic

    # --------------------------------------------------------------- speaker
    def speaker_embedder(self) -> SpeakerEmbedder:
        """The ACTIVE speaker method (mfcc_stats_v1); S2 is never selected automatically."""
        return MfccStatsEmbedder(self.settings)

    def speaker_embedder_for(self, method: str) -> SpeakerEmbedder:
        """The embedder that can score a template made with ``method`` (diagnostics/evaluation only).

        mfcc_stats_v1, or an S2 version whose background package
        ``artifacts/speaker_s2/<version>/`` exists and verifies. Raises
        BackgroundStatsError (missing/altered statistics) or ValueError
        (unknown method: the user must re-enroll). Authentication does not use
        this; it always uses :meth:`speaker_embedder`.
        """
        if method == MfccStatsEmbedder.method:
            return MfccStatsEmbedder(self.settings)
        version = s2_version(method)
        if version is None or "/" in version or "\\" in version or version in (".", ".."):
            raise ValueError(f"Unknown speaker method {method!r}: the user must re-enroll.")
        background = BackgroundStats.load(self.artifacts_dir / S2_DIR / version, self.settings)
        return StandardizedMfccStatsEmbedder(self.settings, background)

    # ------------------------------------------------- ECAPA-TDNN (experimental)
    def ecapa_active(self) -> bool:
        """True if speaker_ecapa.json selects ECAPA (even if invalid: then the check is NOT READY)."""
        return self._ecapa_present

    def ecapa_method(self) -> str:
        if self.ecapa_config is None:
            raise ModelNotReadyError(f"ECAPA speaker model is not configured: {self.ecapa_problem}")
        return self.ecapa_config.method

    def speaker_threshold(self) -> float:
        """Threshold of the active speaker method (ECAPA from its selection file, else settings)."""
        if self.ecapa_active():
            return self.ecapa_config.threshold if self.ecapa_config is not None else math.nan
        return float(self.settings.speaker_threshold)

    def speaker_threshold_text(self) -> str:
        if self.ecapa_active():
            if self.ecapa_config is None:
                return "n/a (invalid ECAPA configuration)"
            _, invalid = self.ecapa_validation()
            state = "validated on held-out speakers" if invalid is None else "NOT VALIDATED"
            return f"{self.ecapa_config.threshold:g} ({state})"
        return f"{self.settings.speaker_threshold:g}"

    def _ecapa_problem(self) -> str | None:
        if self.ecapa_config is None:
            return f"ECAPA configuration invalid: {self.ecapa_problem}"
        if self.settings.sample_rate != 16000:
            return f"ECAPA needs a 16000 Hz pipeline; the settings use {self.settings.sample_rate} Hz."
        # Worker failures are NOT a readiness state: the failing attempt is denied and the next
        # request restarts the worker (see EcapaWorker); they are shown in the status message.
        return ecapa_package_problem(self.ecapa_config)

    def ecapa_validation(self) -> tuple[dict[str, Any] | None, str | None]:
        """``(record, problem)`` of the registered held-out validation (docs/sv_scope.md); problem None = valid."""
        cfg = self.ecapa_config
        if cfg is None:
            return None, f"ECAPA configuration invalid: {self.ecapa_problem}"
        record = self.db.get_active_model(SV_RECORD_NAME)
        return record, sv_validation_problem(record, cfg.method, cfg.threshold)

    def _ecapa_status(self) -> ModelStatus:
        cfg = self.ecapa_config
        method = cfg.method if cfg is not None else "ecapa_tdnn"
        problem = self._ecapa_problem()
        if problem:
            return ModelStatus(method, False, f"ECAPA-TDNN: {problem}")
        assert cfg is not None
        worker = self._ecapa.worker if self._ecapa is not None else None
        note = (f" Last worker error (that attempt was denied; the worker restarts on the next request): "
                f"{worker.last_error}" if worker is not None and worker.last_error else "")
        record, invalid = self.ecapa_validation()
        base = f"ECAPA-TDNN: pretrained {cfg.model} @{cfg.revision[:8]}, model files verified."
        if invalid:  # fail closed: an unvalidated threshold is not a meaningful check
            return ModelStatus(method, False, f"{base} Threshold {cfg.threshold:g} NOT VALIDATED: {invalid}." + note,
                               cfg.revision[:12], {"threshold_source": cfg.threshold_source}, calibrated=False)
        assert record is not None
        v = record["metrics"]["validation"]
        return ModelStatus(
            method, True,
            f"{base} Threshold {cfg.threshold:g} validated on {v['n_speakers']} held-out speakers "
            f"(FAR {v['far']:.2%}, FRR {v['frr']:.1%})." + note,
            cfg.revision[:12], record["metrics"], calibrated=True)

    def ecapa_embedder(self) -> EcapaEmbedder:
        """The cached ECAPA embedder (one worker process for the application) or ModelNotReadyError."""
        if not self.ecapa_active():
            raise ModelNotReadyError("ECAPA is not selected (artifacts/speaker_ecapa.json is absent).")
        problem = self._ecapa_problem()  # re-verified on every call (hashes cached by size/mtime)
        if problem:
            raise ModelNotReadyError(problem)
        assert self.ecapa_config is not None
        if self._ecapa is None:
            self._ecapa = EcapaEmbedder(self.ecapa_config, EcapaWorker(self.ecapa_config, self.ecapa_log_path))
        return self._ecapa  # a failed worker is restarted by the next request

    def speaker_template_embedders(self) -> list[tuple[Any, float]]:
        """Extra enrollment templates for EnrollmentService: ECAPA when selected, else none."""
        if not self.ecapa_active():
            return []
        from voice_auth.models.ecapa_speaker import ManagedEcapaEmbedder

        return [(ManagedEcapaEmbedder(self), self.speaker_threshold())]

    def warm_up_speaker(self) -> bool:
        """Start the ECAPA worker ahead of the first enrollment/authentication (no-op without ECAPA)."""
        if not self.ecapa_active():
            return False
        self.ecapa_embedder().worker.start()
        return True

    def close(self) -> None:
        if self._ecapa is not None:
            self._ecapa.worker.close()

    def speaker_status(self) -> ModelStatus:
        """READY only for a dev-calibrated threshold that was then evaluated on other data.

        With ECAPA selected: EXPERIMENTAL READY when its files verify (threshold reported as
        unvalidated); NOT READY for an invalid selection, altered files or a failed worker.
        """
        if self.ecapa_active():
            return self._ecapa_status()
        method = MfccStatsEmbedder.method
        threshold = self.settings.speaker_threshold
        calibration = self.db.get_active_model(SPEAKER_THRESHOLD_NAME)
        problem = speaker_calibration_problem(calibration["metrics"] if calibration else None, threshold)
        if problem:
            # Fail closed: an uncalibrated threshold is not a meaningful check.
            return ModelStatus(method, False, f"Baseline (MFCC statistics). {problem}")
        record = self.db.get_active_model(SPEAKER_CALIBRATION_NAME)
        metrics = record["metrics"] if record else {}
        problem = _threshold_problem(metrics, threshold, SPEAKER_EVALUATE_CMD, "target_trials")
        if not problem and not metrics.get("source"):
            problem = f"Evaluation record does not say which data it used; re-run {SPEAKER_EVALUATE_CMD}"
        if not problem and is_asvspoof_eval_source(metrics["source"]):
            problem = ("Evaluation record used the ASVspoof eval partition, which is not allowed; "
                       f"run {SPEAKER_EVALUATE_CMD}")
        if not problem and metrics["source"] == calibration["metrics"]["source"]:
            problem = (f"Evaluated on the same data the threshold was calibrated on "
                       f"({metrics['source']}); evaluate on held-out data: {SPEAKER_EVALUATE_CMD}")
        if problem:
            return ModelStatus(method, False, f"Baseline (MFCC statistics), threshold calibrated. {problem}",
                               record["version"] if record else None, metrics, calibrated=True)
        return ModelStatus(method, True,
                           f"Baseline (MFCC statistics), calibrated on {calibration['metrics']['source']} and "
                           f"evaluated on {metrics['source']} at the current threshold.",
                           record["version"], metrics, calibrated=True)


def calibration_problem(metrics: dict[str, Any], current: float) -> str | None:
    """Why ``current`` is not the dev-calibrated anti-spoofing threshold, or None if it is."""
    calibration = metrics.get(CALIBRATION_KEY)
    if not isinstance(calibration, dict) or calibration.get("partition") != "dev" or not calibration.get("n"):
        return f"Threshold NOT calibrated on dev with live scoring; run {CALIBRATE_CMD}"
    recorded = calibration.get("threshold")
    if (not isinstance(recorded, (int, float)) or not math.isfinite(recorded)
            or not math.isclose(recorded, current, rel_tol=0.0, abs_tol=THRESHOLD_TOLERANCE)):
        return f"Threshold {current} is not the dev-calibrated threshold ({recorded}); run {CALIBRATE_CMD}"
    return None


def is_asvspoof_eval_source(source: Any) -> bool:
    """True for evaluate_speaker sources built from an ASVspoof eval partition."""
    return str(source).startswith("asvspoof2019_la_") and "eval" in str(source).split("_")


def speaker_calibration_problem(calibration: dict[str, Any] | None, current: float) -> str | None:
    """Why ``current`` is not a dev-calibrated speaker threshold, or None if it is."""
    if not isinstance(calibration, dict) or not calibration.get("target_trials") or not calibration.get("source"):
        return f"Threshold NOT calibrated (the default is not a calibrated value); run {SPEAKER_CALIBRATE_CMD}"
    if is_asvspoof_eval_source(calibration["source"]):
        return f"Threshold calibration used evaluation data, which is not allowed; run {SPEAKER_CALIBRATE_CMD}"
    recorded = calibration.get("threshold")
    if (not isinstance(recorded, (int, float)) or not math.isfinite(recorded)
            or not math.isclose(recorded, current, rel_tol=0.0, abs_tol=THRESHOLD_TOLERANCE)):
        return (f"Threshold {current} is NOT the calibrated speaker threshold ({recorded}); "
                f"run {SPEAKER_CALIBRATE_CMD}")
    return None


def _eer_problem(evaluation: dict[str, Any], max_eer: float) -> str | None:
    """Why the evaluated EER is not acceptable, or None if it is (``<= max_eer``)."""
    eer = evaluation.get("eer")
    if not isinstance(eer, (int, float)) or not math.isfinite(eer):
        return "Eval record has no valid EER; the model cannot be accepted."
    if eer > max_eer:
        return (f"Eval EER {eer:.2%} exceeds the maximum acceptable {max_eer:.0%}; "
                "this model must not be used.")
    return None


def _threshold_problem(evaluation: dict[str, Any] | None, current: float, command: str,
                       count_key: str = "n") -> str | None:
    """Why ``evaluation`` does not cover the ``current`` threshold, or None if it does."""
    if not isinstance(evaluation, dict) or not evaluation.get(count_key):
        return f"NOT evaluated (training/dev results do not count); run {command}"
    recorded = evaluation.get("threshold")
    if not isinstance(recorded, (int, float)) or not math.isfinite(recorded):
        return f"Evaluation record has no valid threshold; re-run {command}"
    if not math.isclose(recorded, current, rel_tol=0.0, abs_tol=THRESHOLD_TOLERANCE):
        return (f"Threshold {current} was NOT evaluated (evaluation used {recorded}); "
                f"re-run {command}")
    return None
