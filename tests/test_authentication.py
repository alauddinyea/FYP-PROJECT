"""Tests for the fail-closed authentication decision engine.

Fakes stand in for READY models where a test needs one; the integration test
uses an *untrained* CNN saved in a temporary folder and records in a
temporary database. Passing these tests shows the decision logic is correct,
NOT that either check is accurate or secure.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.authentication.authentication_service import (
    DENIED_MESSAGE,
    DENIED_SPOOF,
    DENIED_VOICE,
    FAILED,
    GRANTED,
    INVALID_USER,
    AuthenticationService,
)
from voice_auth.authentication.enrollment_service import EnrollmentService
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseError, DatabaseManager
from voice_auth.models.antispoof_model import AntiSpoofResult, ModelNotReadyError
from voice_auth.models.model_manager import ModelManager, ModelStatus
from voice_auth.models.speaker_verification import l2_normalize

VOICE = l2_normalize(np.array([1.0, 0.0, 0.0]))
OTHER_VOICE = l2_normalize(np.array([0.0, 1.0, 0.0]))


class FakeEmbedder:
    """Returns a chosen vector, so speaker pass/fail is controlled by the test."""

    method = "fake_v1"

    def __init__(self, vector: np.ndarray = VOICE) -> None:
        self.vector = vector

    def embed(self, signal, sample_rate):
        return self.vector


class FakeDetector:
    version = "vfake"

    def __init__(self, score: float | Exception = 0.9) -> None:
        self.score = score
        self.calls = 0

    def predict(self, signal, sample_rate, settings, threshold=None):
        self.calls += 1
        if isinstance(self.score, Exception):
            raise self.score
        t = settings.antispoof_threshold if threshold is None else threshold
        passed = self.score >= t
        return AntiSpoofResult(self.score, t, passed, "bonafide" if passed else "spoof", 1, self.version)


class FakeModels:
    """Minimal ModelManager stand-in with controllable readiness."""

    def __init__(self, antispoof_ready: bool = True, speaker_ready: bool = True,
                 detector: FakeDetector | None = None, load_error: Exception | None = None) -> None:
        self.antispoof_ready, self.speaker_ready = antispoof_ready, speaker_ready
        self.detector = detector or FakeDetector()
        self.load_error = load_error
        self.loads = 0

    def antispoof_status(self) -> ModelStatus:
        return ModelStatus("antispoof_cnn", self.antispoof_ready, "fake anti-spoofing status")

    def speaker_status(self) -> ModelStatus:
        return ModelStatus("fake_v1", self.speaker_ready, "fake speaker status")

    def load_antispoof(self):
        if not self.antispoof_ready:
            raise ModelNotReadyError("fake: not ready")
        if self.load_error is not None:
            raise self.load_error
        self.loads += 1
        return self.detector

    def speaker_embedder(self):
        return FakeEmbedder()


def samples(n: int = 3) -> list[tuple[np.ndarray, int]]:
    return [(synth_voice(seed=i), SR) for i in range(n)]


def enroll(db, settings, models=None, user="alice", embedder=None):
    service = EnrollmentService(db, settings, embedder or FakeEmbedder(), model_manager=models)
    result = service.enroll(user, samples())
    assert result.success, result.message
    return result


@pytest.fixture
def settings() -> Settings:
    return Settings(antispoof_threshold=0.5, speaker_threshold=0.8)


def attempt(db, settings, models, embedder=None, user="alice", audio=None, **kwargs):
    engine = AuthenticationService(db, settings, models, embedder=embedder or FakeEmbedder(), **kwargs)
    return engine.authenticate(user, synth_voice(seed=9) if audio is None else audio, SR)


def only_log(db) -> dict:
    (row,) = db.get_auth_logs()
    return row


# ------------------------------------------------------------- readiness
def test_both_checks_not_ready_fails_closed(db, settings, tmp_path):
    enroll(db, settings)  # unscreened: no model manager
    result = attempt(db, settings, ModelManager(db, tmp_path, settings))  # real manager, empty registry
    assert result.decision == FAILED and not result.granted
    assert "anti-spoofing NOT READY" in result.reason and result.message == DENIED_MESSAGE
    assert result.antispoof_score is None and result.speaker_score is None
    row = only_log(db)
    assert row["decision"] == FAILED and row["antispoof_score"] is None and row["speaker_passed"] is None


@pytest.mark.parametrize("antispoof_ready, speaker_ready, fragment", [
    (True, False, "speaker verification NOT READY"),
    (False, True, "anti-spoofing NOT READY"),
])
def test_one_check_not_ready_fails_closed(db, settings, antispoof_ready, speaker_ready, fragment):
    enroll(db, settings, FakeModels())
    models = FakeModels(antispoof_ready, speaker_ready)
    result = attempt(db, settings, models)
    assert result.decision == FAILED and fragment in result.reason
    # Nothing was loaded or scored.
    assert models.loads == 0 and models.detector.calls == 0
    assert result.antispoof_score is None and result.speaker_score is None


def test_unscreened_enrollment_cannot_authenticate_even_when_ready(db, settings):
    enroll(db, settings, FakeModels(antispoof_ready=False))  # permitted, but unscreened
    models = FakeModels()
    result = attempt(db, settings, models)
    assert result.decision == FAILED and "not anti-spoof screened" in result.reason
    assert models.detector.calls == 0


def test_missing_screening_flag_counts_as_unscreened(db, settings):
    """Enrollments made before screening existed have no flag; they must re-enroll."""
    db.add_user("alice")
    db.save_enrollment("alice", VOICE, FakeEmbedder.method, sample_count=3, consistency=1.0,
                       quality={"samples": []})
    assert attempt(db, settings, FakeModels()).decision == FAILED


# -------------------------------------------------------------- decisions
@pytest.mark.parametrize("spoof_score, voice, decision", [
    (0.9, VOICE, GRANTED),
    (0.1, VOICE, DENIED_SPOOF),
    (0.9, OTHER_VOICE, DENIED_VOICE),
    (0.1, OTHER_VOICE, DENIED_SPOOF),  # both fail: the spoofing reason is reported
    (0.5, VOICE, GRANTED),             # score == threshold passes (>=), as elsewhere
])
def test_decision_requires_both_checks(db, settings, spoof_score, voice, decision):
    enroll(db, settings, FakeModels())
    result = attempt(db, settings, FakeModels(detector=FakeDetector(spoof_score)), embedder=FakeEmbedder(voice))
    assert result.decision == decision and result.granted == (decision == GRANTED)
    # Both checks ran, so both scores are reported and logged.
    row = only_log(db)
    assert row["decision"] == decision and row["claimed_user_id"] == "alice"
    assert row["antispoof_score"] == pytest.approx(spoof_score) and row["antispoof_threshold"] == 0.5
    assert row["antispoof_passed"] == int(spoof_score >= 0.5)
    assert row["speaker_score"] == pytest.approx(float(voice @ VOICE)) and row["speaker_threshold"] == 0.8
    assert row["speaker_passed"] == int(voice is VOICE)
    assert row["processing_ms"] > 0 and result.log_id == row["id"]


def test_unknown_or_unenrolled_user_fails_with_generic_message(db, settings):
    unknown = attempt(db, settings, FakeModels(), user="nobody")
    assert unknown.decision == FAILED and unknown.reason == "unknown user"
    db.add_user("bob")
    unenrolled = attempt(db, settings, FakeModels(), user="bob")
    assert unenrolled.decision == FAILED and "no enrollment" in unenrolled.reason
    assert unknown.message == unenrolled.message == DENIED_MESSAGE
    assert len(db.get_auth_logs()) == 2


def test_invalid_user_id_is_logged_as_invalid(db, settings):
    result = attempt(db, settings, FakeModels(), user="'; DROP TABLE users; --")
    assert result.decision == FAILED and "invalid user ID" in result.reason
    assert only_log(db)["claimed_user_id"] == INVALID_USER


def test_poor_audio_fails_before_any_model_runs(db, settings):
    enroll(db, settings, FakeModels())
    models = FakeModels()
    result = attempt(db, settings, models, audio=np.zeros(SR * 3, np.float32))
    assert result.decision == FAILED and "poor audio quality" in result.reason
    assert models.detector.calls == 0 and result.antispoof_score is None


def test_template_from_another_method_requires_reenrollment(db, settings):
    enroll(db, settings, FakeModels())

    class OtherEmbedder(FakeEmbedder):
        method = "other_v2"

    result = attempt(db, settings, FakeModels(), embedder=OtherEmbedder())
    assert result.decision == FAILED and "re-enroll" in result.reason


@pytest.mark.parametrize("detector, embedder, fragment", [
    (FakeDetector(RuntimeError("model exploded")), FakeEmbedder(), "internal error: RuntimeError"),
    (FakeDetector(float("nan")), FakeEmbedder(), "anti-spoofing score is not finite"),
    (FakeDetector(0.9), FakeEmbedder(np.full(3, np.nan)), "speaker score is not finite"),
])
def test_errors_and_non_finite_scores_never_grant(db, settings, detector, embedder, fragment):
    enroll(db, settings, FakeModels())
    result = attempt(db, settings, FakeModels(detector=detector), embedder=embedder)
    assert result.decision == FAILED and fragment in result.reason
    assert only_log(db)["decision"] == FAILED


def test_unlogged_attempt_is_never_granted(db, settings, monkeypatch):
    enroll(db, settings, FakeModels())

    def broken(entry):
        raise DatabaseError("disk full")

    monkeypatch.setattr(db, "log_authentication", broken)
    result = attempt(db, settings, FakeModels())
    assert result.decision == FAILED and not result.granted and "could not be logged" in result.reason


def test_engine_changes_nothing_but_the_log(db, settings):
    enroll(db, settings, FakeModels())
    db.save_settings(settings)
    db.register_model("antispoof_cnn", "vx", "antispoof/vx", metrics={"dev": {"eer": 0.1}})
    before = (db.load_settings(), db.list_models(), db.get_enrollment("alice").embedding.copy())
    for score in (0.9, 0.1):
        attempt(db, settings, FakeModels(detector=FakeDetector(score)))
    assert (db.load_settings(), db.list_models()) == before[:2]
    assert np.array_equal(db.get_enrollment("alice").embedding, before[2])
    assert len(db.get_auth_logs()) == 2


def test_log_row_holds_scalars_only(db, settings):
    enroll(db, settings, FakeModels())
    attempt(db, settings, FakeModels())
    row = only_log(db)
    assert set(row) == {"id", "timestamp", "claimed_user_id", "antispoof_score", "antispoof_threshold",
                        "antispoof_passed", "speaker_score", "speaker_threshold", "speaker_passed",
                        "decision", "reason", "processing_ms"}
    assert all(v is None or isinstance(v, (int, float, str)) for v in row.values())


def test_processing_time_and_stage_timings(db, settings):
    enroll(db, settings, FakeModels())
    ticks = itertools.count(0.0, 0.010)  # every clock call advances 10 ms
    result = attempt(db, settings, FakeModels(), clock=lambda: next(ticks))
    assert result.granted
    for stage in ("preprocess", "antispoof", "speaker"):
        assert result.timings_ms[stage] == pytest.approx(10.0)
    assert result.processing_ms == pytest.approx(70.0) == result.timings_ms["total"]
    assert only_log(db)["processing_ms"] == pytest.approx(70.0)


def test_warm_up_loads_only_a_ready_model(db, settings):
    ready, not_ready = FakeModels(), FakeModels(antispoof_ready=False)
    assert AuthenticationService(db, settings, ready, embedder=FakeEmbedder()).warm_up() and ready.loads == 1
    assert not AuthenticationService(db, settings, not_ready, embedder=FakeEmbedder()).warm_up()
    assert not_ready.loads == 0


# ------------------------------------------------------------------- CLI
def test_cli_enroll_and_verify_fail_closed(tmp_path, monkeypatch, capsys):
    """Real application wiring on a temporary home: both checks are NOT READY."""
    import soundfile as sf

    import app

    home = tmp_path / "home"
    monkeypatch.setenv("VOICE_AUTH_HOME", str(home))
    files = []
    for i in range(4):
        path = tmp_path / f"s{i}.wav"
        sf.write(path, synth_voice(seed=i), SR)
        files.append(str(path))
    assert app.main(["enroll", "alice", *files[:3]]) == 0
    out = capsys.readouterr().out
    assert "UNSCREENED" in out and "re-enroll once anti-spoofing is READY" in out
    assert app.main(["verify", "alice", files[3]]) == 1
    out = capsys.readouterr().out
    assert out.startswith(FAILED) and "anti-spoofing NOT READY" in out
    assert app.main(["auth-log"]) == 0
    assert "alice" in capsys.readouterr().out
    db = DatabaseManager(home / "data" / "voice_auth.db")
    (row,) = db.get_auth_logs()
    assert row["decision"] == FAILED and db.get_enrollment("alice").quality["antispoof_screened"] is False


# ----------------------------------------------------------- integration
def test_integration_with_real_detector_and_model_manager(tmp_path):
    """Real ModelManager + AntiSpoofDetector + MFCC speaker baseline, with an UNTRAINED CNN in a
    temporary folder made READY by synthetic records in a temporary database. Thresholds are
    placed around the untrained model's scores, so this tests wiring, not accuracy."""
    from tests.test_antispoof import _calibration, _eval_record, _speaker_calibration, _speaker_record
    from voice_auth.models.antispoof_model import AntiSpoofDetector, build_cnn, feature_settings, save_model
    from voice_auth.models.speaker_verification import MfccStatsEmbedder

    base = Settings(antispoof_frames=200)
    artifacts = tmp_path / "artifacts"
    save_model(build_cnn(60, 200), artifacts / "antispoof" / "vint",
               {"version": "vint", "status": "trained", "feature_settings": feature_settings(base),
                "norm_mean": [0.0] * 60, "norm_std": [1.0] * 60})
    from voice_auth.audio.preprocessing import preprocess

    detector = AntiSpoofDetector.load(artifacts / "antispoof" / "vint", base)
    audio = {"enroll": [a for a, _ in samples()], "attempt": synth_voice(seed=9),
             "other": synth_voice(f0=210, tilt=2.0, seed=3)}
    scores = [detector.predict(preprocess(a, SR, base).signal, SR, base).score
              for a in [*audio["enroll"], audio["attempt"], audio["other"]]]
    low, high = round(min(scores) - 0.01, 4), round(max(scores) + 0.01, 4)
    assert 0.0 < low < high < 1.0

    db = DatabaseManager(tmp_path / "auth.db")
    db.initialize()
    db.register_model("antispoof_cnn", "vint", "antispoof/vint",
                      metrics={"calibration": _calibration(low), "eval": _eval_record(low)})
    passing = replace(base, antispoof_threshold=low, speaker_threshold=0.95)
    db.register_model("speaker_threshold", "vcal", "speaker_eval/vcal", metrics=_speaker_calibration(0.95))
    db.register_model("speaker_baseline", "vspk", "speaker_eval/vspk", metrics=_speaker_record(0.95))
    manager = ModelManager(db, artifacts, passing)
    assert manager.antispoof_status().ready and manager.speaker_status().ready

    enrolled = EnrollmentService(db, passing, MfccStatsEmbedder(passing), model_manager=manager).enroll(
        "alice", [(a, SR) for a in audio["enroll"]])
    assert enrolled.success and enrolled.screened
    assert db.get_enrollment("alice").quality["antispoof_model"] == "vint"

    engine = AuthenticationService(db, passing, manager)
    granted = engine.authenticate("alice", audio["attempt"], SR)
    assert granted.decision == GRANTED, granted.reason
    other = engine.authenticate("alice", audio["other"], SR)
    assert other.decision == DENIED_VOICE, other.reason

    # Raise the anti-spoofing threshold above every score (and re-record it, as calibration would).
    for key, record in (("calibration", _calibration(high)), ("eval", _eval_record(high))):
        db.update_model_metrics("antispoof_cnn", "vint", key, record)
    strict = replace(passing, antispoof_threshold=high)
    strict_manager = ModelManager(db, artifacts, strict)
    assert strict_manager.antispoof_status().ready
    spoofed = AuthenticationService(db, strict, strict_manager).authenticate("alice", audio["attempt"], SR)
    assert spoofed.decision == DENIED_SPOOF and spoofed.speaker_passed is True
    rejected = EnrollmentService(db, strict, MfccStatsEmbedder(strict), model_manager=strict_manager).enroll(
        "bob", [(a, SR) for a in audio["enroll"]])
    assert not rejected.success and db.get_user("bob") is None
    assert all("anti-spoofing" in r["errors"][-1] for r in rejected.sample_reports)
    decisions = [r["decision"] for r in db.get_auth_logs()]
    assert decisions == [DENIED_SPOOF, DENIED_VOICE, GRANTED]  # newest first
    assert json.loads(json.dumps(db.get_auth_logs()))  # plain, serializable values
