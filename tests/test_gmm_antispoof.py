"""LFCC-GMM anti-spoofing backend: selection, strict readiness, scoring, fail-closed engine.

Small synthetic GMMs in temporary folders and temporary databases only; no real
model, database or ASVspoof file is used. Registry records written here exist
only in each test's temporary database (to exercise the READY path).
"""

from __future__ import annotations

import functools
import hashlib
import json
import math

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from tests.test_authentication import OTHER_VOICE, VOICE, FakeEmbedder
from voice_auth.audio.preprocessing import load_audio_file, preprocess, save_audio_file
from voice_auth.authentication.authentication_service import (
    DENIED_SPOOF,
    DENIED_VOICE,
    FAILED,
    GRANTED,
    AuthenticationService,
)
from voice_auth.authentication.enrollment_service import EnrollmentService
from voice_auth.config.settings import Settings
from voice_auth.gui.controller import AppController
from voice_auth.gui import voiceid
from voice_auth.models import gmm_antispoof as g
from voice_auth.models.antispoof_model import ModelNotReadyError
from voice_auth.models.model_manager import ModelManager, ModelStatus
from voice_auth.training import gmm_infer
from voice_auth.training.train_gmm_baseline import gmm_params, lfcc_settings

VERSION = "heldout_A01-vtest"


def _fit(x, k, seed):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(n_components=k, covariance_type="diag", random_state=seed, max_iter=50).fit(x)


@functools.lru_cache(maxsize=1)
def toy_gmms():
    """Two tiny 60-dim GMMs (bona fide, spoof); also used by the VoiceID window tests."""
    rng = np.random.default_rng(0)
    return _fit(rng.normal(0, 1, (400, 60)), 4, 0), _fit(rng.normal(0.5, 1.2, (400, 60)), 4, 1)


@pytest.fixture(scope="module")
def gmms():
    return toy_gmms()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_package(artifacts, gmms, threshold=0.0, backend_file=True, feature=None):
    """A model package like the demo copy's, plus antispoof_backend.json."""
    bona, spoof = gmms
    pkg = artifacts / "antispoof_gmm" / VERSION
    pkg.mkdir(parents=True, exist_ok=True)
    np.savez(pkg / "gmm_bonafide.npz", **gmm_params(bona))
    np.savez(pkg / "gmm_spoof_heldout_A01.npz", **gmm_params(spoof))
    config = {"kind": "lfcc_gmm", "score_type": "llr", "status": "trained", "version": VERSION,
              "files": {"bonafide": {"file": "gmm_bonafide.npz", "sha256": _sha(pkg / "gmm_bonafide.npz")},
                        "spoof": {"file": "gmm_spoof_heldout_A01.npz",
                                  "sha256": _sha(pkg / "gmm_spoof_heldout_A01.npz")}},
              "feature_settings": (feature or lfcc_settings(Settings())).to_dict(),
              "dev_metrics": {"dev": {"eer": 0.0314, "n": 6264}}}
    (pkg / "config.json").write_text(json.dumps(config))
    if backend_file:
        write_backend(artifacts, threshold)
    return pkg


def write_backend(artifacts, threshold=0.0, **extra):
    data = {"backend": "lfcc_gmm", "model_path": f"antispoof_gmm/{VERSION}", "llr_threshold": threshold, **extra}
    (artifacts / g.BACKEND_FILE).write_text(json.dumps(data))


def register(db, threshold, eer=0.05, version=VERSION, cal_threshold=None):
    """Calibration + evaluation record (temporary test database only)."""
    metrics = {"calibration": {"partition": "dev", "n": 100, "threshold": threshold if cal_threshold is None
                               else cal_threshold},
               "eval": {"n": 100, "threshold": threshold, "eer": eer}}
    db.register_model(g.GMM_MODEL_NAME, version, f"antispoof_gmm/{version}", metrics=metrics)


@pytest.fixture
def settings():
    return Settings(antispoof_threshold=0.5, speaker_threshold=0.8)


# ------------------------------------------------------------ selection
def test_without_backend_file_the_cnn_default_is_unchanged(db, settings, tmp_path):
    m = ModelManager(db, tmp_path, settings)
    assert m.backend == g.BackendConfig() and m.backend.backend == "cnn"
    status = m.antispoof_status()
    assert not status.ready and status.name == "antispoof_cnn" and status.message.startswith("Not trained")
    assert m.antispoof_threshold() == 0.5
    shown = m.antispoof_display(status)
    assert shown.backend == "cnn" and shown.score_name == "score" and shown.threshold_text == "0.5"


def test_explicit_cnn_selection_is_the_default(db, settings, tmp_path):
    (tmp_path / g.BACKEND_FILE).write_text(json.dumps({"backend": "cnn"}))
    assert ModelManager(db, tmp_path, settings).antispoof_status().name == "antispoof_cnn"


@pytest.mark.parametrize("content", [
    "{not json", "[1, 2]", '{"backend": "svm"}', '{"backend": "lfcc_gmm"}',
    '{"backend": "lfcc_gmm", "model_path": "C:/abs/model", "llr_threshold": 0}',
    '{"backend": "lfcc_gmm", "model_path": "../outside", "llr_threshold": 0}',
    '{"backend": "lfcc_gmm", "model_path": "antispoof_gmm/x", "llr_threshold": true}',
    '{"backend": "lfcc_gmm", "model_path": "antispoof_gmm/x", "llr_threshold": NaN}',
    '{"backend": "lfcc_gmm", "model_path": "antispoof_gmm/x", "llr_threshold": "0"}',
    '{"backend": "lfcc_gmm", "model_path": "antispoof_gmm/x", "threshold": 0}',
])
def test_invalid_backend_file_is_not_ready_and_never_falls_back_to_cnn(db, settings, tmp_path, content):
    (tmp_path / g.BACKEND_FILE).write_text(content)
    m = ModelManager(db, tmp_path, settings)
    status = m.antispoof_status()
    assert not status.ready and "backend configuration is invalid" in status.message
    assert m.antispoof_threshold() is None and m.antispoof_display().threshold_text == "n/a"
    with pytest.raises(ModelNotReadyError):
        m.load_antispoof()


# ------------------------------------------------------------ strict readiness
def test_uncalibrated_gmm_is_not_ready(db, settings, tmp_path, gmms):
    make_package(tmp_path, gmms)
    m = ModelManager(db, tmp_path, settings)
    status = m.antispoof_status()
    assert not status.ready and not status.calibrated and status.name == g.GMM_MODEL_NAME
    assert "model files verified" in status.message and "UNCALIBRATED" in status.message
    assert status.version == VERSION and status.metrics["dev"]["eer"] == pytest.approx(0.0314)
    with pytest.raises(ModelNotReadyError, match="UNCALIBRATED"):
        m.load_antispoof()
    shown = m.antispoof_display(status)
    assert shown.backend == "lfcc_gmm" and shown.score_name == "LLR" and shown.threshold == 0.0
    assert shown.threshold_text == "LLR 0 (UNCALIBRATED)" and "heldout_A01" in shown.label


@pytest.mark.parametrize("record, expected", [
    (dict(threshold=0.0, version="heldout_A01-vother"), "not 'heldout_A01-vtest'"),
    (dict(threshold=0.0, cal_threshold=-0.5), "UNCALIBRATED"),
    (dict(threshold=-0.5), "UNCALIBRATED"),            # registered for another threshold
    (dict(threshold=0.0, eer=0.30), "exceeds the maximum"),
])
def test_registry_record_must_match_version_threshold_and_eer(db, settings, tmp_path, gmms, record, expected):
    make_package(tmp_path, gmms, threshold=0.0)
    register(db, **record)
    status = ModelManager(db, tmp_path, settings).antispoof_status()
    assert not status.ready and expected in status.message


def test_dev_only_record_is_not_enough(db, settings, tmp_path, gmms):
    make_package(tmp_path, gmms)
    db.register_model(g.GMM_MODEL_NAME, VERSION, "x", metrics={"calibration": {"partition": "dev", "n": 5,
                                                                              "threshold": 0.0}})
    status = ModelManager(db, tmp_path, settings).antispoof_status()
    assert not status.ready and "NOT evaluated" in status.message


def test_calibrated_and_evaluated_record_makes_it_ready(db, settings, tmp_path, gmms):
    make_package(tmp_path, gmms, threshold=0.0)
    register(db, 0.0)
    m = ModelManager(db, tmp_path, settings)
    status = m.antispoof_status()
    assert status.ready and status.calibrated
    assert m.antispoof_display(status).threshold_text == "LLR 0"
    detector = m.load_antispoof()
    assert isinstance(detector, g.GmmAntiSpoofDetector) and detector.threshold == 0.0
    assert m.load_antispoof() is detector  # cached


def _tamper_bytes(pkg, *_):
    p = pkg / "gmm_spoof_heldout_A01.npz"
    data = bytearray(p.read_bytes())
    data[-10] ^= 0xFF
    p.write_bytes(bytes(data))


def _edit_config(**changes):
    def edit(pkg, *_):
        config = json.loads((pkg / "config.json").read_text())
        config.update(changes)
        (pkg / "config.json").write_text(json.dumps(config))
    return edit


@pytest.mark.parametrize("damage, expected", [
    (_tamper_bytes, "does not match its recorded SHA-256"),
    (lambda pkg, *_: (pkg / "gmm_bonafide.npz").unlink(), "not found"),
    (lambda pkg, *_: (pkg / "config.json").write_text("{broken"), "corrupt"),
    (lambda pkg, *_: (pkg / "config.json").unlink(), "configuration not found"),
    (_edit_config(kind="cnn"), "not an LFCC-GMM package"),
    (_edit_config(status="collapsed"), "not marked as trained"),
    (_edit_config(files={"bonafide": {"file": "../x.npz", "sha256": "0"}}), "exactly"),
    (_edit_config(feature_settings={"antispoof_feature": "mfcc"}), "must use antispoof_feature 'lfcc'"),
])
def test_damaged_package_fails_closed_even_with_a_valid_record(db, settings, tmp_path, gmms, damage, expected):
    pkg = make_package(tmp_path, gmms)
    register(db, 0.0)
    damage(pkg)
    m = ModelManager(db, tmp_path, settings)
    status = m.antispoof_status()
    assert not status.ready and expected in status.message
    with pytest.raises(ModelNotReadyError):
        m.load_antispoof()


def test_corrupt_parameters_with_matching_hash_are_refused(db, settings, tmp_path, gmms):
    pkg = make_package(tmp_path, gmms)
    np.savez(pkg / "gmm_bonafide.npz", weights=np.ones(3), means=np.zeros((3, 60)), covariances=-np.ones((3, 60)))
    _edit_config(files={"bonafide": {"file": "gmm_bonafide.npz", "sha256": _sha(pkg / "gmm_bonafide.npz")},
                        "spoof": {"file": "gmm_spoof_heldout_A01.npz",
                                  "sha256": _sha(pkg / "gmm_spoof_heldout_A01.npz")}})(pkg)
    register(db, 0.0)
    with pytest.raises(ModelNotReadyError, match="Invalid GMM parameters"):
        ModelManager(db, tmp_path, settings).load_antispoof()


def test_audio_settings_mismatch_is_not_ready(db, tmp_path, gmms):
    make_package(tmp_path, gmms)
    register(db, 0.0)
    status = ModelManager(db, tmp_path, Settings(hop_length=200)).antispoof_status()
    assert not status.ready and "hop_length" in status.message


# ------------------------------------------------------------ scoring
def test_llr_matches_gmm_infer_on_the_app_path(tmp_path, gmms, settings):
    """App path (load -> preprocess -> predict) == the validated research tool (score_file)."""
    pkg = make_package(tmp_path / "artifacts", gmms, backend_file=False)
    run = tmp_path / "run"
    run.mkdir()
    for src, dst in (("gmm_bonafide.npz", "gmm_bonafide.npz"), ("gmm_spoof_heldout_A01.npz", "gmm_spoof_heldout_A01.npz")):
        (run / dst).write_bytes((pkg / src).read_bytes())
    (run / "report.json").write_text(json.dumps({"feature_settings": lfcc_settings(Settings()).to_dict(), "folds": {}}))
    detector = g.GmmAntiSpoofDetector.load(pkg, settings, 0.0)
    for seed in range(3):
        wav = save_audio_file(tmp_path / f"v{seed}.wav", synth_voice(seed=seed, seconds=3.0), SR)
        audio, sr = load_audio_file(wav)
        processed = preprocess(audio, sr, settings)
        assert processed.ok
        result = detector.predict(processed.signal, processed.sample_rate, settings)
        reference = gmm_infer.score_file(wav, gmm_infer.load_pair(run, "heldout_A01"))
        assert result.score == pytest.approx(reference["llr"], rel=0, abs=1e-12)
        assert result.n_windows == reference["frames"] and result.model_version == VERSION
        assert result.passed == (reference["predicted"] == "BONAFIDE")


def test_numpy_gmm_matches_sklearn(tmp_path, gmms):
    pkg = make_package(tmp_path, gmms, backend_file=False)
    x = np.random.default_rng(1).normal(0, 1, (50, 60))
    ours = g.DiagGmm.load(pkg / "gmm_bonafide.npz").score_samples(x)
    np.testing.assert_allclose(ours, gmms[0].score_samples(x), rtol=1e-9, atol=1e-9)


def test_threshold_semantics(tmp_path, gmms, settings):
    pkg = make_package(tmp_path, gmms, backend_file=False)
    signal = preprocess(synth_voice(seed=4), SR, settings).signal
    llr = g.GmmAntiSpoofDetector.load(pkg, settings, 0.0).score_signal(signal, SR)[0]
    at = g.GmmAntiSpoofDetector.load(pkg, settings, llr).predict(signal, SR, settings)
    assert at.passed and at.label == "bonafide" and at.threshold == llr  # LLR == threshold passes
    above = g.GmmAntiSpoofDetector.load(pkg, settings, math.nextafter(llr, math.inf)).predict(signal, SR, settings)
    assert not above.passed and above.label == "spoof"
    # settings.antispoof_threshold (a CNN probability) is never used by the GMM.
    assert g.GmmAntiSpoofDetector.load(pkg, settings, -1e9).predict(signal, SR, Settings(antispoof_threshold=0.99)).passed


def test_too_short_signal_is_an_error(tmp_path, gmms, settings):
    pkg = make_package(tmp_path, gmms, backend_file=False)
    with pytest.raises(Exception):
        g.GmmAntiSpoofDetector.load(pkg, settings, 0.0).predict(np.zeros(10, np.float32), SR, settings)


# ------------------------------------------------------------ engine (fail-closed)
class ReadySpeaker(ModelManager):
    """Real manager (real GMM backend); only speaker readiness is forced, for engine tests."""

    def speaker_status(self):
        return ModelStatus("fake_v1", True, "test: speaker ready")

    def speaker_embedder(self):
        return FakeEmbedder()


def _enroll_screened(db, settings, tmp_path, gmms):
    make_package(tmp_path, gmms, threshold=-1e6)
    register(db, -1e6)
    models = ReadySpeaker(db, tmp_path, settings)
    result = EnrollmentService(db, settings, FakeEmbedder(), model_manager=models).enroll(
        "alice", [(synth_voice(seed=i), SR) for i in range(3)])
    assert result.success and db.get_enrollment("alice").quality["antispoof_screened"] is True
    assert db.get_enrollment("alice").quality["antispoof_model"] == VERSION
    return models


def test_grant_only_when_both_checks_pass(db, settings, tmp_path, gmms):
    models = _enroll_screened(db, settings, tmp_path, gmms)
    ok = AuthenticationService(db, settings, models, embedder=FakeEmbedder(VOICE)).authenticate(
        "alice", synth_voice(seed=9), SR)
    assert ok.decision == GRANTED and ok.antispoof_passed is True and ok.speaker_passed is True
    assert ok.antispoof_threshold == -1e6 and math.isfinite(ok.antispoof_score)
    other = AuthenticationService(db, settings, models, embedder=FakeEmbedder(OTHER_VOICE)).authenticate(
        "alice", synth_voice(seed=9), SR)
    assert other.decision == DENIED_VOICE and not other.granted and other.antispoof_passed is True


def test_spoof_decision_logs_llr_and_threshold(db, settings, tmp_path, gmms):
    _enroll_screened(db, settings, tmp_path, gmms)
    write_backend(tmp_path, 1e6)
    db.register_model(g.GMM_MODEL_NAME, VERSION + "-strict", "x")  # deactivates the earlier record
    register(db, 1e6)
    models = ReadySpeaker(db, tmp_path, settings)
    result = AuthenticationService(db, settings, models, embedder=FakeEmbedder(VOICE)).authenticate(
        "alice", synth_voice(seed=9), SR)
    assert result.decision == DENIED_SPOOF and not result.granted and result.antispoof_passed is False
    row = db.get_auth_logs()[0]
    assert row["antispoof_threshold"] == 1e6 and row["antispoof_score"] == pytest.approx(result.antispoof_score)
    assert "< threshold 1000000.0" in row["reason"]


def test_uncalibrated_gmm_denies_every_attempt(db, settings, tmp_path, gmms):
    _enroll_screened(db, settings, tmp_path, gmms)
    write_backend(tmp_path, 0.0)  # back to the uncalibrated default; the record is for -1e6
    result = AuthenticationService(db, settings, ReadySpeaker(db, tmp_path, settings),
                                   embedder=FakeEmbedder(VOICE)).authenticate("alice", synth_voice(seed=9), SR)
    assert result.decision == FAILED and not result.granted and result.antispoof_score is None
    assert "anti-spoofing NOT READY" in result.reason and "UNCALIBRATED" in result.reason
    assert voiceid.auth_view(result, "LLR").antispoof == voiceid.NOT_READY


@pytest.mark.parametrize("failure, expected", [
    (RuntimeError("boom"), "internal error"), (float("nan"), "not finite"), (float("inf"), "not finite"),
])
def test_scoring_failures_fail_closed(db, settings, tmp_path, gmms, monkeypatch, failure, expected):
    models = _enroll_screened(db, settings, tmp_path, gmms)

    def broken(self, signal, sample_rate):
        if isinstance(failure, Exception):
            raise failure
        return failure, 10

    monkeypatch.setattr(g.GmmAntiSpoofDetector, "score_signal", broken)
    result = AuthenticationService(db, settings, models, embedder=FakeEmbedder(VOICE)).authenticate(
        "alice", synth_voice(seed=9), SR)
    assert not result.granted and expected in result.reason and result.speaker_score is None
    view = voiceid.auth_view(result, "LLR")
    assert not view.granted and view.headline == "ACCESS DENIED"


def test_cnn_default_engine_threshold_is_the_settings_value(db, settings, tmp_path):
    from tests.test_authentication import FakeDetector, FakeModels, enroll

    enroll(db, settings, FakeModels())
    result = AuthenticationService(db, settings, FakeModels(detector=FakeDetector(0.7)),
                                   embedder=FakeEmbedder(VOICE)).authenticate("alice", synth_voice(seed=9), SR)
    assert result.decision == GRANTED and result.antispoof_threshold == 0.5


# ------------------------------------------------------------ GUI / controller
def test_controller_status_shows_backend_and_uncalibrated_llr_threshold(tmp_path, gmms):
    make_package(tmp_path / "artifacts", gmms)
    ctl = AppController(home=tmp_path)
    anti, speaker = ctl.status()
    assert not anti.ready and anti.threshold == 0.0 and anti.threshold_text == "LLR 0 (UNCALIBRATED)"
    assert anti.backend.startswith("LFCC-GMM heldout_A01") and "UNCALIBRATED" in anti.message
    assert speaker.backend == "" and speaker.threshold == ctl.settings.speaker_threshold
    assert ctl.antispoof_display().score_name == "LLR"
    assert voiceid.overall_text(ctl.status())[1] is False


def test_controller_without_backend_file_shows_the_cnn_threshold(tmp_path):
    ctl = AppController(home=tmp_path)
    anti = ctl.status()[0]
    assert anti.threshold == ctl.settings.antispoof_threshold and anti.threshold_text == str(anti.threshold)
    assert anti.backend == "" and ctl.antispoof_display().label.startswith("CNN")  # default display unchanged


def test_result_view_labels_llr():
    from tests.test_voiceid import _result

    view = voiceid.auth_view(_result(decision=DENIED_SPOOF, reason="anti-spoofing score -0.8866 < threshold 0.0",
                                     antispoof_score=-0.8866, antispoof_threshold=0.0, antispoof_passed=False,
                                     speaker_score=0.9, speaker_threshold=0.8, speaker_passed=True),
                             "LLR", " (UNCALIBRATED)")
    assert view.antispoof == "SPOOF" and view.final == "SPOOF" and not view.granted
    assert view.antispoof_detail == "LLR -0.8866, threshold 0.0 (UNCALIBRATED)"
    assert view.speaker_detail == "score 0.9000, threshold 0.8"
    ready = voiceid.readiness_explanation(voiceid.CheckStatus("Anti-spoofing", True, 0.1, "ok", "LLR 0.1", "LFCC-GMM"))
    assert "threshold LLR 0.1" in ready
