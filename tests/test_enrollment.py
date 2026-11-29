"""Tests for the enrollment service and the baseline speaker representation."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.audio.preprocessing import preprocess
from voice_auth.authentication.enrollment_service import UNSCREENED_WARNING, EnrollmentService
from voice_auth.config.settings import Settings
from voice_auth.models.speaker_verification import (
    MfccStatsEmbedder,
    SpeakerVerifier,
    cosine_similarity,
    l2_normalize,
)


def good_samples(n: int = 3, **kwargs) -> list[tuple[np.ndarray, int]]:
    return [(synth_voice(seed=i, **kwargs), SR) for i in range(n)]


@pytest.fixture
def service(db, settings, tmp_path) -> EnrollmentService:
    return EnrollmentService(db, settings, MfccStatsEmbedder(settings), raw_audio_dir=tmp_path / "raw")


def test_enroll_success(service, db):
    result = service.enroll("alice", good_samples(), display_name="Alice")
    assert result.success, result.message
    assert result.valid_samples == 3
    assert result.consistency is not None and result.consistency > 0.9
    record = db.get_enrollment("alice")
    assert record.embedding_method == MfccStatsEmbedder.method
    assert np.isclose(np.linalg.norm(record.embedding), 1.0, atol=1e-5)
    assert len(record.quality["samples"]) == 3
    # No model manager: permitted, but explicitly unscreened.
    assert not result.screened and UNSCREENED_WARNING in result.warnings and "UNSCREENED" in result.message
    assert record.quality["antispoof_screened"] is False and record.quality["antispoof_model"] is None


# --------------------------------------------------- anti-spoofing screening
def _screening_service(db, settings, models):
    return EnrollmentService(db, settings, MfccStatsEmbedder(settings), model_manager=models)


def test_enroll_unscreened_while_antispoof_not_ready(db, settings):
    from tests.test_authentication import FakeModels

    models = FakeModels(antispoof_ready=False)
    result = _screening_service(db, settings, models).enroll("alice", good_samples())
    assert result.success and not result.screened and UNSCREENED_WARNING in result.warnings
    assert models.loads == 0 and models.detector.calls == 0
    assert db.get_enrollment("alice").quality["antispoof_screened"] is False


def test_enroll_screened_when_antispoof_ready(db, settings):
    from tests.test_authentication import FakeDetector, FakeModels

    models = FakeModels(detector=FakeDetector(0.9))
    result = _screening_service(db, settings, models).enroll("alice", good_samples())
    assert result.success and result.screened and UNSCREENED_WARNING not in result.warnings
    assert models.detector.calls == 3 and all(r["antispoof_score"] == 0.9 for r in result.sample_reports)
    quality = db.get_enrollment("alice").quality
    assert quality["antispoof_screened"] is True and quality["antispoof_model"] == "vfake"


def test_enroll_rejects_spoofed_samples_when_ready(db, settings):
    from tests.test_authentication import FakeDetector, FakeModels

    result = _screening_service(db, settings, FakeModels(detector=FakeDetector(0.1))).enroll(
        "alice", good_samples())
    assert not result.success and result.valid_samples == 0 and db.get_user("alice") is None
    assert all("anti-spoofing" in r["errors"][-1] and not r["ok"] for r in result.sample_reports)


def test_enroll_fails_closed_if_ready_model_cannot_load(db, settings):
    from tests.test_authentication import FakeModels

    models = FakeModels(load_error=RuntimeError("corrupt weights"))
    result = _screening_service(db, settings, models).enroll("alice", good_samples())
    assert not result.success and "screening is unavailable" in result.message
    assert db.get_user("alice") is None


def test_raw_audio_not_stored_by_default(service, tmp_path):
    service.enroll("alice", good_samples())
    assert not (tmp_path / "raw").exists()


def test_enroll_insufficient_quality_creates_no_user(service, db):
    samples = good_samples(2) + [(np.zeros(SR * 3, np.float32), SR)]
    result = service.enroll("alice", samples)
    assert not result.success
    assert result.valid_samples == 2
    assert "3 are required" in result.message
    assert not result.sample_reports[2]["ok"]
    assert db.get_user("alice") is None


def test_enroll_rejects_invalid_id_and_duplicates(service):
    assert not service.enroll("a b", good_samples()).success
    assert service.enroll("alice", good_samples()).success
    dup = service.enroll("alice", good_samples())
    assert not dup.success and "already exists" in dup.message
    assert service.enroll("alice", good_samples(4), replace_existing=True).valid_samples == 4


def test_enroll_handles_invalid_audio(service):
    bad = np.full(SR, np.nan, dtype=np.float32)
    result = service.enroll("alice", good_samples(2) + [(bad, SR)])
    assert not result.success
    assert "NaN" in result.sample_reports[2]["errors"][0]


def test_raw_audio_research_mode_and_deletion(db, tmp_path):
    settings = Settings(store_raw_audio=True)
    service = EnrollmentService(db, settings, MfccStatsEmbedder(settings), raw_audio_dir=tmp_path / "raw")
    assert service.enroll("alice", good_samples()).success
    user_dir = tmp_path / "raw" / "alice"
    assert len(list(user_dir.glob("*.wav"))) == 3
    assert service.delete_user("alice")
    assert not user_dir.exists()
    assert db.get_user("alice") is None


# --------------------------------------------------------- baseline speaker
def _embed(settings, **kwargs):
    signal = preprocess(synth_voice(**kwargs), SR, settings).signal
    return MfccStatsEmbedder(settings).embed(signal, SR)


def test_baseline_sanity_same_vs_different_synthetic_speaker(settings):
    """Sanity check only: synthetic 'speakers' (different pitch and spectral
    tilt) must score lower than repeats of the same one. This says nothing
    about real-world biometric accuracy."""
    a1 = _embed(settings, f0=110, tilt=1.0, seed=1)
    a2 = _embed(settings, f0=110, tilt=1.0, seed=2)
    b = _embed(settings, f0=210, tilt=2.0, seed=3)
    assert cosine_similarity(a1, a2) > cosine_similarity(a1, b)


def test_verifier_threshold_and_method_check(settings):
    embedder = MfccStatsEmbedder(settings)
    verifier = SpeakerVerifier(embedder, threshold=0.8)
    v = l2_normalize(np.array([1.0, 0.0, 0.0]))
    result = verifier.verify(v, v, embedder.method)
    assert result.passed and np.isclose(result.score, 1.0)
    assert not verifier.verify(v, l2_normalize(np.array([0.0, 1.0, 0.0])), embedder.method).passed
    with pytest.raises(ValueError, match="re-enroll"):
        verifier.verify(v, v, "other_method")


def test_cosine_rejects_bad_input():
    with pytest.raises(ValueError):
        cosine_similarity(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        cosine_similarity(np.zeros(3), np.ones(3))
