"""The eight required authentication scenarios with the REAL LFCC-GMM (at the calibrated A01 threshold)
and the REAL ECAPA-TDNN model, through AppController -> AuthenticationService.

READINESS IN THIS FILE IS TEST-ONLY: synthetic A01 and speaker-validation records are written to a pytest
temporary database (the A01 record's microphone section is a placeholder: the real MIC set has not been
recorded). They make both checks READY so the decision logic can be exercised; they are not results.
The real demo_home is only read (model files copied), never modified.

Recordings: the participants' own microphone recordings (previously examined, docs/a01_scope.md section 11)
and ASVspoof 2019 LA *dev* A01 files, played through a loudspeaker and re-recorded (sprint mic_tests),
plus the dev A01 files themselves. Never the evaluation partition.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from conftest import SR, synth_voice
from voice_auth.audio.preprocessing import load_audio_file
from voice_auth.authentication.authentication_service import DENIED_SPOOF, DENIED_VOICE, FAILED, GRANTED
from voice_auth.gui.controller import AppController

PROJECT = Path(__file__).resolve().parents[1]
DEMO_HOME = PROJECT.parent / "demo_home"
GMM = "heldout_A01-v20261119-173556"
T = 0.1657  # Step 2 output (artifacts/experiments/a01_scope/step2_calibration_*/threshold.json)
MIC = Path(r"D:\VOICEID-MICROPHONE-TEST")
REPLAYS = Path(r"D:\FYP-A2B-EXPERIMENTS\mic_tests")
ASV_DEV = Path(r"C:\datasets\ASVspoof2019\LA\LA\ASVspoof2019_LA_dev\flac")
A01_SOURCES = ("LA_D_1309241", "LA_D_6029082", "LA_D_7928225")
PEOPLE = {"P01_Din": ("participant_01", "din"), "P02_Ummi": ("participant_02", "Ummi"),
          "P03_Abi": ("participant_03", "Abi")}

AVAILABLE = (MIC.is_dir() and REPLAYS.is_dir() and ASV_DEV.is_dir()
             and (DEMO_HOME / "artifacts" / "speaker_ecapa.json").is_file()
             and (DEMO_HOME / "artifacts" / "antispoof_gmm" / GMM / "config.json").is_file())
pytestmark = pytest.mark.skipif(not AVAILABLE, reason="real models, recordings or dataset not available")


def mic(user: str, kind: str, n: int) -> tuple[np.ndarray, int]:
    folder, stem = PEOPLE[user]
    return load_audio_file(MIC / folder / f"{kind} {stem} {n}.wav")


def replay(source: str) -> tuple[np.ndarray, int]:
    return load_audio_file(REPLAYS / f"replay_A01_{source}.wav")


def a01_dev(source: str) -> tuple[np.ndarray, int]:
    return load_audio_file(ASV_DEV / f"{source}.flac")


def make_home(base: Path) -> Path:
    home = base / "home"
    (home / "data").mkdir(parents=True)
    art = home / "artifacts"
    art.mkdir()
    shutil.copy2(DEMO_HOME / "artifacts" / "speaker_ecapa.json", art / "speaker_ecapa.json")
    shutil.copytree(DEMO_HOME / "artifacts" / "antispoof_gmm", art / "antispoof_gmm")
    (art / "antispoof_backend.json").write_text(json.dumps(
        {"backend": "lfcc_gmm", "model_path": f"antispoof_gmm/{GMM}", "llr_threshold": T,
         "note": "TEST COPY in a pytest temporary folder"}), encoding="utf-8")
    return home


def register_test_only(ctl: AppController, mic_section: bool = True, sv: bool = True) -> None:
    db = ctl.db
    assert "pytest" in str(db.db_path).lower() or "tmp" in str(db.db_path).lower(), "temporary databases only"
    metrics = {"scope": "A01", "note": "TEST-ONLY synthetic record",
               "calibration": {"partition": "dev", "attack": "A01", "n": 5452, "threshold": T},
               "dataset": {"threshold": T, "a01_eer": 0.0013, "a01_far": 0.0, "n_spoof": 3413}}
    if mic_section:
        metrics["mic"] = {"threshold": T, "frr": 0.0, "n": 30, "speakers": 5, "note": "TEST-ONLY placeholder"}
    db.register_model("antispoof_lfcc_gmm", GMM, f"antispoof_gmm/{GMM}", metrics=metrics)
    if sv:
        cfg = ctl.models.ecapa_config
        db.register_model("speaker_ecapa_validation", cfg.method, "-", metrics={
            "threshold": cfg.threshold, "source": "TEST-ONLY", "calibration_source": "TEST-ONLY-cal",
            "note": "TEST-ONLY synthetic record", "passed": True,
            "validation": {"far": 0.0, "frr": 0.0, "n_speakers": 20, "n_genuine": 200, "n_impostor": 3800}})


def enroll_unscreened(ctl: AppController) -> None:
    """P01_Din enrolled while anti-spoofing is NOT READY (so the readiness gate is what denies)."""
    result = ctl.enroll("P01_Din", "Din", [mic("P01_Din", "Enrollment", i) for i in (1, 2, 3)])
    assert result.success and not result.screened, result.message


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """Both checks READY (TEST-ONLY records) and the three participants enrolled WITH screening."""
    ctl = AppController(make_home(tmp_path_factory.mktemp("scen")))
    register_test_only(ctl)
    assert ctl.models.antispoof_status().ready and ctl.models.speaker_status().ready
    ctl.models.warm_up_speaker()
    for user in PEOPLE:
        result = ctl.enroll(user, user, [mic(user, "Enrollment", i) for i in (1, 2, 3)])
        assert result.success and result.screened, result.message  # every sample passed the real LFCC-GMM
    yield ctl
    ctl.close()


# 1. genuine user + bona fide recording -> GRANTED
def test_1_genuine_user_bona_fide_is_granted(ready):
    for user in PEOPLE:
        for n in (1, 2, 3):
            r = ready.authenticate(user, *mic(user, "Genuine", n))
            assert r.decision == GRANTED and r.granted, (user, n, r.reason)
            assert r.antispoof_passed and r.antispoof_score >= T and r.antispoof_threshold == T
            assert r.speaker_passed and r.speaker_score >= 0.606


# 2. genuine user's identity + A01 spoof (loudspeaker replay of A01 TTS, and the A01 file itself) -> SPOOF
@pytest.mark.parametrize("source", A01_SOURCES)
def test_2_a01_replay_and_a01_file_are_rejected_as_spoof(ready, source):
    for audio in (replay(source), a01_dev(source)):
        r = ready.authenticate("P01_Din", *audio)
        assert r.decision == DENIED_SPOOF and not r.granted
        assert r.antispoof_score < T and r.speaker_score is None  # speaker check never ran


# 3. impostor (another enrolled person's genuine voice) -> VOICE MISMATCH
def test_3_impostor_with_genuine_recording_is_rejected(ready):
    for claimed in PEOPLE:
        for speaker in PEOPLE:
            if speaker == claimed:
                continue
            r = ready.authenticate(claimed, *mic(speaker, "Genuine", 1))
            assert r.decision == DENIED_VOICE and not r.granted, (claimed, speaker, r.reason)
            assert r.antispoof_passed and r.speaker_score < 0.606


# 4. impostor + spoof -> SPOOF (rejected before any speaker comparison)
def test_4_impostor_with_spoof_is_rejected(ready):
    r = ready.authenticate("P02_Ummi", *replay("LA_D_6029082"))
    assert r.decision == DENIED_SPOOF and r.speaker_score is None


# 5. poor-quality recordings -> denied before any model, asked to record again
@pytest.mark.parametrize("audio", [np.zeros(SR * 3, np.float32),
                                   np.clip(synth_voice() * 40, -1, 1).astype(np.float32),
                                   synth_voice(seconds=0.4)], ids=["silence", "clipped", "too_short"])
def test_5_poor_quality_is_denied_before_any_model(ready, audio):
    r = ready.authenticate("P01_Din", audio, SR)
    assert r.decision == FAILED and r.reason.startswith("poor audio quality")
    assert r.antispoof_score is None and r.speaker_score is None


# 6. missing model files -> NOT READY -> denied
def test_6_missing_model_denies(tmp_path):
    home = make_home(tmp_path)
    (home / "artifacts" / "antispoof_gmm" / GMM / "gmm_spoof_heldout_A01.npz").unlink()
    ctl = AppController(home)
    try:
        enroll_unscreened(ctl)
        register_test_only(ctl)
        r = ctl.authenticate("P01_Din", *mic("P01_Din", "Genuine", 1))
        assert not ctl.models.antispoof_status().ready and r.decision == FAILED and not r.granted
        assert r.reason.startswith("anti-spoofing NOT READY") and "gmm_spoof_heldout_A01.npz" in r.reason
    finally:
        ctl.close()
    home2 = make_home(tmp_path / "b")
    cfg = json.loads((home2 / "artifacts" / "speaker_ecapa.json").read_text(encoding="utf-8"))
    cfg["model_dir"] = str(tmp_path / "no_such_model")
    (home2 / "artifacts" / "speaker_ecapa.json").write_text(json.dumps(cfg), encoding="utf-8")
    ctl = AppController(home2)
    try:
        register_test_only(ctl)
        status = ctl.models.speaker_status()
        assert not status.ready and "not found" in status.message
        enroll = ctl.enroll("P01_Din", "Din", [mic("P01_Din", "Enrollment", i) for i in (1, 2, 3)])
        assert not enroll.success  # no ECAPA model: samples are rejected, nothing is stored
        assert ctl.db.get_user("P01_Din") is None
    finally:
        ctl.close()


# 7. model not READY (no records / dataset-only A01 record / unvalidated speaker threshold) -> denied
@pytest.mark.parametrize("mic_section, sv, needle", [
    (None, None, "anti-spoofing NOT READY"),
    (False, True, "operationally NOT READY"),
    (True, False, "speaker verification NOT READY"),
])
def test_7_not_ready_denies(tmp_path, mic_section, sv, needle):
    ctl = AppController(make_home(tmp_path))
    try:
        enroll_unscreened(ctl)
        if mic_section is not None:
            register_test_only(ctl, mic_section=mic_section, sv=sv)
        r = ctl.authenticate("P01_Din", *mic("P01_Din", "Genuine", 1))
        assert r.decision == FAILED and not r.granted and needle in r.reason
        assert r.antispoof_score is None and r.speaker_score is None
    finally:
        ctl.close()


# 8. database unavailable -> never granted
def test_8_database_unavailable_never_grants(ready, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ready.db, "log_authentication", broken)  # a would-be GRANT that cannot be logged
    r = ready.authenticate("P01_Din", *mic("P01_Din", "Genuine", 1))
    assert not r.granted and r.decision == FAILED and "could not be logged" in r.reason
    monkeypatch.undo()
    monkeypatch.setattr(ready.db, "get_user", broken)  # the user lookup itself fails
    r = ready.authenticate("P01_Din", *mic("P01_Din", "Genuine", 1))
    assert not r.granted and r.decision == FAILED and "internal error" in r.reason


def test_unscreened_enrollment_is_denied_even_when_ready(tmp_path):
    ctl = AppController(make_home(tmp_path))
    try:
        result = ctl.enroll("P01_Din", "Din", [mic("P01_Din", "Enrollment", i) for i in (1, 2, 3)])
        assert result.success and not result.screened  # enrolled while NOT READY
        register_test_only(ctl)
        r = ctl.authenticate("P01_Din", *mic("P01_Din", "Genuine", 1))
        assert r.decision == FAILED and "not anti-spoof screened" in r.reason
    finally:
        ctl.close()


def test_every_attempt_is_logged_without_biometric_data(ready):
    rows = ready.auth_logs(limit=1000)
    assert rows and all(row["decision"] in (GRANTED, DENIED_SPOOF, DENIED_VOICE, FAILED) for row in rows)
    with sqlite3.connect(ready.db.db_path) as c:
        columns = [r[1] for r in c.execute("PRAGMA table_info(auth_logs)")]
    assert not any(k in " ".join(columns).lower() for k in ("embedding", "audio", "template"))
