"""End-to-end authentication with BOTH real models (LFCC-GMM anti-spoofing + ECAPA-TDNN).

The full application path is used: ``AppController`` -> ``AuthenticationService`` -> the real
``ModelManager`` with the real LFCC-GMM package and the real ECAPA worker, pinned in the temporary
copy to the 2026-11-25 thresholds (LLR 0.0, ECAPA 0.606), on the participants' real microphone recordings.

SAFETY: production readiness is never changed. The demo data folder is only READ: its model
selection files and LFCC-GMM package are copied into a pytest temporary folder, with a NEW empty
database. Where a test needs anti-spoofing READY, a calibration/evaluation record is written ONLY
into that temporary database (``register_test_only``). It is synthetic, marked TEST-ONLY, and
says nothing about the model's real performance. The real demo database never has such a record,
so the real application stays NOT READY and denies every attempt (checked here too).

Also covered without the real models: the plain-language explanations, and that the diagnostic
trace can never grant or change a decision.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from tests.conftest import SR, synth_voice  # noqa: E402
from voice_auth.audio.preprocessing import load_audio_file  # noqa: E402
from voice_auth.authentication.authentication_service import (  # noqa: E402
    DENIED_MESSAGE,
    DENIED_SPOOF,
    DENIED_VOICE,
    FAILED,
    GRANTED,
    AuthResult,
)
from voice_auth.gui.controller import TRACE_LABEL, AppController, PipelineTrace, trace_applies  # noqa: E402
from voice_auth.models import gmm_antispoof as g  # noqa: E402
from voice_auth.models.antispoof_diagnostic import BONAFIDE, SPOOF, DiagnosticResult  # noqa: E402
from voice_auth.models.speaker_diagnostic import MATCH, NO_MATCH, SpeakerDiagnosticResult  # noqa: E402

REAL_PY = Path(r"D:\ECAPA-ENV\Scripts\python.exe")
REAL_SETUP = Path(r"D:\ECAPA-MODELS\SETUP_RECORD.json")
MIC = Path(r"D:\VOICEID-MICROPHONE-TEST")
ASV = Path(r"C:\datasets\ASVspoof2019\LA\LA")
DEMO_HOME = Path(__file__).resolve().parents[2] / "demo_home"
GMM_VERSION = "heldout_A01-v20261119-173556"
# ASVspoof 2019 LA *dev* partition only (never eval): a strongly detected and a known-missed attack.
DEV_SPOOF_A02 = ASV / "ASVspoof2019_LA_dev" / "flac" / "LA_D_1017803.flac"   # A02, LLR about -5.1
DEV_SPOOF_A04 = ASV / "ASVspoof2019_LA_dev" / "flac" / "LA_D_1006800.flac"   # A04, LLR about +0.98

PARTICIPANTS = {"P01_Din": ("participant_01", "din"), "P02_Ummi": ("participant_02", "Ummi"),
                "P03_Abi": ("participant_03", "Abi")}

AVAILABLE = (REAL_PY.is_file() and REAL_SETUP.is_file() and MIC.is_dir()
             and (DEMO_HOME / "artifacts" / "speaker_ecapa.json").is_file()
             and (DEMO_HOME / "artifacts" / "antispoof_gmm" / GMM_VERSION / "config.json").is_file())
SKIP_REASON = "real ECAPA environment, LFCC-GMM package or microphone recordings not available"
real = pytest.mark.skipif(not AVAILABLE, reason=SKIP_REASON)


def register_test_only(db, threshold: float = 0.0, ecapa=None) -> None:
    """TEST-ONLY READY records, written into a pytest TEMPORARY database (never the demo database).

    The numbers are synthetic placeholders that satisfy the readiness rules; they are not results.
    With ``ecapa`` (an EcapaConfig) a TEST-ONLY speaker validation record is written as well.
    """
    assert "pytest" in str(db.db_path).lower() or "tmp" in str(db.db_path).lower(), "temporary databases only"
    metrics = {"calibration": {"partition": "dev", "n": 1, "threshold": threshold, "note": "TEST-ONLY"},
               "eval": {"n": 1, "threshold": threshold, "eer": 0.0, "note": "TEST-ONLY synthetic record"}}
    db.register_model(g.GMM_MODEL_NAME, GMM_VERSION, f"antispoof_gmm/{GMM_VERSION}", metrics=metrics)
    if ecapa is not None:
        db.register_model("speaker_ecapa_validation", ecapa.method, "-", metrics={
            "threshold": ecapa.threshold, "source": "TEST-ONLY", "calibration_source": "TEST-ONLY-cal",
            "note": "TEST-ONLY synthetic record", "passed": True,
            "validation": {"far": 0.0, "frr": 0.0, "n_speakers": 20, "n_genuine": 200, "n_impostor": 3800}})


def mic(user: str, kind: str, n: int) -> Path:
    folder, stem = PARTICIPANTS[user]
    return MIC / folder / f"{kind} {stem} {n}.wav"


def db_rows(path: Path) -> dict[str, list]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: c.execute(f"SELECT * FROM {t}").fetchall() for t in tables}


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    """A temporary home with the REAL model files (copied) and a NEW empty database."""
    if not AVAILABLE:
        pytest.skip(SKIP_REASON)
    home = tmp_path_factory.mktemp("e2e") / "home"
    (home / "data").mkdir(parents=True)
    artifacts = home / "artifacts"
    artifacts.mkdir()
    for name in ("antispoof_backend.json", "speaker_ecapa.json"):
        shutil.copy2(DEMO_HOME / "artifacts" / name, artifacts / name)
    shutil.copytree(DEMO_HOME / "artifacts" / "antispoof_gmm", artifacts / "antispoof_gmm")
    # These decision-logic tests were written for the 2026-11-25 configuration (LLR 0.0, ECAPA 0.606).
    # Since 2026-11-27 the live values are 0.1657 / 0.4373 (tests/test_scenarios.py covers those); the
    # TEMPORARY copy is pinned to the old values so these checks keep their meaning.
    backend = json.loads((artifacts / "antispoof_backend.json").read_text(encoding="utf-8"))
    backend["llr_threshold"] = 0.0
    (artifacts / "antispoof_backend.json").write_text(json.dumps(backend), encoding="utf-8")
    ecapa = json.loads((artifacts / "speaker_ecapa.json").read_text(encoding="utf-8"))
    ecapa["threshold"] = 0.606
    (artifacts / "speaker_ecapa.json").write_text(json.dumps(ecapa), encoding="utf-8")
    ctl = AppController(home)
    assert ctl.models.ecapa_active() and ctl.models.speaker_threshold() == pytest.approx(0.606)
    ctl.models.warm_up_speaker()
    yield ctl
    ctl.close()


# ----------------------------------------------------------------- 1. NOT READY (real models)
@real
def test_1_not_ready_denies_with_explanation_and_diagnostic_trace(system):
    ctl = system
    status = {s.title: s for s in ctl.status()}
    assert not status["Anti-spoofing"].ready and "UNCALIBRATED" in status["Anti-spoofing"].message
    assert not status["Speaker verification"].ready  # 2026-11-27: threshold NOT VALIDATED (held-out FRR 12%)
    for user in PARTICIPANTS:  # enrollment works while NOT READY, but is UNSCREENED
        result = ctl.enroll(user, user, [load_audio_file(mic(user, "Enrollment", i)) for i in (1, 2, 3)])
        assert result.success and not result.screened
    result, trace = ctl.authenticate_with_trace("P01_Din", *load_audio_file(mic("P01_Din", "Genuine", 1)))
    assert not result.granted and result.decision == FAILED and result.reason.startswith("anti-spoofing NOT READY")
    assert result.antispoof_score is None and result.speaker_score is None  # nothing scored for the decision
    # Diagnostic trace: both real models analysed the SAME recording, labelled, decision untouched.
    assert isinstance(trace, PipelineTrace) and trace.label == TRACE_LABEL
    assert trace.antispoof.label == BONAFIDE and trace.antispoof.llr == pytest.approx(0.6072, abs=1e-3)
    assert trace.antispoof.threshold == 0.0 and trace.antispoof.threshold_status == "UNCALIBRATED"
    assert trace.speaker.label == MATCH and trace.speaker.score == pytest.approx(0.769, abs=2e-3)
    assert trace.speaker.threshold == pytest.approx(0.606)
    (log,) = ctl.auth_logs(limit=5)  # exactly one log row: the trace writes nothing
    assert log["decision"] == FAILED and log["id"] == result.log_id


# ----------------------------------------------------------------- 2. READY in the temp database only
@real
def test_2_unscreened_enrollment_must_re_enroll_after_readiness(system):
    ctl = system
    register_test_only(ctl.db, ecapa=ctl.models.ecapa_config)
    assert ctl.models.antispoof_status().ready  # READY only because of the TEST-ONLY record above
    result, trace = ctl.authenticate_with_trace("P01_Din", *load_audio_file(mic("P01_Din", "Genuine", 1)))
    assert not result.granted and "not anti-spoof screened" in result.reason and trace is None
    for user in PARTICIPANTS:  # re-enroll: now every enrollment sample is screened by the real LFCC-GMM
        result = ctl.enroll(user, user, [load_audio_file(mic(user, "Enrollment", i)) for i in (1, 2, 3)],
                            replace_existing=True)
        assert result.success and result.screened, result.message


@real
def test_3_genuine_speaker_is_granted(system):
    result, trace = system.authenticate_with_trace("P01_Din", *load_audio_file(mic("P01_Din", "Genuine", 1)))
    assert result.decision == GRANTED and result.granted and trace is None
    assert result.antispoof_passed is True and result.antispoof_threshold == 0.0
    assert result.antispoof_score == pytest.approx(0.6072, abs=1e-3)
    assert result.speaker_passed is True and result.speaker_threshold == pytest.approx(0.606)
    assert result.speaker_score == pytest.approx(0.769, abs=2e-3)


@real
def test_4_wrong_speaker_is_denied_voice_mismatch(system):
    result, _ = system.authenticate_with_trace("P01_Din", *load_audio_file(mic("P02_Ummi", "Genuine", 1)))
    assert result.decision == DENIED_VOICE and not result.granted
    assert result.antispoof_passed is True and result.speaker_passed is False
    assert result.speaker_score < 0.606


@real
@pytest.mark.skipif(not DEV_SPOOF_A02.is_file(), reason="ASVspoof 2019 LA dev partition not available")
def test_5_spoof_is_denied_before_the_speaker_check(system):
    result, trace = system.authenticate_with_trace("P01_Din", *load_audio_file(DEV_SPOOF_A02))
    assert result.decision == DENIED_SPOOF and not result.granted and trace is None
    assert result.antispoof_passed is False and result.antispoof_score < -4.0
    assert result.speaker_score is None and "speaker check not run" in result.reason


@real
@pytest.mark.skipif(not DEV_SPOOF_A04.is_file(), reason="ASVspoof 2019 LA dev partition not available")
def test_6_known_limitation_a04_spoof_passes_anti_spoofing_but_not_the_voice(system):
    """Documents a real weakness: this A04 dev spoof is accepted as bona fide at LLR 0, so only the
    speaker check (a different speaker) stops it. Not a pass condition to rely on."""
    result, _ = system.authenticate_with_trace("P01_Din", *load_audio_file(DEV_SPOOF_A04))
    assert result.antispoof_passed is True and result.antispoof_score > 0.0
    assert result.decision == DENIED_VOICE and not result.granted


@real
@pytest.mark.parametrize("audio", [np.zeros(SR * 3, np.float32),                            # silence
                                   np.clip(synth_voice(seed=1) * 40, -1, 1).astype(np.float32),  # clipped
                                   synth_voice(seconds=0.3, seed=2)],                         # too short
                         ids=["silence", "clipped", "too_short"])
def test_7_poor_quality_audio_is_denied_before_any_model(system, audio):
    result, trace = system.authenticate_with_trace("P01_Din", audio, SR)
    assert result.decision == FAILED and result.reason.startswith("poor audio quality") and trace is None
    assert result.antispoof_score is None and result.speaker_score is None


@real
def test_8_all_27_real_trials(system):
    """Every genuine recording against every enrolled user: granted only for the true speaker."""
    outcomes = {}
    for claimed in PARTICIPANTS:
        for speaker in PARTICIPANTS:
            for n in (1, 2, 3):
                result = system.authenticate(claimed, *load_audio_file(mic(speaker, "Genuine", n)))
                assert result.antispoof_passed is True, (speaker, n, result.reason)
                outcomes[(claimed, speaker, n)] = result
                assert result.granted == (claimed == speaker), (claimed, speaker, n, result.reason)
                assert result.decision == (GRANTED if claimed == speaker else DENIED_VOICE)
    genuine = [r.speaker_score for (c, s, _), r in outcomes.items() if c == s]
    impostor = [r.speaker_score for (c, s, _), r in outcomes.items() if c != s]
    assert len(genuine) == 9 and len(impostor) == 18 and min(genuine) > 0.606 > max(impostor)


@real
def test_9_every_attempt_was_logged_and_templates_intact(system):
    logs = system.auth_logs(limit=1000)
    assert len(logs) == 1 + 1 + 1 + 1 + 1 + 1 + 3 + 27  # tests 1-8, one row per attempt
    assert sum(r["decision"] == GRANTED for r in logs) == 1 + 9
    for user in PARTICIPANTS:
        assert system.db.get_speaker_template(user, system.models.ecapa_method()) is not None


# ----------------------------------------------------------------- 10. production stays NOT READY
@real
def test_10_real_demo_data_is_not_ready_and_unchanged(tmp_path):
    """A copy of the REAL demo data: anti-spoofing is only Dataset A01 READY (no microphone validation),
    so every attempt is still denied NOT READY."""
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    shutil.copy2(DEMO_HOME / "data" / "voice_auth.db", home / "data" / "voice_auth.db")
    shutil.copytree(DEMO_HOME / "artifacts", home / "artifacts")
    before = db_rows(home / "data" / "voice_auth.db")
    ctl = AppController(home)
    try:
        status = ctl.models.antispoof_status()
        assert not status.ready and "operationally NOT READY" in status.message  # no microphone validation
        result, trace = ctl.authenticate_with_trace("P01_Din", *load_audio_file(mic("P01_Din", "Genuine", 1)))
        assert not result.granted and result.reason.startswith("anti-spoofing NOT READY")
        assert trace is not None and trace.antispoof.label == BONAFIDE  # diagnostic only
    finally:
        ctl.close()
    after = db_rows(home / "data" / "voice_auth.db")
    logged = ("auth_logs", "sqlite_sequence")  # the one new log row (and SQLite's id counter for it)
    assert {t: rows for t, rows in after.items() if t not in logged} == \
           {t: rows for t, rows in before.items() if t not in logged}
    assert after["auth_logs"][:len(before["auth_logs"])] == before["auth_logs"]
    assert len(after["auth_logs"]) == len(before["auth_logs"]) + 1  # only the denied attempt


# ----------------------------------------------------------------- explanations (no models needed)
def _result(**kw) -> AuthResult:
    base = dict(decision=FAILED, reason="", claimed_user_id="u")
    base.update(kw)
    return AuthResult(**base)


@pytest.mark.parametrize("kw, expected", [
    (dict(decision=GRANTED, reason="both checks passed", antispoof_passed=True, speaker_passed=True),
     "accepted as live speech and the voice matched"),
    (dict(reason="anti-spoofing NOT READY: LFCC-GMM ... UNCALIBRATED"), "anti-spoofing check is NOT READY"),
    (dict(reason="speaker verification NOT READY: x"), "speaker verification check is NOT READY"),
    (dict(reason="unknown user"), "not registered or has no voice enrollment"),
    (dict(reason="user has no enrollment"), "not registered or has no voice enrollment"),
    (dict(reason="invalid user ID: bad"), "user ID is not valid"),
    (dict(reason="enrollment was not anti-spoof screened; the user must re-enroll"), "must enroll again"),
    (dict(reason="poor audio quality: too short"), "could not be used"),
    (dict(decision=DENIED_SPOOF, reason="anti-spoofing score -1 < threshold 0", antispoof_passed=False),
     "not accepted as live speech"),
    (dict(decision=DENIED_VOICE, reason="ECAPA speaker score 0.1 < threshold 0.606", antispoof_passed=True,
          speaker_passed=False), "did not match"),
    (dict(reason="no ecapa template for the current enrollment; the user must re-enroll"), "must enroll again"),
    (dict(reason="internal error: boom"), "system error"),
    (dict(decision=GRANTED, reason="both checks passed", antispoof_passed=True, speaker_passed=None),
     "system error"),  # a grant without two passed checks is never explained as success
])
def test_explanations(kw, expected):
    from voice_auth.gui.voiceid import auth_view, explanation

    result = _result(**kw)
    assert expected in explanation(result)
    view = auth_view(result)
    assert view.explanation == explanation(result)
    if not view.granted:
        assert view.message == DENIED_MESSAGE and view.headline == "ACCESS DENIED"


# ----------------------------------------------------------------- the trace can never grant
def _trace(llr=2.0, score=0.99) -> PipelineTrace:
    return PipelineTrace(DiagnosticResult(source="s", label=BONAFIDE, llr=llr, threshold=0.0),
                         SpeakerDiagnosticResult(source="s", user_id="u", label=MATCH, score=score, threshold=0.606))


def test_trace_applies_only_to_not_ready_denials():
    assert trace_applies(_result(reason="anti-spoofing NOT READY: x"))
    for kw in (dict(reason="unknown user"), dict(reason="poor audio quality: x"),
               dict(reason="speaker verification NOT READY: x"),
               dict(decision=DENIED_SPOOF, reason="anti-spoofing score"),
               dict(decision=GRANTED, reason="anti-spoofing NOT READY", antispoof_passed=True, speaker_passed=True)):
        assert not trace_applies(_result(**kw))


def test_trace_never_changes_the_decision(tmp_path, monkeypatch):
    """Even a trace saying BONAFIDE + MATCH leaves the engine's denial untouched (same object)."""
    ctl = AppController(tmp_path / "home")
    assert ctl.enroll("erin", "Erin", [(synth_voice(seed=i), SR) for i in range(3)]).success
    engine_result = {}

    def authenticate(*a):
        engine_result["r"] = AuthResult(decision=FAILED, reason="anti-spoofing NOT READY: test", claimed_user_id="erin")
        return engine_result["r"]

    monkeypatch.setattr(ctl, "authenticate", authenticate)
    monkeypatch.setattr(ctl, "pipeline_trace", lambda *a: _trace())
    result, trace = ctl.authenticate_with_trace("erin", synth_voice(seed=9), SR)
    assert result is engine_result["r"] and not result.granted and trace.antispoof.label == BONAFIDE
    from voice_auth.gui.voiceid import auth_view

    view = auth_view(result)
    assert not view.granted and view.headline == "ACCESS DENIED"


def test_trace_failure_is_ignored_and_the_denial_kept(tmp_path, monkeypatch):
    ctl = AppController(tmp_path / "home")

    def broken(*a):
        raise RuntimeError("diagnostic exploded")

    monkeypatch.setattr(ctl, "authenticate",
                        lambda *a: AuthResult(decision=FAILED, reason="anti-spoofing NOT READY: t", claimed_user_id="u"))
    monkeypatch.setattr(ctl, "pipeline_trace", broken)
    result, trace = ctl.authenticate_with_trace("u", synth_voice(seed=9), SR)
    assert trace is None and not result.granted and result.reason.startswith("anti-spoofing NOT READY")


def test_trace_rows_are_labelled_and_mention_spoof_rule():
    from voice_auth.gui.voiceid import TRACE_NOTE, trace_rows

    rows = trace_rows(_trace())
    assert "LLR +2.0000: BONAFIDE at threshold 0" in rows["antispoof"]
    assert "score +0.9900: MATCH at threshold 0.606" in rows["speaker"] and rows["note"] == TRACE_NOTE
    spoof = PipelineTrace(DiagnosticResult(source="s", label=SPOOF, llr=-3.0, threshold=0.0),
                          SpeakerDiagnosticResult(source="s", user_id="u", label=NO_MATCH, score=0.1, threshold=0.606))
    assert "speaker check would not run" in trace_rows(spoof)["note"]
