"""Tests for the EXPERIMENTAL ECAPA-TDNN speaker method.

Fast tests use fakes (a fake worker script speaking the real protocol, fake models,
temporary databases). The ``real`` tests use the installed ECAPA environment and model
(D:\\ECAPA-ENV, D:\\ECAPA-MODELS) and the participants' microphone recordings, read only;
they are skipped when those are absent. Anti-spoofing is replaced by a clearly named
test stand-in where a READY detector is needed, because the real one is NOT READY.
Passing shows the integration is correct, NOT that the system is secure.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.authentication.authentication_service import (
    DENIED_SPOOF,
    DENIED_VOICE,
    FAILED,
    GRANTED,
    AuthenticationService,
)
from voice_auth.authentication.enrollment_service import EnrollmentService
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseError, DatabaseManager
from voice_auth.models.antispoof_model import AntiSpoofResult, ModelNotReadyError
from voice_auth.models.ecapa_speaker import (
    ECAPA_CONFIG,
    EcapaConfig,
    EcapaEmbedder,
    EcapaError,
    EcapaWorker,
    ManagedEcapaEmbedder,
    ecapa_method,
    load_ecapa_config,
)
from voice_auth.models.model_manager import ModelManager, ModelStatus
from voice_auth.models.speaker_diagnostic import NOT_SCORED, run_speaker_diagnostic
from voice_auth.models.speaker_verification import MfccStatsEmbedder, l2_normalize

REV = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
METHOD = ecapa_method(REV)
REAL_PY = Path(r"D:\ECAPA-ENV\Scripts\python.exe")
REAL_MODEL = Path(r"D:\ECAPA-MODELS\spkrec-ecapa-voxceleb")
REAL_SETUP = Path(r"D:\ECAPA-MODELS\SETUP_RECORD.json")
MIC = Path(r"D:\VOICEID-MICROPHONE-TEST")
MIC_RESULTS = Path(r"D:\FYP-LFCC-INTEGRATION\ecapa_mic3_20261124-212205\results.json")
DEMO_HOME = Path(__file__).resolve().parents[2] / "demo_home"
real = pytest.mark.skipif(not (REAL_PY.is_file() and REAL_SETUP.is_file() and MIC.is_dir()),
                          reason="ECAPA environment, model or microphone recordings not available")

# ----------------------------------------------------------------- fake worker
FAKE_WORKER = r'''
import json, sys, time
import numpy as np
mode = sys.argv[sys.argv.index("--model-dir") + 1].rsplit("_", 1)[-1]
out = sys.stdout.buffer
def send(o): out.write(("ECAPA1 " + json.dumps(o) + "\n").encode()); out.flush()
if mode == "notready":
    send({"ready": False, "error": "cannot load"}); sys.exit(2)
if mode == "silent":
    time.sleep(30); sys.exit(0)
out.write(b"some library noise on stdout\n")
send({"ready": True, "weights_match_checkpoint": True, "torch": "fake", "speechbrain": "fake"})
while True:
    line = sys.stdin.buffer.readline()
    if not line.strip():
        sys.exit(0)
    h = json.loads(line)
    x = np.frombuffer(sys.stdin.buffer.read(4 * h["samples"]), "<f4")
    if mode == "crash":
        sys.exit(9)
    if mode == "hang":
        time.sleep(30)
    if mode == "garbage":
        out.write(b"ECAPA1 not json\n"); out.flush(); continue
    if mode == "wrongdim":
        send({"id": h["id"], "ok": True, "embedding": [1.0, 2.0]}); continue
    if mode == "nan":
        send({"id": h["id"], "ok": True, "embedding": [float("nan")] * 192}); continue
    spec = np.abs(np.fft.rfft(x, 4096))[:192] + 1e-3
    send({"id": h["id"], "ok": True, "embedding": spec.tolist()})
'''


def make_package(tmp_path: Path, mode: str = "ok") -> tuple[Path, dict[str, str]]:
    model_dir = tmp_path / f"model_{mode}"
    model_dir.mkdir()
    files = {}
    for name in ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt"):
        (model_dir / name).write_bytes(f"fake {name}".encode())
        import hashlib
        files[name] = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
    return model_dir, files


def fake_config(tmp_path: Path, mode: str = "ok", **over) -> EcapaConfig:
    model_dir, files = make_package(tmp_path, mode)
    values = dict(python=Path(sys.executable), model_dir=model_dir, savedir=tmp_path / "savedir",
                  model="test/fake", revision=REV, threshold=0.6, threshold_source="test", files=files,
                  start_timeout_s=10.0, request_timeout_s=3.0)
    values.update(over)
    return EcapaConfig(**values)


def fake_worker(tmp_path: Path, mode: str = "ok", **over) -> EcapaWorker:
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")
    return EcapaWorker(fake_config(tmp_path, mode, **over), tmp_path / "worker.log", script=script)


def write_selection(artifacts: Path, cfg: EcapaConfig | None = None, **raw_over) -> Path:
    artifacts.mkdir(parents=True, exist_ok=True)
    raw = {"kind": "speaker_ecapa", "enabled": True, "model": "test/fake", "revision": REV, "threshold": 0.606,
           "threshold_source": "test", "python": str(cfg.python) if cfg else sys.executable,
           "model_dir": str(cfg.model_dir) if cfg else str(artifacts / "none"),
           "savedir": str(cfg.savedir) if cfg else str(artifacts / "sd"),
           "files": cfg.files if cfg else {n: "0" * 64 for n in ("hyperparams.yaml", "embedding_model.ckpt",
                                                                    "mean_var_norm_emb.ckpt")}}
    raw.update(raw_over)
    path = artifacts / ECAPA_CONFIG
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


# ----------------------------------------------------------------- worker / embedder
def test_fake_worker_round_trip_normalised_and_deterministic(tmp_path):
    worker = fake_worker(tmp_path)
    try:
        emb = EcapaEmbedder(worker.config, worker)
        a = emb.embed(synth_voice(seed=1), SR)
        b = emb.embed(synth_voice(seed=1), SR)
        assert a.shape == (192,) and a.dtype == np.float32
        assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5 and np.allclose(a, b)
        assert emb.method == METHOD and worker.running and worker.info["ready"] is True
    finally:
        worker.close()
    assert not worker.running


@pytest.mark.parametrize("mode,needle", [("crash", "stopped"), ("garbage", "malformed"), ("hang", "did not answer"),
                                          ("wrongdim", "invalid embedding"), ("nan", "invalid embedding")])
def test_worker_failures_raise_ecapa_error(tmp_path, mode, needle):
    worker = fake_worker(tmp_path, mode)
    try:
        with pytest.raises(EcapaError, match=needle):
            EcapaEmbedder(worker.config, worker).embed(synth_voice(), SR)
    finally:
        worker.close()


def test_worker_restarts_after_failure(tmp_path):
    worker = fake_worker(tmp_path, "crash")
    emb = EcapaEmbedder(worker.config, worker)
    with pytest.raises(EcapaError):
        emb.embed(synth_voice(), SR)
    assert not worker.running and worker.last_error
    with pytest.raises(EcapaError):  # restarted, fails again: still an error, never a vector
        emb.embed(synth_voice(), SR)
    worker.close()


@pytest.mark.parametrize("mode,needle", [("notready", "could not load"), ("silent", "did not answer")])
def test_worker_start_failures(tmp_path, mode, needle):
    worker = fake_worker(tmp_path, mode, start_timeout_s=2.0)
    with pytest.raises(EcapaError, match=needle):
        worker.start()
    assert not worker.running
    worker.close()


def test_missing_python_is_an_error(tmp_path):
    worker = fake_worker(tmp_path, python=tmp_path / "nope" / "python.exe")
    with pytest.raises(EcapaError, match="Cannot start"):
        worker.start()


@pytest.mark.parametrize("signal,sr,needle", [(np.zeros(0, np.float32), SR, "empty"),
                                              (np.full(100, np.nan, np.float32), SR, "not finite"),
                                              (np.ones(100, np.float32), 8000, "16000")])
def test_embedder_rejects_bad_input_without_calling_worker(tmp_path, signal, sr, needle):
    worker = fake_worker(tmp_path)
    with pytest.raises(EcapaError, match=needle):
        EcapaEmbedder(worker.config, worker).embed(signal, sr)
    assert not worker.running  # never started for invalid input


# ----------------------------------------------------------------- selection / readiness
def test_absent_or_disabled_selection_keeps_mfcc(tmp_path, db, settings):
    manager = ModelManager(db, tmp_path / "artifacts", settings)
    assert not manager.ecapa_active() and manager.speaker_template_embedders() == []
    assert manager.speaker_threshold() == settings.speaker_threshold
    assert manager.speaker_status().name == MfccStatsEmbedder.method
    write_selection(tmp_path / "artifacts", enabled=False)
    assert not ModelManager(db, tmp_path / "artifacts", settings).ecapa_active()


@pytest.mark.parametrize("raw_over", [{"kind": "other"}, {"threshold": 1.5}, {"threshold": "0.6"},
                                      {"threshold": True}, {"revision": "abc"}, {"python": "relative.exe"},
                                      {"files": {"hyperparams.yaml": "0" * 64}}])
def test_invalid_selection_is_not_ready_without_fallback(tmp_path, db, settings, raw_over):
    write_selection(tmp_path / "a", **raw_over)
    manager = ModelManager(db, tmp_path / "a", settings)
    status = manager.speaker_status()
    assert manager.ecapa_active() and not status.ready and "configuration invalid" in status.message
    with pytest.raises(ModelNotReadyError):
        manager.ecapa_embedder()
    assert manager.speaker_threshold_text().startswith("n/a")


def test_unreadable_selection_is_not_ready(tmp_path, db, settings):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / ECAPA_CONFIG).write_text("{broken", encoding="utf-8")
    assert not ModelManager(db, tmp_path / "a", settings).speaker_status().ready


def register_validation(db, cfg, **over):
    """A held-out validation record (docs/sv_scope.md) for ``cfg``. TEST-ONLY, temporary databases only."""
    assert "pytest" in str(db.db_path).lower() or "tmp" in str(db.db_path).lower(), "temporary databases only"
    metrics = {"threshold": cfg.threshold, "source": "librispeech_test_clean_heldout20",
               "calibration_source": cfg.threshold_source or "cal", "note": "TEST-ONLY synthetic record",
               "validation": {"far": 0.0, "frr": 0.02, "n_speakers": 20, "n_genuine": 200, "n_impostor": 3800},
               "passed": True}
    for key, value in over.items():
        if key in metrics["validation"]:
            metrics["validation"][key] = value
        else:
            metrics[key] = value
    db.register_model("speaker_ecapa_validation", cfg.method, "-", metrics=metrics)


def test_verified_package_without_validation_is_not_ready(tmp_path, db, settings):
    cfg = fake_config(tmp_path)
    write_selection(tmp_path / "a", cfg)
    manager = ModelManager(db, tmp_path / "a", settings)
    status = manager.speaker_status()
    assert not status.ready and "NOT VALIDATED" in status.message and "files verified" in status.message
    assert "NOT VALIDATED" in manager.speaker_threshold_text() and manager.speaker_threshold() == 0.606


def test_passing_heldout_validation_makes_ecapa_ready(tmp_path, db, settings):
    cfg = fake_config(tmp_path)
    write_selection(tmp_path / "a", cfg)
    manager = ModelManager(db, tmp_path / "a", settings)
    register_validation(db, manager.ecapa_config)
    status = manager.speaker_status()
    assert status.ready and status.calibrated and "validated on 20 held-out speakers" in status.message
    assert "validated on held-out" in manager.speaker_threshold_text()


@pytest.mark.parametrize("over, reason", [
    ({"frr": 0.12}, "V2"),                       # the real 2026-11-27 held-out result at 0.606
    ({"far": 0.02}, "V1"),
    ({"n_speakers": 10}, "V3"),
    ({"threshold": 0.5}, "was not validated"),
    ({"source": "same", "calibration_source": "same"}, "other than the calibration"),
])
def test_failing_or_mismatched_validation_is_not_ready(tmp_path, db, settings, over, reason):
    cfg = fake_config(tmp_path)
    write_selection(tmp_path / "a", cfg)
    manager = ModelManager(db, tmp_path / "a", settings)
    register_validation(db, manager.ecapa_config, **over)
    status = manager.speaker_status()
    assert not status.ready and reason in status.message


def test_altered_model_file_is_not_ready(tmp_path, db, settings):
    cfg = fake_config(tmp_path)
    write_selection(tmp_path / "a", cfg)
    (cfg.model_dir / "embedding_model.ckpt").write_bytes(b"tampered")
    manager = ModelManager(db, tmp_path / "a", settings)
    assert not manager.speaker_status().ready and "SHA-256" in manager.speaker_status().message
    with pytest.raises(ModelNotReadyError):
        manager.ecapa_embedder()
    with pytest.raises(EcapaError, match="unavailable"):
        ManagedEcapaEmbedder(manager).embed(synth_voice(), SR)


def test_wrong_pipeline_rate_is_not_ready(tmp_path, db):
    cfg = fake_config(tmp_path)
    write_selection(tmp_path / "a", cfg)
    assert not ModelManager(db, tmp_path / "a", Settings(sample_rate=8000)).speaker_status().ready


# ----------------------------------------------------------------- database
def test_templates_table_is_additive_and_idempotent(db):
    assert not db.has_speaker_templates_table()
    assert db.ensure_speaker_templates_table() is True
    assert db.ensure_speaker_templates_table() is False
    with sqlite3.connect(db.db_path) as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1


def test_templates_saved_atomically_and_follow_the_enrollment(db):
    db.ensure_speaker_templates_table()
    db.add_user("alice")
    v1, ec = l2_normalize(np.ones(38)), l2_normalize(np.arange(1, 193, dtype=float))
    db.save_enrollment("alice", v1, "mfcc_stats_v1", 3, 0.9, {}, extra_templates=[(METHOD, ec, 0.7)])
    rec = db.get_speaker_template("alice", METHOD)
    assert rec is not None and np.allclose(rec.embedding, ec) and rec.consistency == 0.7
    assert db.get_enrollment("alice").embedding_method == "mfcc_stats_v1"  # MFCC template kept
    db.save_enrollment("alice", v1, "mfcc_stats_v1", 3)  # re-enrolment without ECAPA: old template gone
    assert db.get_speaker_template("alice", METHOD) is None
    db.save_enrollment("alice", v1, "mfcc_stats_v1", 3, extra_templates=[(METHOD, ec, None)])
    db.delete_user("alice")
    with sqlite3.connect(db.db_path) as c:
        assert c.execute("SELECT COUNT(*) FROM speaker_templates").fetchone()[0] == 0


def test_template_without_table_or_bad_values_is_refused(db):
    db.add_user("bob")
    v1 = l2_normalize(np.ones(38))
    db.save_enrollment("bob", v1, "mfcc_stats_v1", 3)
    with pytest.raises(DatabaseError, match="does not exist"):
        db.save_enrollment("bob", v1, "mfcc_stats_v1", 3, extra_templates=[(METHOD, np.ones(192), None)])
    assert db.get_enrollment("bob") is not None and db.get_speaker_template("bob", METHOD) is None
    db.ensure_speaker_templates_table()
    with pytest.raises(DatabaseError, match="non-finite"):
        db.save_enrollment("bob", v1, "mfcc_stats_v1", 3, extra_templates=[(METHOD, np.full(192, np.nan), None)])


def test_corrupt_template_is_detected(db):
    db.ensure_speaker_templates_table()
    db.add_user("carol")
    db.save_enrollment("carol", l2_normalize(np.ones(38)), "mfcc_stats_v1", 3,
                       extra_templates=[(METHOD, l2_normalize(np.ones(192)), None)])
    with sqlite3.connect(db.db_path) as c:
        c.execute("UPDATE speaker_templates SET embedding_dim = 191")
    with pytest.raises(DatabaseError, match="Corrupt"):
        db.get_speaker_template("carol", METHOD)


# ----------------------------------------------------------------- enrollment / authentication (fakes)
class VecEmbedder:
    def __init__(self, vec, method=METHOD, fail_on=()):
        self.vec, self.method, self.fail_on, self.calls = l2_normalize(np.asarray(vec, float)), method, fail_on, 0

    def embed(self, signal, sample_rate):
        self.calls += 1
        if self.calls in self.fail_on:
            raise EcapaError("fake worker failure")
        if isinstance(self.vec, Exception):
            raise self.vec
        return self.vec


class StandInDetector:
    """TEST STAND-IN for a READY anti-spoofing model (the real one is NOT READY)."""
    version = "test-stand-in"

    def __init__(self, passed=True):
        self.passed, self.calls = passed, 0

    def predict(self, signal, sample_rate, settings, threshold=None):
        self.calls += 1
        return AntiSpoofResult(0.9 if self.passed else 0.1, 0.5, self.passed, "x", 1, self.version)


class EcapaModels:
    """Fake ModelManager with ECAPA selected."""

    def __init__(self, embedder, detector=None, antispoof_ready=True, speaker_ready=True, threshold=0.606):
        self.embedder, self.detector = embedder, detector or StandInDetector()
        self.antispoof_ready, self.speaker_ready, self.threshold = antispoof_ready, speaker_ready, threshold

    def antispoof_status(self):
        return ModelStatus("anti", self.antispoof_ready, "stand-in")

    def speaker_status(self):
        return ModelStatus(METHOD, self.speaker_ready, "fake ecapa")

    def load_antispoof(self):
        return self.detector

    def speaker_embedder(self):
        return MfccStatsEmbedder(Settings())

    def ecapa_active(self):
        return True

    def ecapa_method(self):
        return METHOD

    def ecapa_embedder(self):
        if isinstance(self.embedder, Exception):
            raise self.embedder
        return self.embedder

    def speaker_threshold(self):
        return self.threshold


GENUINE = np.r_[1.0, 0.2, np.zeros(190)]
IMPOSTOR = np.r_[0.0, 1.0, np.zeros(190)]


def enrolled_db(db, settings, models, user="alice", vec=GENUINE):
    db.ensure_speaker_templates_table()
    service = EnrollmentService(db, settings, MfccStatsEmbedder(settings), model_manager=models,
                                template_embedders=[(VecEmbedder(vec), 0.606)])
    result = service.enroll(user, [(synth_voice(seed=i), SR) for i in range(3)])
    assert result.success and result.screened, result.message
    assert result.template_consistency[METHOD] == pytest.approx(1.0)
    return result


def test_enrollment_stores_mfcc_and_ecapa_templates(db, settings):
    enrolled_db(db, settings, EcapaModels(VecEmbedder(GENUINE)))
    assert db.get_enrollment("alice").embedding_method == "mfcc_stats_v1"
    rec = db.get_speaker_template("alice", METHOD)
    assert np.allclose(rec.embedding, l2_normalize(GENUINE)) and rec.sample_count == 3


def test_ecapa_failure_rejects_samples_and_enrollment(db, settings):
    db.ensure_speaker_templates_table()
    service = EnrollmentService(db, settings, MfccStatsEmbedder(settings),
                                template_embedders=[(VecEmbedder(GENUINE, fail_on=(1, 2, 3)), 0.6)])
    result = service.enroll("dave", [(synth_voice(seed=i), SR) for i in range(3)])
    assert not result.success and db.get_user("dave") is None
    assert all("fake worker failure" in " ".join(r["errors"]) for r in result.sample_reports)


def test_genuine_granted_impostor_denied(db, settings):
    models = EcapaModels(VecEmbedder(GENUINE))
    enrolled_db(db, settings, models)
    auth = AuthenticationService(db, settings, models)
    ok = auth.authenticate("alice", synth_voice(seed=7), SR)
    assert ok.decision == GRANTED and ok.speaker_threshold == 0.606 and ok.speaker_score == pytest.approx(1.0)
    models.embedder = VecEmbedder(IMPOSTOR)
    bad = auth.authenticate("alice", synth_voice(seed=7), SR)
    assert bad.decision == DENIED_VOICE and bad.antispoof_passed and not bad.speaker_passed
    logs = db.get_auth_logs("alice")
    assert [r["decision"] for r in logs] == [DENIED_VOICE, GRANTED] and logs[0]["speaker_threshold"] == 0.606


def test_genuine_voice_alone_is_not_enough_spoof_rejected_before_ecapa(db, settings):
    models = EcapaModels(VecEmbedder(GENUINE))
    enrolled_db(db, settings, models)
    models.detector = StandInDetector(passed=False)
    models.embedder = VecEmbedder(GENUINE)
    result = AuthenticationService(db, settings, models).authenticate("alice", synth_voice(seed=7), SR)
    assert result.decision == DENIED_SPOOF and result.speaker_score is None and models.embedder.calls == 0


@pytest.mark.parametrize("change,needle", [
    ({"antispoof_ready": False}, "anti-spoofing NOT READY"),
    ({"speaker_ready": False}, "speaker verification NOT READY"),
    ({"embedder": EcapaError("worker crashed")}, "worker crashed"),
    ({"embedder": RuntimeError("boom")}, "boom"),
    ({"threshold": float("nan")}, "not finite"),
])
def test_failures_deny(db, settings, change, needle):
    models = EcapaModels(VecEmbedder(GENUINE))
    enrolled_db(db, settings, models)
    for k, v in change.items():
        setattr(models, k, v)
    result = AuthenticationService(db, settings, models).authenticate("alice", synth_voice(seed=7), SR)
    assert result.decision == FAILED and needle in result.reason and not result.granted


def test_nan_embedding_score_denied(db, settings):
    models = EcapaModels(VecEmbedder(GENUINE))
    enrolled_db(db, settings, models)

    class NanEmbedder:
        method = METHOD

        def embed(self, s, sr):
            return np.full(192, np.nan)
    models.embedder = NanEmbedder()
    assert not AuthenticationService(db, settings, models).authenticate("alice", synth_voice(seed=7), SR).granted


def test_user_without_ecapa_template_is_denied_and_kept(db, settings):
    db.ensure_speaker_templates_table()
    models = EcapaModels(VecEmbedder(GENUINE))
    EnrollmentService(db, settings, MfccStatsEmbedder(settings), model_manager=models).enroll(
        "olduser", [(synth_voice(seed=i), SR) for i in range(3)])  # enrolled before ECAPA (MFCC only)
    before = db.get_enrollment("olduser").embedding.copy()
    result = AuthenticationService(db, settings, models).authenticate("olduser", synth_voice(seed=7), SR)
    assert result.decision == FAILED and "re-enroll" in result.reason
    assert np.array_equal(db.get_enrollment("olduser").embedding, before)  # never overwritten
    diag = run_speaker_diagnostic(db, models, settings, "olduser", synth_voice(seed=7), SR)
    assert diag.label == NOT_SCORED and "re-enroll" in diag.error


def test_speaker_diagnostic_uses_ecapa_template(db, settings):
    models = EcapaModels(VecEmbedder(GENUINE))
    enrolled_db(db, settings, models)
    diag = run_speaker_diagnostic(db, models, settings, "alice", synth_voice(seed=7), SR)
    assert diag.scored and diag.label == "MATCH" and diag.method == METHOD and diag.threshold == 0.606
    models.embedder = VecEmbedder(IMPOSTOR)
    assert run_speaker_diagnostic(db, models, settings, "alice", synth_voice(seed=7), SR).label == "NO MATCH"


# ----------------------------------------------------------------- application startup (copy of demo home)
@pytest.fixture
def demo_copy(tmp_path):
    if not (DEMO_HOME / "data" / "voice_auth.db").is_file():
        pytest.skip("isolated demo_home not available")
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    shutil.copy2(DEMO_HOME / "data" / "voice_auth.db", home / "data" / "voice_auth.db")
    shutil.copytree(DEMO_HOME / "artifacts", home / "artifacts")
    return home


@real
def test_application_startup_with_ecapa(demo_copy):
    from voice_auth.gui.controller import AppController

    with sqlite3.connect(demo_copy / "data" / "voice_auth.db") as c:
        users_before = c.execute("SELECT * FROM users").fetchall()
        enr_before = c.execute("SELECT * FROM enrollments").fetchall()
        logs_before = c.execute("SELECT * FROM auth_logs").fetchall()
        has_templates = c.execute("SELECT name FROM sqlite_master WHERE name = 'speaker_templates'").fetchone()
        templates_before = (c.execute("SELECT * FROM speaker_templates ORDER BY id").fetchall()
                            if has_templates else [])
    t = time.perf_counter()
    ctl = AppController(demo_copy)
    status = {s.title: s for s in ctl.status()}
    elapsed = time.perf_counter() - t
    try:
        assert elapsed < 10 and not (ctl.models._ecapa and ctl.models._ecapa.worker.running)  # no model load yet
        assert not status["Anti-spoofing"].ready  # unchanged: still NOT READY
        sp = status["Speaker verification"]
        # 2026-11-27: v3 held-out validation passed and was registered (threshold 0.4373): READY.
        assert sp.ready and "validated on 40 held-out speakers" in sp.message and "validated" in sp.threshold_text
        t = time.perf_counter()
        ctl.warm_up_speaker_async()
        assert time.perf_counter() - t < 0.5  # never blocks the GUI thread
        result = ctl.authenticate("User_1", synth_voice(), SR)
        assert not result.granted and "anti-spoofing NOT READY" in result.reason
        diag = ctl.speaker_diagnostic("User_1", synth_voice(), SR)
        assert diag.label == NOT_SCORED and "re-enroll" in diag.error
    finally:
        ctl.close()
    with sqlite3.connect(demo_copy / "data" / "voice_auth.db") as c:
        assert c.execute("SELECT * FROM users").fetchall() == users_before
        assert c.execute("SELECT * FROM enrollments").fetchall() == enr_before
        assert c.execute("SELECT * FROM auth_logs").fetchall()[:len(logs_before)] == logs_before
        assert c.execute("PRAGMA user_version").fetchone()[0] == 1
        # The demo data may already hold ECAPA templates (P01-P03 were enrolled on 2026-11-24):
        # startup and denied attempts must neither add, remove nor change any of them.
        assert c.execute("SELECT * FROM speaker_templates ORDER BY id").fetchall() == templates_before


# ----------------------------------------------------------------- real model, real recordings
PARTICIPANTS = {"Din": ("participant_01", "din"), "Ummi": ("participant_02", "Ummi"), "Abi": ("participant_03", "Abi")}
PARTICIPANTS_BY_STEM = {stem: name for name, (_, stem) in PARTICIPANTS.items()}


@pytest.fixture(scope="module")
def real_system(tmp_path_factory):
    if not (REAL_PY.is_file() and REAL_SETUP.is_file() and MIC.is_dir()):
        pytest.skip("ECAPA environment, model or microphone recordings not available")
    if not (DEMO_HOME / "artifacts" / ECAPA_CONFIG).is_file():
        pytest.skip("demo_home has no ECAPA selection file")
    from voice_auth.audio.preprocessing import load_audio_file

    tmp = tmp_path_factory.mktemp("real")
    artifacts = tmp / "artifacts"
    artifacts.mkdir()
    shutil.copy2(DEMO_HOME / "artifacts" / ECAPA_CONFIG, artifacts / ECAPA_CONFIG)
    db = DatabaseManager(tmp / "real.db")
    db.initialize()
    db.ensure_speaker_templates_table()
    settings = Settings()
    manager = ModelManager(db, artifacts, settings)
    register_validation(db, manager.ecapa_config)  # TEST-ONLY record in this temporary database
    manager.ecapa_log_path = tmp / "ecapa_worker.log"
    detector = StandInDetector()
    manager.antispoof_status = lambda: ModelStatus("anti", True, "TEST STAND-IN")  # real one is NOT READY
    manager.load_antispoof = lambda: detector
    t = time.perf_counter()
    manager.warm_up_speaker()
    startup = time.perf_counter() - t
    service = EnrollmentService(db, settings, MfccStatsEmbedder(settings), model_manager=manager,
                                template_embedders=manager.speaker_template_embedders())
    for name, (folder, stem) in PARTICIPANTS.items():
        files = [MIC / folder / f"Enrollment {stem} {i}.wav" for i in (1, 2, 3)]
        result = service.enroll(name, [load_audio_file(f) for f in files])
        assert result.success and result.screened, result.message
    yield db, settings, manager, detector, startup
    manager.close()


@real
def test_real_model_loads_once_with_verified_weights(real_system):
    _, _, manager, _, startup = real_system
    worker = manager.ecapa_embedder().worker
    assert worker.running and worker.info["weights_match_checkpoint"] is True
    assert worker.info["torch"].endswith("+cpu") and startup < 120
    assert manager.ecapa_embedder() is manager.ecapa_embedder()  # cached: one model for the application


@real
def test_real_27_trials_match_the_experiment(real_system):
    from voice_auth.audio.preprocessing import load_audio_file

    db, settings, manager, _, _ = real_system
    for name in PARTICIPANTS:
        assert db.get_enrollment(name).embedding_method == "mfcc_stats_v1"
        assert db.get_speaker_template(name, manager.ecapa_method()) is not None
    expected = {}
    if MIC_RESULTS.is_file():
        for t in json.loads(MIC_RESULTS.read_text(encoding="utf-8"))["trials"]:
            expected[(t["template"], t["test_file"])] = t["ECAPA"]
    auth = AuthenticationService(db, settings, manager)
    outcomes, times = {"genuine": [], "impostor": []}, []
    for owner in PARTICIPANTS:
        for speaker, (folder, stem) in PARTICIPANTS.items():
            for i in (1, 2, 3):
                path = MIC / folder / f"Genuine {stem} {i}.wav"
                result = auth.authenticate(owner, *load_audio_file(path))
                times.append(result.timings_ms.get("speaker", 0.0))
                kind = "genuine" if owner == speaker else "impostor"
                outcomes[kind].append(result.decision)
                if (owner, path.name) in expected:  # identical to the independent experiment
                    assert result.speaker_score == pytest.approx(expected[(owner, path.name)], abs=1e-4)
    assert outcomes["genuine"] == [GRANTED] * 9
    threshold = manager.speaker_threshold()
    # Every impostor decision follows its score. At 0.4373 the closest pair (Abi's template vs
    # "Genuine din 3", 0.4396) is ACCEPTED: a documented limitation (docs/KNOWN_LIMITATIONS.md).
    expected_impostor = [GRANTED if s >= threshold else DENIED_VOICE for (o, f), s in sorted(expected.items())
                         if PARTICIPANTS_BY_STEM.get(f.split()[1]) != o]
    assert sorted(outcomes["impostor"]) == sorted(expected_impostor)
    assert max(times) < 5000


@real
def test_real_spoof_stand_in_blocks_genuine_speaker(real_system):
    from voice_auth.audio.preprocessing import load_audio_file

    db, settings, manager, detector, _ = real_system
    detector.passed = False
    try:
        result = AuthenticationService(db, settings, manager).authenticate(
            "Din", *load_audio_file(MIC / "participant_01" / "Genuine din 1.wav"))
    finally:
        detector.passed = True
    assert result.decision == DENIED_SPOOF and result.speaker_score is None
