"""Step 5 registration commands, exercised on a COPY of demo_home with the real 2026-11-27 outputs.

The copy is put back into its exact PRE-Step-5 state from the verified backups made by the live
Step 5 commands (``backups/step5_*``), so every command is tested from the same starting point as
in production. The real demo database and configuration files are never modified (SHA-256 checked).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.models.model_manager import ModelManager
from voice_auth.training import registration as reg
from voice_auth.training.a01_scope import sha256_file

PROJECT = Path(__file__).resolve().parents[1]
DEMO_HOME = PROJECT.parent / "demo_home"
BACKUPS = PROJECT.parent / "backups"
A01_RUNS = PROJECT / "artifacts" / "experiments" / "a01_scope"
SV_RUNS = PROJECT / "artifacts" / "experiments" / "sv_ecapa"


def one(pattern: str, base: Path) -> Path | None:
    hits = sorted(base.glob(pattern)) if base.is_dir() else []
    return hits[0] if len(hits) == 1 else None


CAL, EV = one("step2_calibration_*", A01_RUNS), one("step3_ind_spoof_*", A01_RUNS)
SV_V1, SV_V2 = one("librispeech_heldout_*", SV_RUNS), one("librispeech_train100_heldout_*", SV_RUNS)
SV_CAL2, SV_CAL3 = one("librispeech_testclean40_calibration_*", SV_RUNS), one("sv_pooled80_calibration_*", SV_RUNS)
SV_V3 = one("librispeech_train100_heldout3_*", SV_RUNS)
PRE_DB = one("step5_register_a01_*/voice_auth.db", BACKUPS)
PRE_BACKEND = one("step5_apply_a01_threshold_*/antispoof_backend.json", BACKUPS)
PRE_ECAPA = one("step5_apply_sv_threshold_*/speaker_ecapa.json", BACKUPS)
real = pytest.mark.skipif(not all((CAL, EV, PRE_DB, PRE_BACKEND, PRE_ECAPA, SV_CAL3, SV_V3)),
                          reason="real outputs or Step 5 backups not available")


@pytest.fixture
def home(tmp_path):
    """A copy of demo_home in its exact pre-Step-5 state (from the Step 5 backups)."""
    h = tmp_path / "master" / "demo_home"
    (h / "data").mkdir(parents=True)
    shutil.copytree(DEMO_HOME / "artifacts", h / "artifacts")
    shutil.copy2(PRE_DB, h / "data" / "voice_auth.db")
    shutil.copy2(PRE_BACKEND, h / "artifacts" / "antispoof_backend.json")
    shutil.copy2(PRE_ECAPA, h / "artifacts" / "speaker_ecapa.json")
    return h


@pytest.fixture(autouse=True)
def real_files_unchanged():
    files = [DEMO_HOME / "data" / "voice_auth.db", DEMO_HOME / "artifacts" / "antispoof_backend.json",
             DEMO_HOME / "artifacts" / "speaker_ecapa.json"]
    before = [sha256_file(p) for p in files if p.is_file()]
    yield
    assert [sha256_file(p) for p in files if p.is_file()] == before


@real
def test_every_action_requires_owner_approval(home):
    for call in (lambda: reg.register_a01(home, CAL, EV), lambda: reg.apply_a01_threshold(home, CAL),
                 lambda: reg.register_sv(home, SV_V3), lambda: reg.apply_sv_threshold(home, SV_CAL3, SV_V3)):
        with pytest.raises(reg.RegistrationError, match="confirm-owner-approval"):
            call()
    assert not (home.parent / "backups").exists()


@real
def test_a01_registration_gives_dataset_ready_not_operational(home):
    db_file = home / "data" / "voice_auth.db"
    with DatabaseManager(db_file).connect() as c:
        users_before = c.execute("SELECT * FROM users").fetchall()
        enr_before = c.execute("SELECT * FROM enrollments").fetchall()
    original = sha256_file(db_file)
    out = reg.register_a01(home, CAL, EV, confirm=True)
    backup = Path(out["backup"])
    assert backup.parent.parent == home.parent / "backups" and sha256_file(backup) == original
    assert out["dataset_ready"] and not out["operational_ready"]
    with DatabaseManager(db_file).connect() as c:
        assert c.execute("SELECT * FROM users").fetchall() == users_before
        assert c.execute("SELECT * FROM enrollments").fetchall() == enr_before
    db = DatabaseManager(db_file)
    status = ModelManager(db, home / "artifacts", Settings()).antispoof_status()
    assert not status.ready and "Dataset A01 NOT READY" in status.message  # threshold not applied yet
    t = reg.apply_a01_threshold(home, CAL, confirm=True)
    assert t["previous"] == 0.0 and t["threshold"] == 0.1657
    status = ModelManager(db, home / "artifacts", Settings()).antispoof_status()
    assert not status.ready and status.calibrated  # still fail-closed: no microphone validation
    assert "Dataset A01 READY; operationally NOT READY" in status.message and "A01 only" in status.message


@real
def test_sv_v3_apply_and_register_make_the_speaker_check_ready(home):
    db = DatabaseManager(home / "data" / "voice_auth.db")
    assert not ModelManager(db, home / "artifacts", Settings()).speaker_status().ready
    out = reg.apply_sv_threshold(home, SV_CAL3, SV_V3, confirm=True)
    assert out["previous"] == 0.606 and out["threshold"] == 0.4373
    assert not ModelManager(db, home / "artifacts", Settings()).speaker_status().ready  # not registered yet
    reg.register_sv(home, SV_V3, confirm=True)
    status = ModelManager(db, home / "artifacts", Settings()).speaker_status()
    assert status.ready and "40 held-out speakers" in status.message


@real
@pytest.mark.skipif(not (SV_V1 and SV_V2 and SV_CAL2), reason="failed SV runs not available")
def test_failed_sv_validations_can_never_be_applied_or_registered(home):
    for run in (SV_V1, SV_V2):
        with pytest.raises(reg.RegistrationError, match="did not pass"):
            reg.register_sv(home, run, confirm=True)
    with pytest.raises(reg.RegistrationError, match="did not pass"):
        reg.apply_sv_threshold(home, SV_CAL2, SV_V2, confirm=True)
    with pytest.raises(reg.RegistrationError, match="not made at this calibration"):
        reg.apply_sv_threshold(home, SV_CAL2, SV_V3, confirm=True)  # mismatched calibration / run
    assert json.loads((home / "artifacts" / "speaker_ecapa.json").read_text(encoding="utf-8"))["threshold"] == 0.606
    assert not (home.parent / "backups").exists()


@real
def test_open_journal_refuses(home):
    (home / "data" / "voice_auth.db-journal").write_bytes(b"")
    with pytest.raises(reg.RegistrationError, match="close the application"):
        reg.register_a01(home, CAL, EV, confirm=True)
