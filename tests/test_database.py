"""Tests for the SQLite layer, settings and validators."""

from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from voice_auth.config.settings import Settings, SettingsError
from voice_auth.database.db_manager import SCHEMA_VERSION, AuthLogEntry, DatabaseError, DatabaseManager
from voice_auth.utils.validators import ValidationError, validate_display_name, validate_user_id


def test_initialize_is_idempotent(db):
    db.initialize()
    with db.connect() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_newer_schema_rejected(tmp_path):
    path = tmp_path / "future.db"
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(DatabaseError, match="newer"):
        DatabaseManager(path).initialize()


def test_user_crud(db):
    db.add_user("alice", "Alice")
    with pytest.raises(DatabaseError, match="already exists"):
        db.add_user("alice")
    user = db.get_user("alice")
    assert user and user.display_name == "Alice" and not user.enrolled
    assert [u.user_id for u in db.list_users()] == ["alice"]
    assert db.get_user("bob") is None


def test_parameterized_queries_store_literal_text(db):
    tricky = "x'); DROP TABLE users;--"
    db.add_user(tricky)
    assert db.get_user(tricky) is not None
    assert len(db.list_users()) == 1


def test_enrollment_roundtrip_and_replace(db):
    db.add_user("alice")
    vec = np.random.default_rng(0).normal(size=38).astype(np.float32)
    db.save_enrollment("alice", vec, "mfcc_stats_v1", sample_count=3, consistency=0.9, quality={"a": 1})
    record = db.get_enrollment("alice")
    assert record is not None
    assert np.array_equal(record.embedding, vec)
    assert record.quality == {"a": 1} and record.sample_count == 3
    assert db.get_user("alice").enrolled

    db.save_enrollment("alice", vec * 2, "mfcc_stats_v1", sample_count=4)
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM enrollments").fetchone()[0] == 1
    assert db.get_enrollment("alice").sample_count == 4


def test_enrollment_rejects_unknown_user_and_bad_vectors(db):
    with pytest.raises(DatabaseError, match="Unknown user"):
        db.save_enrollment("ghost", np.ones(3), "m", 1)
    db.add_user("alice")
    with pytest.raises(DatabaseError):
        db.save_enrollment("alice", np.array([np.nan, 1.0]), "m", 1)
    with pytest.raises(DatabaseError):
        db.save_enrollment("alice", np.array([]), "m", 1)


def test_delete_user_cascades(db):
    db.add_user("alice")
    db.add_user("bob")
    db.save_enrollment("alice", np.ones(4), "m", 3)
    db.log_authentication(AuthLogEntry("alice", "ACCESS GRANTED"))
    db.log_authentication(AuthLogEntry("bob", "ACCESS GRANTED"))

    assert db.delete_user("alice") is True
    assert db.get_user("alice") is None
    assert db.get_enrollment("alice") is None
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM enrollments").fetchone()[0] == 0
    assert [r["claimed_user_id"] for r in db.get_auth_logs()] == ["bob"]
    assert db.delete_user("alice") is False


def test_auth_log_filters(db):
    db.log_authentication(AuthLogEntry("alice", "ACCESS GRANTED", antispoof_score=0.9,
                                       antispoof_passed=True, timestamp="2026-01-01T00:00:00+00:00"))
    db.log_authentication(AuthLogEntry("alice", "ACCESS DENIED: VOICE MISMATCH",
                                       speaker_passed=False, timestamp="2026-02-01T00:00:00+00:00"))
    db.log_authentication(AuthLogEntry("bob", "AUTHENTICATION FAILED",
                                       timestamp="2026-03-01T00:00:00+00:00"))
    assert len(db.get_auth_logs()) == 3
    assert db.get_auth_logs()[0]["claimed_user_id"] == "bob"  # newest first
    assert len(db.get_auth_logs(user_id="alice")) == 2
    assert len(db.get_auth_logs(decision="AUTHENTICATION FAILED")) == 1
    assert len(db.get_auth_logs(since="2026-02-01")) == 2
    row = db.get_auth_logs(user_id="alice", decision="ACCESS GRANTED")[0]
    assert row["antispoof_passed"] == 1 and row["speaker_passed"] is None


def test_settings_roundtrip(db):
    assert db.load_settings() == Settings()
    s = Settings(speaker_threshold=0.7, store_raw_audio=True, asvspoof_root="D:/data")
    db.save_settings(s)
    assert db.load_settings() == s


def test_settings_validation():
    with pytest.raises(SettingsError):
        Settings(antispoof_threshold=1.5).validate()
    with pytest.raises(SettingsError):
        Settings.from_dict({"sample_rate": 100})
    assert Settings.from_dict({"unknown_key": 1, "store_raw_audio": "true"}).store_raw_audio


def test_model_registry(db):
    assert db.get_active_model("antispoof_cnn") is None
    db.register_model("antispoof_cnn", "v1", "antispoof/v1.keras", metrics={"eer": 0.1})
    db.register_model("antispoof_cnn", "v2", "antispoof/v2.keras")
    active = db.get_active_model("antispoof_cnn")
    assert active["version"] == "v2" and active["metrics"] == {}


def test_backup(db, tmp_path):
    db.add_user("alice")
    copy = DatabaseManager(db.backup(tmp_path / "backup" / "copy.db"))
    assert copy.get_user("alice") is not None


@pytest.mark.parametrize("value", ["abc", "user_01", "A.b-c", "x" * 32])
def test_valid_user_ids(value):
    assert validate_user_id(f"  {value} ") == value


@pytest.mark.parametrize("value", ["", "ab", "x" * 33, "_abc", "bad id", "../etc", "a/b", "名前名前"])
def test_invalid_user_ids(value):
    with pytest.raises(ValidationError):
        validate_user_id(value)


def test_display_name_validation():
    assert validate_display_name("  Alice  ") == "Alice"
    with pytest.raises(ValidationError):
        validate_display_name("a\x00b")
    with pytest.raises(ValidationError):
        validate_display_name("x" * 65)
