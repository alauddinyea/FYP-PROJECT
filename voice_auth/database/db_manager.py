"""SQLite persistence layer.

A new connection is opened per operation, which keeps the class safe to use
from GUI worker threads. All queries are parameterized.

Retention policy: deleting a user removes the user row, every enrollment
(speaker representation) via ``ON DELETE CASCADE`` and, by default, the
user's authentication log entries.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import Settings

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_SCHEMA_FILE = Path(__file__).with_name("schema.sql")

# Additional speaker templates (e.g. ECAPA-TDNN) made from the SAME enrollment recordings as the
# enrollments row they belong to. Additive and optional: created only when an extra speaker method
# is configured (ensure_speaker_templates_table); it does not change existing tables or user_version,
# so older versions of the application still open the database. Replacing an enrollment deletes its
# templates (ON DELETE CASCADE), so a template can never outlive the recordings it was made from.
# Reversible: DROP TABLE speaker_templates (the MFCC enrollments are unaffected).
SPEAKER_TEMPLATES_SQL = """
CREATE TABLE IF NOT EXISTS speaker_templates (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    enrollment_ref   INTEGER NOT NULL REFERENCES enrollments(id) ON DELETE CASCADE,
    method           TEXT    NOT NULL,
    embedding        BLOB    NOT NULL,
    embedding_dim    INTEGER NOT NULL,
    sample_count     INTEGER NOT NULL,
    consistency      REAL,
    created_at       TEXT    NOT NULL,
    UNIQUE(enrollment_ref, method)
);
CREATE INDEX IF NOT EXISTS idx_speaker_templates_enrollment ON speaker_templates(enrollment_ref);
"""


class DatabaseError(RuntimeError):
    """Raised for expected database failures (duplicates, missing rows)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class UserRecord:
    id: int
    user_id: str
    display_name: str
    created_at: str
    enrolled: bool


@dataclass(frozen=True)
class EnrollmentRecord:
    user_id: str
    embedding: np.ndarray
    embedding_method: str
    sample_count: int
    consistency: float | None
    quality: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class SpeakerTemplateRecord:
    user_id: str
    method: str
    embedding: np.ndarray
    sample_count: int
    consistency: float | None
    created_at: str


@dataclass(frozen=True)
class AuthLogEntry:
    claimed_user_id: str
    decision: str
    reason: str = ""
    antispoof_score: float | None = None
    antispoof_threshold: float | None = None
    antispoof_passed: bool | None = None
    speaker_score: float | None = None
    speaker_threshold: float | None = None
    speaker_passed: bool | None = None
    processing_ms: float | None = None
    timestamp: str = ""


class DatabaseManager:
    """Thin data-access object around the application's SQLite database."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    # ------------------------------------------------------------------ core
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create the database and apply the schema / migrations if needed."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            current = conn.execute("PRAGMA user_version").fetchone()[0]
            if current > SCHEMA_VERSION:
                raise DatabaseError(
                    f"Database schema v{current} is newer than this application (v{SCHEMA_VERSION})."
                )
            # schema.sql is idempotent (IF NOT EXISTS). Future versions add
            # ALTER TABLE steps here, keyed on ``current``.
            conn.executescript(_SCHEMA_FILE.read_text(encoding="utf-8"))
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        logger.info("Database ready at %s (schema v%d)", self.db_path, SCHEMA_VERSION)

    def has_speaker_templates_table(self) -> bool:
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                                "AND name = 'speaker_templates'").fetchone() is not None

    def ensure_speaker_templates_table(self) -> bool:
        """Create the optional ``speaker_templates`` table if missing. Returns True if it was created."""
        if self.has_speaker_templates_table():
            return False
        with self.connect() as conn:
            conn.executescript(SPEAKER_TEMPLATES_SQL)
        logger.info("Created the speaker_templates table (existing tables unchanged)")
        return True

    def backup(self, destination: Path | str) -> Path:
        """Write a consistent copy of the database using SQLite's backup API."""
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as src:
            target = sqlite3.connect(dest)
            try:
                src.backup(target)
            finally:
                target.close()
        logger.info("Database backed up to %s", dest)
        return dest

    # ----------------------------------------------------------------- users
    def add_user(self, user_id: str, display_name: str = "") -> int:
        now = _now()
        try:
            with self.connect() as conn:
                cur = conn.execute(
                    "INSERT INTO users (user_id, display_name, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (user_id, display_name, now, now),
                )
                return int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise DatabaseError(f"User '{user_id}' already exists.") from exc

    def get_user(self, user_id: str) -> UserRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT u.id, u.user_id, u.display_name, u.created_at, "
                "EXISTS(SELECT 1 FROM enrollments e WHERE e.user_ref = u.id) AS enrolled "
                "FROM users u WHERE u.user_id = ?",
                (user_id,),
            ).fetchone()
        return _user_from_row(row) if row else None

    def list_users(self) -> list[UserRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT u.id, u.user_id, u.display_name, u.created_at, "
                "EXISTS(SELECT 1 FROM enrollments e WHERE e.user_ref = u.id) AS enrolled "
                "FROM users u ORDER BY u.user_id COLLATE NOCASE"
            ).fetchall()
        return [_user_from_row(r) for r in rows]

    def delete_user(self, user_id: str, purge_logs: bool = True) -> bool:
        """Delete a user and their biometric data. Returns False if not found."""
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
            if cur.rowcount == 0:
                return False
            if purge_logs:
                conn.execute("DELETE FROM auth_logs WHERE claimed_user_id = ?", (user_id,))
        logger.info("Deleted user %s (logs purged: %s)", user_id, purge_logs)
        return True

    # ----------------------------------------------------------- enrollments
    def save_enrollment(
        self,
        user_id: str,
        embedding: np.ndarray,
        embedding_method: str,
        sample_count: int,
        consistency: float | None = None,
        quality: dict[str, Any] | None = None,
        extra_templates: Sequence[tuple[str, np.ndarray, float | None]] = (),
    ) -> None:
        """Store the speaker template, replacing any previous enrollment.

        ``extra_templates`` (``(method, template, consistency)``) are stored in
        ``speaker_templates`` for the new enrollment in the same transaction: all or nothing.
        """
        vector = np.asarray(embedding, dtype=np.float32).ravel()
        if vector.size == 0 or not np.all(np.isfinite(vector)):
            raise DatabaseError("Refusing to store an empty or non-finite embedding.")
        extras = []
        for method, template, extra_consistency in extra_templates:
            extra = np.asarray(template, dtype=np.float32).ravel()
            if not method or extra.size == 0 or not np.all(np.isfinite(extra)):
                raise DatabaseError("Refusing to store an empty or non-finite speaker template.")
            extras.append((str(method), extra, extra_consistency))
        if extras and not self.has_speaker_templates_table():
            raise DatabaseError("The speaker_templates table does not exist.")
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                raise DatabaseError(f"Unknown user '{user_id}'.")
            conn.execute("DELETE FROM enrollments WHERE user_ref = ?", (row["id"],))
            cur = conn.execute(
                "INSERT INTO enrollments (user_ref, embedding, embedding_dim, embedding_method, "
                "sample_count, consistency, quality_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["id"],
                    vector.tobytes(),
                    int(vector.size),
                    embedding_method,
                    int(sample_count),
                    consistency,
                    json.dumps(quality or {}),
                    _now(),
                ),
            )
            for method, extra, extra_consistency in extras:
                conn.execute(
                    "INSERT INTO speaker_templates (enrollment_ref, method, embedding, embedding_dim, "
                    "sample_count, consistency, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (int(cur.lastrowid), method, extra.tobytes(), int(extra.size), int(sample_count),
                     extra_consistency, _now()),
                )
            conn.execute("UPDATE users SET updated_at = ? WHERE id = ?", (_now(), row["id"]))

    def get_speaker_template(self, user_id: str, method: str) -> SpeakerTemplateRecord | None:
        """The ``method`` template of the user's CURRENT enrollment, or None (none / no table)."""
        if not self.has_speaker_templates_table():
            return None
        with self.connect() as conn:
            row = conn.execute(
                "SELECT t.* FROM speaker_templates t WHERE t.method = ? AND t.enrollment_ref = ("
                "SELECT e.id FROM enrollments e JOIN users u ON u.id = e.user_ref "
                "WHERE u.user_id = ? ORDER BY e.id DESC LIMIT 1)",
                (method, user_id),
            ).fetchone()
        if row is None:
            return None
        embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        if embedding.size != row["embedding_dim"] or not np.all(np.isfinite(embedding)):
            raise DatabaseError(f"Corrupt {method} speaker template for '{user_id}'.")
        return SpeakerTemplateRecord(user_id=user_id, method=row["method"], embedding=embedding.copy(),
                                     sample_count=row["sample_count"], consistency=row["consistency"],
                                     created_at=row["created_at"])

    def get_enrollment(self, user_id: str) -> EnrollmentRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT e.* FROM enrollments e JOIN users u ON u.id = e.user_ref "
                "WHERE u.user_id = ? ORDER BY e.id DESC LIMIT 1",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        if embedding.size != row["embedding_dim"]:
            raise DatabaseError(f"Corrupt enrollment record for '{user_id}'.")
        return EnrollmentRecord(
            user_id=user_id,
            embedding=embedding.copy(),
            embedding_method=row["embedding_method"],
            sample_count=row["sample_count"],
            consistency=row["consistency"],
            quality=json.loads(row["quality_json"]),
            created_at=row["created_at"],
        )

    # -------------------------------------------------------------- auth log
    def log_authentication(self, entry: AuthLogEntry) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO auth_logs (timestamp, claimed_user_id, antispoof_score, "
                "antispoof_threshold, antispoof_passed, speaker_score, speaker_threshold, "
                "speaker_passed, decision, reason, processing_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.timestamp or _now(),
                    entry.claimed_user_id,
                    entry.antispoof_score,
                    entry.antispoof_threshold,
                    _bool_to_int(entry.antispoof_passed),
                    entry.speaker_score,
                    entry.speaker_threshold,
                    _bool_to_int(entry.speaker_passed),
                    entry.decision,
                    entry.reason,
                    entry.processing_ms,
                ),
            )
            return int(cur.lastrowid)

    def get_auth_logs(
        self,
        user_id: str | None = None,
        decision: str | None = None,
        since: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return log rows (newest first) with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("claimed_user_id = ?")
            params.append(user_id)
        if decision:
            clauses.append("decision = ?")
            params.append(decision)
        if since:
            clauses.append("timestamp >= ?")
            params.append(since)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM auth_logs {where} ORDER BY timestamp DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    # ---------------------------------------------------------------- models
    def register_model(
        self,
        name: str,
        version: str,
        path: str,
        config: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        activate: bool = True,
    ) -> None:
        with self.connect() as conn:
            if activate:
                conn.execute("UPDATE models SET is_active = 0 WHERE name = ?", (name,))
            conn.execute(
                "INSERT OR REPLACE INTO models (name, version, path, config_json, metrics_json, "
                "trained_at, is_active) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (name, version, path, json.dumps(config or {}), json.dumps(metrics or {}),
                 _now(), int(activate)),
            )

    def get_active_model(self, name: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE name = ? AND is_active = 1", (name,)
            ).fetchone()
        return _model_from_row(row) if row else None

    def get_model(self, name: str, version: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM models WHERE name = ? AND version = ?", (name, version)
            ).fetchone()
        return _model_from_row(row) if row else None

    def list_models(self, name: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM models" + (" WHERE name = ?" if name else "") + " ORDER BY trained_at DESC"
        with self.connect() as conn:
            rows = conn.execute(query, (name,) if name else ()).fetchall()
        return [_model_from_row(r) for r in rows]

    def update_model_metrics(self, name: str, version: str, key: str, value: dict[str, Any]) -> None:
        """Set ``metrics[key] = value`` for a registered model version."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT metrics_json FROM models WHERE name = ? AND version = ?", (name, version)
            ).fetchone()
            if row is None:
                raise DatabaseError(f"Model {name} {version} is not registered.")
            metrics = json.loads(row["metrics_json"])
            metrics[key] = value
            conn.execute(
                "UPDATE models SET metrics_json = ? WHERE name = ? AND version = ?",
                (json.dumps(metrics), name, version),
            )

    # -------------------------------------------------------------- settings
    def load_settings(self) -> Settings:
        """Return stored settings merged over the defaults."""
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        stored = {r["key"]: json.loads(r["value"]) for r in rows}
        return Settings.from_dict(stored)

    def save_settings(self, settings: Settings) -> None:
        settings.validate()
        with self.connect() as conn:
            conn.executemany(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(k, json.dumps(v)) for k, v in settings.to_dict().items()],
            )


def _user_from_row(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=row["id"],
        user_id=row["user_id"],
        display_name=row["display_name"],
        created_at=row["created_at"],
        enrolled=bool(row["enrolled"]),
    )


def _model_from_row(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    record["config"] = json.loads(record.pop("config_json"))
    record["metrics"] = json.loads(record.pop("metrics_json"))
    return record


def _bool_to_int(value: bool | None) -> int | None:
    return None if value is None else int(bool(value))
