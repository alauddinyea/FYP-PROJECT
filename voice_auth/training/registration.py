"""Step 5 runtime changes, ONE ACTION PER COMMAND, each needing the owner's explicit approval.

    python app.py register-a01 --calibration DIR --evaluation DIR [--mic DIR] --confirm-owner-approval
    python app.py apply-a01-threshold --calibration DIR --confirm-owner-approval
    python app.py register-sv --run DIR --confirm-owner-approval

Each command:

1. refuses to run without ``--confirm-owner-approval``;
2. verifies the evidence outputs against their ``OUTPUT_SHA256.txt`` (records are built only from them);
3. makes a byte-exact, SHA-256-verified copy of the file it will change into a NEW folder
   ``<master>/backups/step5_<action>_<timestamp>/`` BEFORE opening it (opening the database rewrites
   its header), and refuses if the database has an open journal (the application must be closed);
4. writes the change in one SQLite transaction (``DatabaseManager.register_model``) or by an atomic
   file replace, then reads it back.

Nothing here changes users, enrollments, templates or authentication logs.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from voice_auth.database.db_manager import DatabaseManager
from voice_auth.models.a01_readiness import SV_RECORD_NAME, a01_readiness, sv_validation_problem
from voice_auth.models.gmm_antispoof import BACKEND_FILE, GMM_MODEL_NAME, load_backend_config
from voice_auth.training import a01_scope, ecapa_validation
from voice_auth.training.a01_scope import sha256_file


class RegistrationError(RuntimeError):
    """The runtime change was refused; nothing was modified."""


def _require(confirm: bool) -> None:
    if not confirm:
        raise RegistrationError("this changes the live runtime data. Re-run with "
                                "--confirm-owner-approval only after the project owner has approved this action.")


def master_backups(home: Path) -> Path:
    return Path(home).resolve().parent / "backups"


def backup_file(path: Path, backups: Path, action: str) -> Path:
    """Byte-exact copy of ``path`` in a new folder, verified by SHA-256; returns the copy."""
    out = backups / f"step5_{action}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    dest = out / path.name
    shutil.copy2(path, dest)
    digest = sha256_file(path)
    if sha256_file(dest) != digest:
        raise RegistrationError(f"Backup verification failed for {path}")
    (out / "SHA256SUMS.txt").write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    (out / "SOURCE.txt").write_text(f"{path}\n", encoding="utf-8", newline="\n")
    return dest


def _db_path(home: Path) -> Path:
    db = Path(home) / "data" / "voice_auth.db"
    if not db.is_file():
        raise RegistrationError(f"Database not found: {db}")
    for suffix in ("-journal", "-wal"):
        if Path(str(db) + suffix).exists():
            raise RegistrationError(f"{db.name}{suffix} exists: close the application first.")
    return db


def _counts(db: DatabaseManager) -> dict[str, int]:
    with db.connect() as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in
                ("users", "enrollments", "speaker_templates", "auth_logs") if t in tables}


def register_a01(home: Path, calibration: Path, evaluation: Path, mic: Path | None = None,
                 confirm: bool = False, backups: Path | None = None) -> dict[str, Any]:
    _require(confirm)
    record = a01_scope.build_record(Path(calibration), Path(evaluation), Path(mic) if mic else None)
    if not record["dataset"]["dataset_a01_ready"]:
        raise RegistrationError("The A01 evaluation did not pass D2/D3; nothing to register.")
    threshold = json.loads(a01_scope.verified_output_file(Path(calibration), "threshold.json")
                           .read_text(encoding="utf-8"))
    version = threshold["model_version"]
    db_file = _db_path(home)
    backup = backup_file(db_file, backups or master_backups(home), "register_a01")
    db = DatabaseManager(db_file)
    before = _counts(db)
    backend = load_backend_config(Path(home) / "artifacts")
    db.register_model(GMM_MODEL_NAME, version, backend.model_path, config={"scope": "A01"}, metrics=record)
    stored = db.get_active_model(GMM_MODEL_NAME)
    if stored is None or stored["metrics"] != json.loads(json.dumps(record)) or _counts(db) != before:
        raise RegistrationError(f"Read-back check failed; restore {backup}")
    level = a01_readiness(stored, version, record["calibration"]["threshold"])
    return {"backup": str(backup), "record": GMM_MODEL_NAME, "version": version,
            "dataset_ready": level.dataset_ready, "operational_ready": level.operational_ready,
            "note": "Effective only once the configured LLR threshold equals the calibrated one "
                    "(apply-a01-threshold)."}


def apply_a01_threshold(home: Path, calibration: Path, confirm: bool = False,
                        backups: Path | None = None) -> dict[str, Any]:
    _require(confirm)
    t, threshold, _ = a01_scope.read_calibration(Path(calibration))
    path = Path(home) / "artifacts" / BACKEND_FILE
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("backend") != "lfcc_gmm":
        raise RegistrationError(f"{BACKEND_FILE} does not select the LFCC-GMM backend.")
    backup = backup_file(path, backups or master_backups(home), "apply_a01_threshold")
    previous = raw.get("llr_threshold")
    raw["llr_threshold"] = t
    raw["note"] = (f"LLR threshold {t} = dev A01 EER point (docs/a01_scope.md section 6), from "
                   f"{Path(calibration).name}. Previous value {previous} (uncalibrated). A01 only.")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    if load_backend_config(path.parent).llr_threshold != t:
        raise RegistrationError(f"Read-back check failed; restore {backup}")
    return {"backup": str(backup), "file": str(path), "previous": previous, "threshold": t,
            "model_version": threshold["model_version"]}


def sv_threshold_source(cal: dict[str, Any], calibration: Path) -> str:
    """Human-readable origin of a calibrated ECAPA threshold, from the calibration's own record."""
    if cal["set"] == ecapa_validation.SET_CAL3:
        return (f"fixed-FAR 0.1% point on {cal['n_speakers']} pooled LibriSpeech speakers "
                f"(docs/sv_scope.md v3), {calibration.name}")
    return f"EER point on {cal['n_speakers']} LibriSpeech test-clean speakers (docs/sv_scope.md v2), {calibration.name}"


def apply_sv_threshold(home: Path, calibration: Path, run: Path, confirm: bool = False,
                       backups: Path | None = None) -> dict[str, Any]:
    """Set the CAL-SV threshold in speaker_ecapa.json, only if the held-out run at that threshold PASSED."""
    _require(confirm)
    cal = ecapa_validation.read_sv_calibration(Path(calibration))
    record = ecapa_validation.build_record(Path(run))
    if record["threshold"] != cal["threshold"] or record.get("calibration_run") != str(calibration):
        raise RegistrationError("The held-out run was not made at this calibration's threshold.")
    if not record["passed"]:
        raise RegistrationError("The held-out validation at this threshold did not pass; nothing applied.")
    path = Path(home) / "artifacts" / "speaker_ecapa.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("revision") != cal["revision"]:
        raise RegistrationError("The calibration was made for a different ECAPA model revision.")
    backup = backup_file(path, backups or master_backups(home), "apply_sv_threshold")
    previous = raw.get("threshold")
    raw.update(threshold=cal["threshold"],
               threshold_source=sv_threshold_source(cal, Path(calibration)),
               threshold_status=f"validated on {record['validation']['n_speakers']} held-out speakers "
                                f"({Path(run).name}); docs/sv_scope.md v{record['scope_version'][0]}",
               note=f"Previous threshold {previous} failed held-out validation v1 (FRR 12.0%).")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    from voice_auth.models.ecapa_speaker import load_ecapa_config
    _, config, problem = load_ecapa_config(path.parent)
    if config is None or config.threshold != cal["threshold"]:
        raise RegistrationError(f"Read-back check failed ({problem}); restore {backup}")
    return {"backup": str(backup), "file": str(path), "previous": previous, "threshold": cal["threshold"]}


def register_sv(home: Path, run: Path, confirm: bool = False, backups: Path | None = None) -> dict[str, Any]:
    _require(confirm)
    record = ecapa_validation.build_record(Path(run))
    problem = sv_validation_problem({"version": record["method"], "metrics": record}, record["method"],
                                    record["threshold"])
    if problem or not record["passed"]:
        raise RegistrationError(f"The held-out validation did not pass ({problem}); nothing to register.")
    db_file = _db_path(home)
    backup = backup_file(db_file, backups or master_backups(home), "register_sv")
    db = DatabaseManager(db_file)
    before = _counts(db)
    db.register_model(SV_RECORD_NAME, record["method"], "-", metrics=record)
    stored = db.get_active_model(SV_RECORD_NAME)
    if stored is None or stored["metrics"] != json.loads(json.dumps(record)) or _counts(db) != before:
        raise RegistrationError(f"Read-back check failed; restore {backup}")
    return {"backup": str(backup), "record": SV_RECORD_NAME, "method": record["method"]}
