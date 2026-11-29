"""Two-level A01 readiness (docs/a01_scope.md section 3) and the ECAPA validation rule.

Records here are TEST-ONLY and written to pytest temporary databases; they are not results.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from voice_auth.config.settings import Settings
from voice_auth.models import a01_readiness as r
from voice_auth.models.gmm_antispoof import GMM_MODEL_NAME
from voice_auth.models.model_manager import ModelManager
from voice_auth.training import a01_scope, ecapa_validation

DEMO_HOME = Path(__file__).resolve().parents[2] / "demo_home"
GMM = "heldout_A01-v20261119-173556"
T = 0.1657


def record(mic=True, **changes):
    m = {"scope": "A01", "statement": r.SCOPE_STATEMENT,
         "calibration": {"partition": "dev", "attack": "A01", "n": 5452, "threshold": T},
         "dataset": {"threshold": T, "a01_eer": 0.0013, "a01_far": 0.0, "n_spoof": 3413}}
    if mic:
        m["mic"] = {"threshold": T, "frr": 1 / 30, "n": 30, "speakers": 5}
    for path, value in changes.items():
        section, key = path.split("__")
        if value is None:
            m[section].pop(key, None)
        else:
            m[section][key] = value
    return {"version": GMM, "metrics": m}


def test_limits_are_the_locked_ones():
    assert r.A01_LIMITS == a01_scope.LIMITS
    assert r.SV_LIMITS == ecapa_validation.LIMITS


def test_both_levels_ready():
    a = r.a01_readiness(record(), GMM, T)
    assert a.dataset_ready and a.operational_ready and a.problem is None
    assert "Dataset A01 READY" in a.summary() and "microphone validated" in a.summary()


def test_dataset_ready_but_no_microphone_validation_is_not_operational():
    a = r.a01_readiness(record(mic=False), GMM, T)
    assert a.dataset_ready and not a.operational_ready
    assert a.problem.startswith("Dataset A01 READY; operationally NOT READY") and ">= 30" in a.problem


@pytest.mark.parametrize("changes, needle", [
    ({"calibration__threshold": 0.0}, "not the dev-calibrated"),
    ({"calibration__partition": "eval"}, "D1"),
    ({"dataset__a01_eer": 0.051}, "D2"),
    ({"dataset__a01_far": 0.11}, "D3"),
    ({"dataset__threshold": 0.2}, "not made at"),
])
def test_dataset_failures(changes, needle):
    a = r.a01_readiness(record(**changes), GMM, T)
    assert not a.dataset_ready and not a.operational_ready and needle in a.problem


@pytest.mark.parametrize("changes, needle", [
    ({"mic__frr": 2 / 30}, "M1"),            # 2 of 30 rejected = 6.7% > 5%
    ({"mic__n": 29}, "M3"),
    ({"mic__speakers": 4}, "M3"),
    ({"mic__threshold": 0.0}, "not made at"),
])
def test_microphone_failures(changes, needle):
    a = r.a01_readiness(record(**changes), GMM, T)
    assert a.dataset_ready and not a.operational_ready and needle in a.problem


def test_configured_threshold_must_be_the_calibrated_one():
    a = r.a01_readiness(record(), GMM, 0.0)  # demo_home still configures LLR 0.0
    assert not a.dataset_ready and "0 is not the dev-calibrated" in a.problem


def test_other_version_and_missing_record():
    assert "version" in r.a01_readiness(record(), "other", T).problem
    assert "no A01" in r.a01_readiness(None, GMM, T).problem


# ------------------------------------------------------------------ through ModelManager (real package)
@pytest.fixture
def home(tmp_path):
    src = DEMO_HOME / "artifacts" / "antispoof_gmm" / GMM
    if not (src / "config.json").is_file():
        pytest.skip("LFCC-GMM package not available")
    artifacts = tmp_path / "artifacts"
    shutil.copytree(src, artifacts / "antispoof_gmm" / GMM)
    return artifacts


def write_backend(artifacts: Path, threshold: float) -> None:
    (artifacts / "antispoof_backend.json").write_text(json.dumps(
        {"backend": "lfcc_gmm", "model_path": f"antispoof_gmm/{GMM}", "llr_threshold": threshold}), encoding="utf-8")


def test_manager_ready_only_when_operational(home, db):
    write_backend(home, T)
    manager = ModelManager(db, home, Settings())
    assert not manager.antispoof_status().ready  # no record yet
    db.register_model(GMM_MODEL_NAME, GMM, f"antispoof_gmm/{GMM}", metrics=record(mic=False)["metrics"])
    status = manager.antispoof_status()
    assert not status.ready and status.calibrated
    assert "Dataset A01 READY; operationally NOT READY" in status.message and r.SCOPE_STATEMENT in status.message
    assert status.metrics["a01_readiness"]["dataset_ready"] and not status.metrics["a01_readiness"]["operational_ready"]
    with pytest.raises(Exception):
        manager.load_antispoof()  # refused: authentication can never use it
    db.register_model(GMM_MODEL_NAME, GMM, f"antispoof_gmm/{GMM}", metrics=record()["metrics"])
    status = manager.antispoof_status()
    assert status.ready and "microphone validated" in status.message and r.SCOPE_STATEMENT in status.message
    detector = manager.load_antispoof()
    assert detector.threshold == T
    assert manager.antispoof_display(status).threshold_text == "LLR 0.1657"


def test_manager_with_unchanged_backend_threshold_stays_not_ready(home, db):
    write_backend(home, 0.0)  # the record exists but the threshold was never applied
    db.register_model(GMM_MODEL_NAME, GMM, f"antispoof_gmm/{GMM}", metrics=record()["metrics"])
    status = ModelManager(db, home, Settings()).antispoof_status()
    assert not status.ready and "Dataset A01 NOT READY" in status.message


def test_legacy_record_rule_unchanged(home, db):
    write_backend(home, 0.0)
    status = ModelManager(db, home, Settings()).antispoof_status()
    assert not status.ready and "UNCALIBRATED" in status.message
