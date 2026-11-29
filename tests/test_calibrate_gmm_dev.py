"""LFCC-GMM development calibration script (voice_auth.training.calibrate_gmm_dev).

Synthetic data only: a miniature ASVspoof 2019 LA folder (development AND a decoy evaluation
partition) in a temporary folder, the toy LFCC-GMM package used by the other tests, and a
temporary database. No real dataset, no project database.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from tests.conftest import SR, synth_voice
from tests.test_gmm_antispoof import make_package, toy_gmms
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.training import calibrate_gmm_dev as cal
from voice_auth.utils.metrics import compute_eer

SYSTEMS = ("-",) + cal.ATTACKS


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_dataset(root: Path, per_system: int = 3, rows: list[str] | None = None) -> Path:
    """Miniature LA layout: dev protocol + flac files, plus a DECOY eval partition that must never be read."""
    proto = root / "ASVspoof2019_LA_cm_protocols"
    proto.mkdir(parents=True)
    dev = root / "ASVspoof2019_LA_dev" / "flac"
    dev.mkdir(parents=True)
    lines, n = [], 0
    for system in SYSTEMS:
        for i in range(per_system):
            fid = f"LA_D_{1000000 + n:07d}"
            n += 1
            key = "bonafide" if system == "-" else "spoof"
            lines.append(f"LA_00{69 + i % 3} {fid} - {system} {key}")
            if key == "bonafide":
                sig = synth_voice(seconds=2.0, f0=110 + 15 * i, seed=n)
            else:
                sig = synth_voice(seconds=2.0, f0=180 + 10 * i, seed=n)
                sig = sig + 0.02 * np.random.default_rng(n).normal(size=sig.shape)
            sf.write(dev / f"{fid}.flac", np.clip(sig, -1, 1).astype(np.float32), SR)
    (proto / "ASVspoof2019.LA.cm.dev.trl.txt").write_text("\n".join(rows or lines) + "\n")
    ev = root / "ASVspoof2019_LA_eval" / "flac"
    ev.mkdir(parents=True)
    sf.write(ev / "LA_E_0000001.flac", synth_voice(seconds=2.0).astype(np.float32), SR)
    (proto / "ASVspoof2019.LA.cm.eval.trl.txt").write_text("LA_0001 LA_E_0000001 - A07 spoof\n")
    return root


def make_home(tmp: Path) -> Path:
    home = tmp / "home"
    make_package(home / "artifacts", toy_gmms())          # LFCC-GMM package + antispoof_backend.json (0.0)
    db = DatabaseManager(home / "data" / "voice_auth.db")  # a TEMPORARY database
    db.initialize()
    return home


@pytest.fixture
def setup(tmp_path):
    return make_home(tmp_path), make_dataset(tmp_path / "LA")


# ------------------------------------------------------------------ labels
def test_protocol_labels_bonafide_is_1_spoof_is_0(setup):
    _, root = setup
    df = cal.load_dev_protocol(root)
    assert set(df["system"]) == set(SYSTEMS) and len(df) == 21
    assert (df.loc[df["system"] == "-", "label"] == 1).all()
    assert (df.loc[df["system"] != "-", "label"] == 0).all()
    assert (df["key"] == "bonafide").sum() == 3 and df["file_id"].str.startswith("LA_D_").all()


@pytest.mark.parametrize("bad_row, message", [
    ("LA_0069 LA_D_9999999 - A01 bonafide", "inconsistent"),     # bona fide label with an attack system
    ("LA_0069 LA_D_9999998 - - spoof", "inconsistent"),          # spoof label without an attack system
    ("LA_0069 LA_D_9999997 - A07 spoof", "Unexpected attack"),   # an eval-only attack in dev
    ("LA_0069 LA_T_9999996 - - bonafide", "LA_D_"),              # a training file ID
])
def test_inconsistent_protocols_are_refused(tmp_path, bad_row, message):
    root = make_dataset(tmp_path / "LA")
    proto = root / "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.dev.trl.txt"
    fid = bad_row.split()[1]
    sf.write(root / "ASVspoof2019_LA_dev" / "flac" / f"{fid}.flac", synth_voice().astype(np.float32), SR)
    proto.write_text(proto.read_text() + bad_row + "\n")
    with pytest.raises(cal.CalibrationError, match=message):
        cal.load_dev_protocol(root)


# ------------------------------------------------------------------ threshold direction and EER
def test_threshold_direction_score_at_threshold_is_accepted_as_bonafide():
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([2.0, 0.5, -1.0, 0.5, -0.5, -3.0])
    r = cal.rates_at(labels, scores, 0.5)
    assert r["bonafide_rejected"] == 1 and r["frr"] == pytest.approx(1 / 3)   # -1.0 < 0.5 rejected
    assert r["spoof_accepted"] == 1 and r["far"] == pytest.approx(1 / 3)      # 0.5 >= 0.5 accepted
    higher = cal.rates_at(labels, scores, 10.0)                                # higher threshold = stricter
    assert higher["far"] == 0.0 and higher["frr"] == 1.0
    assert r["confusion_matrix"] == [[2, 1], [1, 2]]  # rows: true spoof, true bona fide


def test_eer_known_values():
    assert compute_eer([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])[0] == 0.0                # separable
    eer, thr = compute_eer([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])                       # one overlap each way
    assert eer == pytest.approx(0.5) and thr == pytest.approx(0.6)
    rng = np.random.default_rng(0)                                                   # Gaussian check
    y = np.r_[np.ones(20000), np.zeros(20000)].astype(int)
    s = np.r_[rng.normal(1.0, 1, 20000), rng.normal(-1.0, 1, 20000)]
    assert compute_eer(y, s)[0] == pytest.approx(0.1587, abs=0.01)                   # Phi(-1)


def test_metrics_select_the_dev_eer_threshold_and_genuine_rejection_rate():
    rng = np.random.default_rng(1)
    rows = []
    for system, mu in (("-", 2.0), ("A01", -2.0), ("A02", -2.0), ("A03", -1.5), ("A04", 1.5), ("A05", -2.0),
                       ("A06", -1.0)):
        for i in range(200):
            rows.append({"file_id": f"LA_D_{len(rows):07d}", "speaker": f"LA_00{69 + i % 5}", "system": system,
                         "label": int(system == "-"), "llr": rng.normal(mu, 1.0), "quality_ok": True, "error": ""})
    df = pd.DataFrame(rows)
    df["llr_no_vad"], df["ll_bonafide"], df["ll_spoof"] = df["llr"], -50.0, -50.0 - df["llr"]
    df["frac_frames_bonafide"], df["speech_s"], df["duration_s"] = 0.5, 2.0, 2.5
    m = cal.compute_metrics(df, None, configured=0.0, with_bootstrap=True)
    eer, thr = compute_eer(df["label"], df["llr"])
    assert m["overall"]["eer"] == eer and m["overall"]["eer_threshold"] == thr
    assert m["overall"]["genuine_rejection_rate_at_selected"] == m["overall"]["at_selected_threshold"]["frr"]
    lo, hi = m["overall"]["bootstrap"]["eer_ci95"]
    assert lo <= eer <= hi
    assert m["per_attack"]["A04"]["eer"] > 0.3 > m["per_attack"]["A01"]["eer"]       # the hard attack is kept
    assert set(m["per_attack"]) == set(cal.ATTACKS)                                  # nothing excluded
    assert m["criterion"]["meets_dev_figure"] == (eer <= 0.15) and "DEVELOPMENT EVIDENCE ONLY" in m["note"]


def test_cohens_d():
    a, b = np.array([[1.0, 0.0], [3.0, 0.0], [2.0, 1.0]]), np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    d = cal.cohens_d(a, b)
    assert d[0] == pytest.approx(1.0) and d[1] == pytest.approx(0.0)


# ------------------------------------------------------------------ safety
def test_evaluation_partition_root_is_refused(tmp_path):
    root = make_dataset(tmp_path / "LA")
    with pytest.raises(cal.CalibrationError, match="evaluation"):
        cal.load_dev_protocol(root / "ASVspoof2019_LA_eval")


def test_worker_refuses_an_evaluation_path():
    with pytest.raises(cal.CalibrationError, match="evaluation"):
        cal.score_one((0, r"C:\x\ASVspoof2019_LA_eval\flac\LA_E_1.flac"))


def _run(home, root, out, extra=()):
    return cal.main(["--home", str(home), "--out", str(out), "--asvspoof-root", str(root),
                     "--workers", "1", "--no-bootstrap", *extra])


def test_full_run_reads_only_dev_and_changes_no_database_or_threshold(setup, tmp_path, monkeypatch):
    home, root = setup
    db_file, backend = home / "data" / "voice_auth.db", home / "artifacts" / "antispoof_backend.json"
    before = {p: _sha(p) for p in (db_file, backend, *sorted((home / "artifacts" / "antispoof_gmm").rglob("*.*")))}
    read: list[str] = []
    real_load = cal.load_audio_file
    monkeypatch.setattr(cal, "load_audio_file", lambda p: (read.append(str(p)), real_load(p))[1])

    def forbidden(*a, **k):
        raise AssertionError("DatabaseManager.initialize must never be called")

    monkeypatch.setattr(DatabaseManager, "initialize", forbidden)
    out = tmp_path / "out"
    assert _run(home, root, out) == 0
    assert len(read) == 21 and all("ASVspoof2019_LA_dev" in p for p in read)     # dev only
    assert not any("eval" in p.lower() for p in read)
    assert {p: _sha(p) for p in before} == before                                 # database, threshold, model
    assert json.loads(backend.read_text())["llr_threshold"] == 0.0
    run = json.loads((out / "run_info.json").read_text())
    assert run["inputs_unchanged"] and run["configured_threshold"] == 0.0 and run["partition"] == "dev"
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["counts"]["files"] == 21 and set(metrics["per_attack"]) <= set(cal.ATTACKS)
    assert metrics["application_path_check"]["max_abs_diff_vs_predict"] < 1e-9   # same path as authentication
    scores = pd.read_csv(out / "dev_scores.csv")
    assert set(scores["label"]) == {0, 1} and (scores.loc[scores["system"] == "-", "label"] == 1).all()
    for name in ("dev_scores.csv", "metrics.json", "run_info.json", "OUTPUT_SHA256.txt", "llr_by_attack.png"):
        assert (out / name).is_file()


def test_existing_output_folder_is_never_overwritten(setup, tmp_path):
    home, root = setup
    out = tmp_path / "exists"
    out.mkdir()
    (out / "keep.txt").write_text("previous result")
    with pytest.raises(cal.CalibrationError, match="already exists"):
        _run(home, root, out)
    assert (out / "keep.txt").read_text() == "previous result"


def test_settings_are_read_without_writing_the_database(setup):
    home, _ = setup
    db_file = home / "data" / "voice_auth.db"
    digest, mtime = _sha(db_file), db_file.stat().st_mtime_ns
    settings, source = cal.read_settings(db_file)
    assert source.startswith("read-only") and settings.sample_rate == 16000
    assert _sha(db_file) == digest and db_file.stat().st_mtime_ns == mtime


def test_a_non_lfcc_backend_is_refused(setup, tmp_path):
    home, root = setup
    (home / "artifacts" / "antispoof_backend.json").write_text(json.dumps({"backend": "cnn"}))
    with pytest.raises(cal.CalibrationError, match="LFCC-GMM"):
        _run(home, root, tmp_path / "out")
