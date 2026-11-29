"""A2a-1 silence-only probe: synthetic data only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import SR, synth_voice
from tests.test_training_pipeline import make_fake_asvspoof
from voice_auth.config.settings import Settings
from voice_auth.training import silence_probe as probe


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_silence_features_measure_padding():
    voice = synth_voice(seconds=2.0)  # 0.5 s near-silence at both ends
    pad = np.zeros(SR, dtype=np.float32)
    feats = probe.silence_features(np.concatenate([pad, voice]), SR, Settings())
    assert feats["duration_s"] == pytest.approx(4.0, abs=0.01)
    assert feats["leading_silence_s"] > 1.3          # 1 s of zeros + 0.5 s quiet start
    assert 0.3 < feats["trailing_silence_s"] < 0.8
    assert 0.0 < feats["nonspeech_ratio"] < 1.0 and feats["n_segments"] >= 1


def test_silence_features_of_pure_silence():
    feats = probe.silence_features(np.zeros(SR, dtype=np.float32), SR, Settings())
    assert feats["nonspeech_ratio"] == 1.0 and feats["n_segments"] == 0.0


def test_worker_refuses_eval_paths(tmp_path):
    bad = str(tmp_path / "ASVspoof2019_LA_eval" / "flac" / "x.flac")
    index, feats, error = probe._silence_worker((3, bad, Settings()))
    assert index == 3 and feats is None and "refused" in error


def test_end_to_end_probe(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    assert probe.main(["--asvspoof-root", str(root), "--folds", "full,A02", "--workers", "0"]) == 0
    assert "dev only, diagnostic" in capsys.readouterr().out
    (run_dir,) = (home / "artifacts" / "experiments" / "a2_silence_probe").iterdir()
    report = json.loads((run_dir / "report.json").read_text())
    assert report["extraction"]["dev"]["failed"] == 0
    full, held = report["folds"]["full"], report["folds"]["heldout_A02"]
    assert held["training_attacks"] == ["A01"] and full["training_attacks"] == ["A01", "A02"]
    assert held["dev_heldout"]["n"] == 36 and set(full["per_attack_eer"]) == {"A01", "A02"}
    assert set(full["coefficients_standardized"]) == set(probe.FEATURES)
    assert set(report["dev_univariate_auc_per_attack"]) == {"A01", "A02"}
    scores = pd.read_csv(run_dir / "dev_scores_full.csv")
    assert len(scores) == 48 and scores["score"].between(0, 1).all()
    assert not (home / "data").exists() and not (home / "artifacts" / "antispoof").exists()
    assert not (home / "artifacts" / "cache").exists()  # the probe writes no caches


def test_eval_root_refused(tmp_path, home, capsys):
    assert probe.main(["--asvspoof-root", str(tmp_path / "ASVspoof2019_LA_eval")]) == 2
    assert "evaluation partition" in capsys.readouterr().out
