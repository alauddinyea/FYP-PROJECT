"""Standalone LFCC-GMM inference (gmm_infer): synthetic data only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.audio.preprocessing import save_audio_file
from voice_auth.config.settings import Settings
from voice_auth.training import gmm_infer
from voice_auth.training.train_gmm_baseline import _lfcc_worker, gmm_params, lfcc_settings


def _fit(x, k, seed):
    from sklearn.mixture import GaussianMixture

    return GaussianMixture(n_components=k, covariance_type="diag", random_state=seed, max_iter=50).fit(x)


@pytest.fixture
def run_dir(tmp_path):
    """A fake A1 run folder: two small GMMs + report.json with the feature settings."""
    rng = np.random.default_rng(0)
    bona, spoof = _fit(rng.normal(0, 1, (400, 60)), 4, 0), _fit(rng.normal(0.5, 1.2, (400, 60)), 4, 1)
    d = tmp_path / "run"
    d.mkdir()
    np.savez(d / "gmm_bonafide.npz", **gmm_params(bona))
    np.savez(d / "gmm_spoof_full.npz", **gmm_params(spoof))
    settings = lfcc_settings(Settings())
    report = {"feature_settings": settings.to_dict(), "folds": {"full": {"dev_all": {"eer_threshold": 0.25}}}}
    (d / "report.json").write_text(json.dumps(report))
    return d, bona, spoof


def test_numpy_scoring_matches_sklearn(run_dir):
    d, bona, _ = run_dir
    x = np.random.default_rng(1).normal(0, 1, (50, 60))
    ours = gmm_infer.DiagGmm.load(d / "gmm_bonafide.npz").score_samples(x)
    np.testing.assert_allclose(ours, bona.score_samples(x), rtol=1e-9, atol=1e-9)


def test_score_file_reproduces_experiment_pipeline(tmp_path, run_dir):
    d, bona, spoof = run_dir
    wav = save_audio_file(tmp_path / "x.wav", synth_voice(seconds=2.0), SR)
    pair = gmm_infer.load_pair(d, "full")
    r = gmm_infer.score_file(wav, pair)
    # Same frames as the experiment worker, scored like utterance_scores (float16 frames, float64 maths).
    _, frames, err = _lfcc_worker((0, str(wav), pair.settings))
    x = np.asarray(frames, dtype=np.float64)
    expected = float(np.mean(bona.score_samples(x) - spoof.score_samples(x)))
    assert err == "" and r["llr"] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    assert r["frames"] == frames.shape[0] and r["threshold"] == 0.0 and r["threshold_status"] == "uncalibrated"
    assert r["predicted"] == ("BONAFIDE" if expected >= 0 else "SPOOF")
    assert r["total_ms"] >= r["feature_ms"] >= 0 and pair.dev_eer_threshold == 0.25


@pytest.mark.parametrize("threshold, label", [(-1e9, "BONAFIDE"), (1e9, "SPOOF")])
def test_threshold_decides(tmp_path, run_dir, threshold, label):
    wav = save_audio_file(tmp_path / "x.wav", synth_voice(), SR)
    r = gmm_infer.score_file(wav, gmm_infer.load_pair(run_dir[0]), threshold)
    assert r["predicted"] == label and r["threshold_status"] == "user-supplied (not stored)"


def test_eval_paths_refused_before_reading(tmp_path, run_dir):
    bad = tmp_path / "ASVspoof2019_LA_eval" / "flac" / "LA_E_1.flac"
    with pytest.raises(gmm_infer.InferenceError, match="evaluation"):
        gmm_infer.score_file(bad, gmm_infer.load_pair(run_dir[0]))
    with pytest.raises(gmm_infer.InferenceError, match="evaluation"):
        gmm_infer.dev_check(tmp_path / "ASVspoof2019_LA_eval", run_dir[0])


def test_missing_or_bad_model_files(tmp_path, run_dir, capsys):
    with pytest.raises(gmm_infer.InferenceError, match="not found"):
        gmm_infer.load_pair(run_dir[0], "heldout_A01")  # no gmm_spoof_heldout_A01.npz in the fake run
    with pytest.raises(gmm_infer.InferenceError, match="Unknown model"):
        gmm_infer.load_pair(run_dir[0], "A09")
    assert gmm_infer.main(["--run-dir", str(tmp_path / "nowhere"), "x.wav"]) == 2
    assert "report not found" in capsys.readouterr().out


def test_cli_prints_uncalibrated_label_and_reads_only(tmp_path, run_dir, capsys):
    d = run_dir[0]
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    wav = save_audio_file(tmp_path / "x.wav", synth_voice(), SR)
    assert gmm_infer.main(["--run-dir", str(d), str(wav)]) == 0
    out = capsys.readouterr().out
    assert "Threshold 0 (uncalibrated)" in out and "x.wav" in out
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before  # model files and report untouched
