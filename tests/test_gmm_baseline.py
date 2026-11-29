"""A1 LFCC-GMM baseline: synthetic data only (a tiny fake ASVspoof folder)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.test_training_pipeline import make_fake_asvspoof
from voice_auth.config.settings import Settings
from voice_auth.training import train_gmm_baseline as a1

SMALL = ["--components", "4", "--frames-per-class", "3000", "--max-iter", "30", "--workers", "0"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def run_a1(root, *extra):
    return a1.main(["--asvspoof-root", str(root), *SMALL, *extra])


def test_end_to_end_full_and_heldout_fold(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    assert run_a1(root, "--folds", "full,A02") == 0
    out = capsys.readouterr().out
    assert "dev only, not registered" in out

    (run_dir,) = (home / "artifacts" / "experiments" / "a1_lfcc_gmm").iterdir()
    report = json.loads((run_dir / "report.json").read_text())
    assert report["extraction"]["train"]["failed"] == 0 and report["extraction"]["train"]["dim"] == 60
    full, held = report["folds"]["full"], report["folds"]["heldout_A02"]
    assert full["spoof_training_attacks"] == ["A01", "A02"]
    assert held["spoof_training_attacks"] == ["A01"]  # held-out attack never trains the spoof GMM
    assert held["spoof_training_utterances"] == 12
    assert full["dev_all"]["n"] == 48 and "dev_heldout" not in full
    assert held["dev_heldout"]["n"] == 36 and held["dev_seen"]["n"] == 36
    assert set(full["per_attack_eer"]) == {"A01", "A02"}
    # synthetic "spoofs" are band-limited, so LFCC-GMM separates them
    assert full["dev_all"]["roc_auc"] > 0.9
    for name in ("gmm_bonafide.npz", "gmm_spoof_full.npz", "gmm_spoof_heldout_A02.npz",
                 "dev_scores_full.csv", "dev_scores_heldout_A02.csv"):
        assert (run_dir / name).is_file()
    scores = pd.read_csv(run_dir / "dev_scores_full.csv")
    assert len(scores) == 48 and np.isfinite(scores["score"]).all()


def test_never_touches_database_models_or_eval(tmp_path, home, monkeypatch):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=12)
    opened = []
    import soundfile

    original = soundfile.read
    monkeypatch.setattr(soundfile, "read", lambda f, *a, **k: (opened.append(str(f)), original(f, *a, **k))[1])
    assert run_a1(root, "--folds", "full") == 0
    assert not (home / "data").exists()  # settings were read only; no database created
    assert not (home / "artifacts" / "antispoof").exists()  # nothing registered or saved as a model
    assert opened and not any("eval" in p.lower() for p in opened)
    caches = sorted(p.name for p in (home / "artifacts" / "cache").iterdir())
    assert caches == ["a1_lfcc_var_dev.json", "a1_lfcc_var_dev.npy",
                      "a1_lfcc_var_train.json", "a1_lfcc_var_train.npy"]


def test_vad_off_uses_its_own_caches_and_folder(tmp_path, home):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=12)
    assert run_a1(root, "--folds", "full") == 0                      # default: VAD on (A1)
    assert run_a1(root, "--folds", "full", "--vad", "off") == 0
    caches = sorted(p.name for p in (home / "artifacts" / "cache").iterdir())
    assert "a1_lfcc_var_train.npy" in caches and "a2_lfcc_var_novad_train.npy" in caches
    (on_dir,) = (home / "artifacts" / "experiments" / "a1_lfcc_gmm").iterdir()
    (off_dir,) = (home / "artifacts" / "experiments" / "a2_vad_diagnostic").iterdir()
    on, off = (json.loads((d / "report.json").read_text()) for d in (on_dir, off_dir))
    assert on["vad"] == "on" and off["vad"] == "off" and "silence kept" in off["experiment"]
    # silence kept means more frames per file than with the VAD
    assert off["extraction"]["train"]["total_frames"] > on["extraction"]["train"]["total_frames"]
    meta = json.loads((home / "artifacts" / "cache" / "a1_lfcc_var_train.json").read_text())
    assert "vad" not in meta["key"]  # the A1 cache key is unchanged by the new option


def test_vad_off_worker_keeps_silence(tmp_path):
    import soundfile as sf

    from tests.conftest import SR, synth_voice

    path = tmp_path / "x.flac"
    sf.write(path, np.concatenate([np.zeros(SR, np.float32), synth_voice(seconds=2.0)]), SR, format="FLAC")
    settings = a1.lfcc_settings(Settings())
    _, with_vad, _ = a1._lfcc_worker((0, str(path), settings))
    _, without_vad, _ = a1._lfcc_worker((0, str(path), settings, False))
    assert without_vad.shape[0] > with_vad.shape[0] + 80  # at least the 1 s of leading silence


def test_eval_paths_are_refused_before_reading(tmp_path):
    bad = str(tmp_path / "ASVspoof2019_LA_eval" / "flac" / "LA_E_1.flac")
    assert a1.is_eval_path(bad) and a1.is_eval_path("x/ASVspoof2019.LA.cm.eval.trl.txt")
    assert not a1.is_eval_path(str(tmp_path / "ASVspoof2019_LA_dev" / "flac" / "LA_D_1.flac"))
    with pytest.raises(a1.ExperimentError):
        a1.refuse_eval_paths(["ok.flac", bad])
    index, feats, error = a1._lfcc_worker((0, bad, Settings()))
    assert feats is None and "refused" in error
    with pytest.raises(a1.ExperimentError):
        a1.build_frame_cache([bad], Settings(), tmp_path / "c.npy")
    assert not (tmp_path / "c.npy").exists()


def test_eval_root_refused(tmp_path, home, capsys):
    assert a1.main(["--asvspoof-root", str(tmp_path / "ASVspoof2019_LA_eval"), *SMALL]) == 2
    assert "evaluation partition" in capsys.readouterr().out


def test_cache_is_reused_and_never_overwritten(tmp_path):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=4)
    paths = sorted(str(p) for p in (root / "ASVspoof2019_LA_train" / "flac").glob("*.flac"))
    settings = a1.lfcc_settings(Settings())
    cache_file = tmp_path / "cache" / "a1_lfcc_var_train.npy"
    first = a1.build_frame_cache(paths, settings, cache_file)
    mtime = cache_file.stat().st_mtime_ns
    second = a1.build_frame_cache(paths, settings, cache_file)
    assert cache_file.stat().st_mtime_ns == mtime
    assert np.array_equal(np.asarray(first.frames), np.asarray(second.frames))
    assert first.ok.all() and first.offsets[-1] == first.frames.shape[0]
    with pytest.raises(a1.ExperimentError):  # different inputs: refused, not overwritten
        a1.build_frame_cache(paths[:-1], settings, cache_file)
    assert cache_file.stat().st_mtime_ns == mtime


def test_existing_output_folder_is_not_overwritten(tmp_path, home, monkeypatch):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=12)
    monkeypatch.setattr(a1, "timestamp_version", lambda: "v-fixed")
    existing = home / "artifacts" / "experiments" / "a1_lfcc_gmm" / "v-fixed"
    existing.mkdir(parents=True)
    (existing / "keep.txt").write_text("previous result")
    with pytest.raises(FileExistsError):
        run_a1(root, "--folds", "full")
    assert (existing / "keep.txt").read_text() == "previous result"


@pytest.mark.parametrize("folds, message", [("A09", "not in the training partition"), ("", "No folds")])
def test_bad_folds_refused(tmp_path, home, capsys, folds, message):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=4)
    assert run_a1(root, "--folds", folds) == 2
    assert message in capsys.readouterr().out


def test_cannot_hold_out_every_attack():
    df = pd.DataFrame({"label": [1, 0, 0], "system": ["-", "A01", "A01"]})
    with pytest.raises(a1.ExperimentError, match="no spoofed"):
        a1.parse_folds("A01", df)


def test_utterance_score_is_mean_frame_llr():
    class Fixed:
        def __init__(self, sign):
            self.sign = sign

        def score_samples(self, x):
            return self.sign * x[:, 0]

    frames = np.array([[1.0], [3.0], [10.0], [-2.0], [4.0]], dtype=np.float16)
    cache = a1.FrameCache(frames, np.array([0, 2, 2, 5]), np.array([True, False, True]), [])
    scores = a1.utterance_scores(Fixed(1.0), Fixed(-1.0), cache, chunk=2)
    # llr per frame = 2 * x
    assert scores[0] == pytest.approx(4.0) and np.isnan(scores[1]) and scores[2] == pytest.approx(8.0)


def test_sampling_uses_only_the_selected_utterances():
    frames = np.arange(10, dtype=np.float16).reshape(10, 1)
    cache = a1.FrameCache(frames, np.array([0, 4, 7, 10]), np.ones(3, bool), [])
    picked = a1.sample_frames(cache, np.array([1]), limit=100, seed=0)
    assert sorted(picked.ravel().tolist()) == [4.0, 5.0, 6.0]
    assert a1.sample_frames(cache, np.array([0, 2]), limit=3, seed=0).shape == (3, 1)
