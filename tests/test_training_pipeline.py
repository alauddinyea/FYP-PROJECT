"""End-to-end tests of the dataset loader and the training/evaluation scripts
using a tiny fake ASVspoof-style folder of synthetic FLAC files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import SR, synth_spoof, synth_voice
from voice_auth.audio.preprocessing import save_audio_file
from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseManager
from voice_auth.models.antispoof_model import MODEL_NAME
from voice_auth.models.model_manager import (
    MAX_ANTISPOOF_EVAL_EER,
    SPEAKER_CALIBRATION_NAME,
    SPEAKER_THRESHOLD_NAME,
    ModelManager,
)
from voice_auth.training import asvspoof, evaluate_antispoof, evaluate_speaker, train_antispoof
from voice_auth.training.feature_pipeline import extract_fixed_features


def _write_flac(path, audio):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, SR, format="FLAC")


def make_fake_asvspoof(root, per_class: int = 8):
    """Minimal LA-style layout: protocols + flac folders for train/dev/eval."""
    (root / asvspoof.PROTOCOL_DIR).mkdir(parents=True)
    for p_index, (partition, (audio_dir, protocol)) in enumerate(asvspoof.PARTITIONS.items()):
        lines = []
        for i in range(per_class):
            seed = 100 * p_index + i
            speaker = f"LA_00{i % 3}"
            bona_id, spoof_id = f"LA_{partition}_B{i:03d}", f"LA_{partition}_S{i:03d}"
            _write_flac(root / audio_dir / "flac" / f"{bona_id}.flac", synth_voice(f0=90 + 7 * i, seed=seed))
            _write_flac(root / audio_dir / "flac" / f"{spoof_id}.flac", synth_spoof(f0=90 + 7 * i, seed=seed))
            lines += [f"{speaker} {bona_id} - - bonafide", f"{speaker} {spoof_id} - A0{1 + i % 2} spoof"]
        (root / asvspoof.PROTOCOL_DIR / protocol).write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_AUTH_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


# --------------------------------------------------------------- protocols
def test_read_protocol_and_partition(tmp_path):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=3)
    df = asvspoof.load_partition(root, "train")
    assert asvspoof.describe(df) == {"n": 6, "bonafide": 3, "spoof": 3}
    assert set(df["system"]) == {"-", "A01", "A02"}
    assert all(p.endswith(".flac") for p in df["path"])


def test_missing_dataset_gives_clear_error(tmp_path):
    with pytest.raises(asvspoof.DatasetError, match="not found"):
        asvspoof.load_partition(tmp_path / "nope", "train")
    with pytest.raises(asvspoof.DatasetError, match="not found"):
        asvspoof.load_partition("", "train")
    with pytest.raises(asvspoof.DatasetError, match="Unknown partition"):
        asvspoof.load_partition(tmp_path, "test")


def test_missing_audio_files_are_dropped(tmp_path):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=3)
    next((root / "ASVspoof2019_LA_dev" / "flac").glob("*.flac")).unlink()
    assert len(asvspoof.load_partition(root, "dev")) == 5


def test_bad_protocol_label(tmp_path):
    proto = tmp_path / "p.txt"
    proto.write_text("LA_0001 LA_T_1 - - genuine\n")
    with pytest.raises(asvspoof.DatasetError, match="Unknown labels"):
        asvspoof.read_protocol(proto)


def test_stratified_subset_keeps_ratio():
    import pandas as pd

    df = pd.DataFrame({"label": [1] * 100 + [0] * 900})
    sub = asvspoof.stratified_subset(df, 100, seed=0)
    assert len(sub) == 100 and sub["label"].sum() == 10
    assert asvspoof.stratified_subset(df, None, 0) is df


# --------------------------------------------------------- feature caching
def test_feature_cache_reused(tmp_path):
    settings = Settings()
    paths = []
    for i in range(3):
        paths.append(str(save_audio_file(tmp_path / f"{i}.wav", synth_voice(seed=i), SR)))
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"corrupt")
    paths.append(str(bad))
    cache = tmp_path / "cache" / "x.npy"
    feats, ok = extract_fixed_features(paths, settings, cache)
    assert feats.shape == (4, 60, settings.antispoof_frames)
    assert ok.tolist() == [True, True, True, False]
    mtime = cache.stat().st_mtime_ns
    feats2, ok2 = extract_fixed_features(paths, settings, cache)
    assert cache.stat().st_mtime_ns == mtime and np.array_equal(ok, ok2)
    assert np.array_equal(np.asarray(feats), np.asarray(feats2))


def _cache_paths(tmp_path, n=5):
    return [str(save_audio_file(tmp_path / f"{i}.wav", synth_voice(seed=i), SR)) for i in range(n)]


def test_feature_cache_flushes_in_small_batches(tmp_path, monkeypatch):
    """Periodic flushes; the written cache is identical to a single-flush write."""
    import gc

    from voice_auth.training import feature_pipeline

    settings, paths = Settings(), _cache_paths(tmp_path)
    flushes = []
    original = np.memmap.flush
    monkeypatch.setattr(np.memmap, "flush", lambda self: (flushes.append(1), original(self))[1])
    batched, ok = extract_fixed_features(paths, settings, tmp_path / "c" / "batched.npy", flush_every=2)
    assert len(flushes) == 2 + 1  # after items 2 and 4, then the final flush
    flushes.clear()
    single, ok2 = extract_fixed_features(paths, settings, tmp_path / "c" / "single.npy", flush_every=10_000)
    assert len(flushes) == 1
    assert feature_pipeline.FLUSH_EVERY == 256
    assert batched.dtype == np.float16 and batched.shape == (5, 60, settings.antispoof_frames)
    assert np.array_equal(np.asarray(batched), np.asarray(single)) and np.array_equal(ok, ok2)
    meta = json.loads((tmp_path / "c" / "batched.json").read_text())
    assert meta["complete"] is True and set(meta["key"]) == {"paths", "settings"}  # key format unchanged
    del batched, single
    gc.collect()
    with pytest.raises(ValueError):
        extract_fixed_features(paths, settings, tmp_path / "c" / "x.npy", flush_every=0)


@pytest.mark.parametrize("sidecar", [None, {"complete": False}])
def test_incomplete_feature_cache_is_refused_and_untouched(tmp_path, sidecar):
    from voice_auth.training.feature_pipeline import FeatureCacheError

    paths = _cache_paths(tmp_path, n=2)
    cache = tmp_path / "c" / "train_spectrogram.npy"
    cache.parent.mkdir()
    cache.write_bytes(b"partial data")
    if sidecar is not None:
        sidecar["key"] = {"paths": paths, "settings": Settings().to_dict()}
        cache.with_suffix(".json").write_text(json.dumps(sidecar))
    mtime = cache.stat().st_mtime_ns
    with pytest.raises(FeatureCacheError, match="Incomplete feature cache"):
        extract_fixed_features(paths, Settings(), cache)
    assert cache.read_bytes() == b"partial data" and cache.stat().st_mtime_ns == mtime
    assert cache.with_suffix(".json").exists() == (sidecar is not None)


def test_interrupted_cache_write_is_marked_incomplete(tmp_path, monkeypatch):
    from voice_auth.training import feature_pipeline

    paths = _cache_paths(tmp_path, n=3)
    cache = tmp_path / "c" / "x.npy"

    def failing(*args, **kwargs):
        yield 0, np.zeros((60, 10), np.float32), ""
        raise OSError("simulated I/O device error")

    monkeypatch.setattr(feature_pipeline, "iter_features", failing)
    with pytest.raises(OSError, match="simulated"):
        extract_fixed_features(paths, Settings(), cache)
    import gc

    gc.collect()
    assert json.loads(cache.with_suffix(".json").read_text())["complete"] is False
    monkeypatch.undo()
    with pytest.raises(feature_pipeline.FeatureCacheError):
        extract_fixed_features(paths, Settings(), cache)  # never reused afterwards


# ------------------------------------------------------- scripts end-to-end
def test_train_and_evaluate_scripts(tmp_path, home, capsys):
    # Enough files and steps for BatchNorm's running statistics to settle; a
    # smaller run is (correctly) rejected by the collapsed-score check.
    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))

    def status():
        return ModelManager(db, home / "artifacts", db.load_settings()).antispoof_status()

    # 1. Training registers the model but never sets the threshold.
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0"]) == 0
    record = db.get_active_model(MODEL_NAME)
    assert record is not None and "dev" in record["metrics"]
    config = json.loads((home / "artifacts" / record["path"] / "config.json").read_text())
    assert config["status"] == "trained" and config["collapse_reason"] is None
    # Without --exclude-attacks, all attacks are used and no held-out report is written.
    assert "excluded_attacks" not in config["training"]
    assert config["training"]["train_partition"]["spoof"] == 24
    assert config["training"]["dev_partition"]["spoof"] == 24
    assert not (home / "artifacts" / record["path"] / "heldout_dev.json").exists()
    assert config["feature_settings"]["antispoof_feature"] == "mfcc"
    assert sorted(p.name for p in (home / "artifacts" / "cache").glob("*.npy")) == ["dev.npy", "train.npy"]
    assert "augmentation" not in config["training"] and config["input_shape"] == [60, 200, 1]
    saved = db.load_settings()
    assert saved.asvspoof_root == str(root.resolve())
    assert saved.antispoof_threshold == 0.5
    assert not status().ready and "NOT calibrated" in status().message

    # 2. Eval is refused before dev calibration and leaves no record.
    assert evaluate_antispoof.main(["--partition", "eval", "--workers", "0"]) == 2
    assert "NOT calibrated" in capsys.readouterr().out
    assert "eval" not in db.get_active_model(MODEL_NAME)["metrics"]

    # 3. Dev calibration on the live (sliding-window) scoring path.
    assert evaluate_antispoof.main(["--partition", "dev", "--apply-threshold", "--workers", "0"]) == 0
    metrics = db.get_active_model(MODEL_NAME)["metrics"]
    assert metrics["dev"] == record["metrics"]["dev"]  # training's crop-based record is kept
    dev_live = metrics["dev_inference"]
    assert dev_live["n"] == 48
    expected = min(max(round(dev_live["eer_threshold"], 4), 0.001), 0.999)
    assert metrics["calibration"] == {"partition": "dev", "scoring": "sliding_window_mean",
                                      "threshold": expected, "n": 48, "eer": dev_live["eer"]}
    assert db.load_settings().antispoof_threshold == pytest.approx(expected)
    assert not status().ready and "NOT evaluated" in status().message

    # 4. One full eval at the calibrated threshold; the synthetic task passes the EER limit.
    assert evaluate_antispoof.main(["--partition", "eval", "--workers", "0"]) == 0
    metrics = db.get_active_model(MODEL_NAME)["metrics"]["eval"]
    assert metrics["n"] == 48 and metrics["threshold"] == pytest.approx(expected)
    assert metrics["eer"] <= MAX_ANTISPOOF_EVAL_EER
    report = json.loads((home / "artifacts" / record["path"] / "eval_eval" / "metrics.json").read_text())
    assert set(report["per_attack_eer"]) == {"A01", "A02"}
    assert "Report:" in capsys.readouterr().out
    assert status().ready and status().calibrated

    # 5. Eval runs once per model.
    assert evaluate_antispoof.main(["--partition", "eval", "--workers", "0"]) == 2
    assert "already has an eval result" in capsys.readouterr().out

    # 6. A manually changed threshold is not the calibration: NOT READY.
    changed = db.load_settings()
    changed.antispoof_threshold = 0.42
    db.save_settings(changed)
    assert not status().ready and "not the dev-calibrated threshold" in status().message


def test_train_apply_threshold_refused(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA")
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    assert train_antispoof.main(["--asvspoof-root", str(root), "--workers", "0", "--apply-threshold"]) == 2
    assert "Refusing --apply-threshold" in capsys.readouterr().out
    assert db.get_active_model(MODEL_NAME) is None
    assert db.load_settings().antispoof_threshold == 0.5


def test_without_attacks_keeps_bona_fide():
    systems = np.array(["-", "A01", "A02", "-", "A02", "A03"])
    split = train_antispoof.Split(np.zeros((6, 2, 2)), np.array([1, 0, 0, 1, 0, 0]), np.array([0, 1, 2, 3, 4, 5]))
    kept = train_antispoof.without_attacks(split, systems, ["A02"])
    assert kept.indices.tolist() == [0, 1, 3, 5]
    assert kept.features is split.features and kept.labels is split.labels
    assert train_antispoof.parse_attacks(" a02, A01,a02 ") == ["A01", "A02"]
    assert train_antispoof.parse_attacks(None) == []


def test_train_exclude_attacks(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02"]) == 0
    out = capsys.readouterr().out
    assert "HELD-OUT ATTACK EXPERIMENT" in out and "Next:" not in out
    # Never registered and never changes the threshold.
    assert db.get_active_model(MODEL_NAME) is None
    assert db.load_settings().antispoof_threshold == 0.5

    (model_dir,) = (home / "artifacts" / "antispoof").iterdir()
    config = json.loads((model_dir / "config.json").read_text())
    training = config["training"]
    assert training["excluded_attacks"] == ["A02"]
    # A02 (12 of the 24 spoofs per partition) is absent from training and early stopping.
    assert training["train_partition"] == {"n": 36, "bonafide": 24, "spoof": 12, "subset_limit": None}
    assert training["dev_partition"] == {"n": 36, "bonafide": 24, "spoof": 12, "subset_limit": None}
    assert training["train_size"] == 36 and training["dev_size"] == 36

    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert held["excluded_attacks"] == ["A02"]
    assert held["dev_all"]["n"] == 48
    assert held["dev_seen"]["n"] == 36 and held["dev_heldout"]["n"] == 36
    assert set(held["per_attack_eer"]) == {"A01", "A02"}
    assert held["dev_seen"]["eer"] == pytest.approx(held["per_attack_eer"]["A01"])
    assert held["dev_heldout"]["eer"] == pytest.approx(held["per_attack_eer"]["A02"])


def test_train_lfcc_experiment(tmp_path, home, capsys):
    from dataclasses import replace

    from voice_auth.models.antispoof_model import AntiSpoofDetector, ModelNotReadyError

    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02", "--features", "lfcc"]) == 0
    out = capsys.readouterr().out
    assert "features: lfcc" in out and "HELD-OUT ATTACK EXPERIMENT (dev only, lfcc" in out
    # Stored settings are unchanged and nothing is registered.
    stored = db.load_settings()
    assert stored.antispoof_feature == "mfcc" and stored.antispoof_threshold == 0.5
    assert db.get_active_model(MODEL_NAME) is None
    # LFCC features are cached separately from the MFCC cache names.
    cache = home / "artifacts" / "cache"
    assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_lfcc.npy", "train_lfcc.npy"]

    (model_dir,) = (home / "artifacts" / "antispoof").iterdir()
    config = json.loads((model_dir / "config.json").read_text())
    assert config["status"] == "trained"
    assert config["feature_settings"]["antispoof_feature"] == "lfcc"
    assert config["feature_settings"]["n_lfcc_filters"] == 20
    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert set(held["per_attack_eer"]) == {"A01", "A02"} and held["dev_all"]["n"] == 48
    # Only loadable with matching LFCC settings.
    with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
        AntiSpoofDetector.load(model_dir, stored)
    lfcc = replace(stored, antispoof_feature="lfcc")
    AntiSpoofDetector.load(model_dir, lfcc)
    with pytest.raises(ModelNotReadyError, match="n_lfcc_filters"):
        AntiSpoofDetector.load(model_dir, replace(lfcc, n_lfcc_filters=30))


def test_train_augmented_lfcc_experiment(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02", "--features", "lfcc",
                                 "--augment"]) == 0
    out = capsys.readouterr().out
    assert "Extracting augmented train copies" in out and "(dev only, lfcc, augmented," in out
    stored = db.load_settings()
    assert stored.antispoof_feature == "mfcc" and stored.antispoof_threshold == 0.5
    assert db.get_active_model(MODEL_NAME) is None
    # Train: original and augmented 300-frame copies; dev: the ordinary 200-frame features.
    cache = home / "artifacts" / "cache"
    assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_lfcc.npy", "train_lfcc_aug300.npy",
                                                          "train_lfcc_crop300.npy"]
    assert np.load(cache / "dev_lfcc.npy", mmap_mode="r").shape == (48, 60, 200)

    (model_dir,) = (home / "artifacts" / "antispoof").iterdir()
    config = json.loads((model_dir / "config.json").read_text())
    assert config["status"] == "trained" and config["input_shape"] == [60, 200, 1]
    augmentation = config["training"]["augmentation"]
    assert augmentation["random_crop_frames"] == 200 and augmentation["crop_source_frames"] == 300
    assert augmentation["augmented_prob"] == 0.5 and augmentation["augmented_failures_all_train"] == 0
    assert augmentation["snr_db"] == [15.0, 40.0] and augmentation["seed"] == 42
    # Augmentation never changes which files or labels are used.
    assert config["training"]["train_partition"] == {"n": 36, "bonafide": 24, "spoof": 12, "subset_limit": None}
    assert config["training"]["train_size"] == 36 and config["training"]["dev_size"] == 36
    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert held["dev_all"]["n"] == 48 and set(held["per_attack_eer"]) == {"A01", "A02"}


def test_train_spectrogram_experiment(tmp_path, home, capsys):
    from voice_auth.models.antispoof_model import AntiSpoofDetector, ModelNotReadyError

    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02", "--features", "spectrogram"]) == 0
    out = capsys.readouterr().out
    assert "features: spectrogram" in out and "HELD-OUT ATTACK EXPERIMENT (dev only, spectrogram," in out
    stored = db.load_settings()
    assert stored.antispoof_feature == "mfcc" and stored.antispoof_threshold == 0.5
    assert db.get_active_model(MODEL_NAME) is None
    # Separate cache files with all 257 bins.
    cache = home / "artifacts" / "cache"
    assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_spectrogram.npy", "train_spectrogram.npy"]
    assert np.load(cache / "train_spectrogram.npy", mmap_mode="r").shape == (48, 257, 200)

    (model_dir,) = (home / "artifacts" / "antispoof").iterdir()
    config = json.loads((model_dir / "config.json").read_text())
    assert config["status"] == "trained" and config["architecture"] == "cnn"
    assert config["input_shape"] == [257, 200, 1] and len(config["norm_mean"]) == 257
    assert config["feature_settings"]["antispoof_feature"] == "spectrogram"
    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert set(held["per_attack_eer"]) == {"A01", "A02"} and held["dev_all"]["n"] == 48
    with pytest.raises(ModelNotReadyError, match="antispoof_feature"):
        AntiSpoofDetector.load(model_dir, stored)
    AntiSpoofDetector.load(model_dir, Settings(antispoof_frames=200, antispoof_feature="spectrogram"))


def test_max_freq_hz_keeps_low_bins_for_train_dev_and_heldout(tmp_path, home, capsys):
    """--max-freq-hz 7000: same data, split, seed and caches as the full-band run, only bins
    0-223 are used everywhere; the normalization equals the first 224 values of the full run."""
    import hashlib

    import pandas as pd

    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    db_file = home / "data" / "voice_auth.db"
    before = hashlib.sha256(db_file.read_bytes()).hexdigest()
    common = ["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8", "--workers", "0",
              "--exclude-attacks", "a02", "--features", "spectrogram"]
    assert train_antispoof.main([*common, "--experiment-dir", "full_band"]) == 0
    cache = home / "artifacts" / "cache"
    stamps = {p.name: p.stat().st_mtime_ns for p in cache.iterdir()}
    capsys.readouterr()
    assert train_antispoof.main([*common, "--experiment-dir", "low_band", "--max-freq-hz", "7000"]) == 0
    assert "Keeping 224 of 257 frequency bins (centres 0-6968.75 Hz" in capsys.readouterr().out
    assert {p.name: p.stat().st_mtime_ns for p in cache.iterdir()} == stamps  # caches reused, not rewritten
    assert np.load(cache / "train_spectrogram.npy", mmap_mode="r").shape == (48, 257, 200)
    assert hashlib.sha256(db_file.read_bytes()).hexdigest() == before
    assert db.get_active_model(MODEL_NAME) is None

    (full_dir,) = (home / "artifacts" / "experiments" / "full_band").iterdir()
    (low_dir,) = (home / "artifacts" / "experiments" / "low_band").iterdir()
    full, low = (json.loads((d / "config.json").read_text()) for d in (full_dir, low_dir))
    assert full["input_shape"] == [257, 200, 1] and low["input_shape"] == [224, 200, 1]
    assert low["training"]["max_freq_hz"] == 7000 and low["training"]["n_freq_bins"] == 224
    assert "max_freq_hz" not in full["training"]
    assert len(low["norm_mean"]) == 224
    np.testing.assert_allclose(low["norm_mean"], full["norm_mean"][:224], rtol=1e-6)
    np.testing.assert_allclose(low["norm_std"], full["norm_std"][:224], rtol=1e-6)
    for key in ("excluded_attacks", "train_partition", "dev_partition"):
        assert low["training"][key] == full["training"][key]
    held_full, held_low = (json.loads((d / "heldout_dev.json").read_text()) for d in (full_dir, low_dir))
    for subset in ("dev_all", "dev_seen", "dev_heldout"):
        assert held_low[subset]["n"] == held_full[subset]["n"]  # identical held-out protocol
    assert len(pd.read_csv(low_dir / "heldout_dev_scores.csv")) == 48


def test_keep_low_bins_is_a_view_of_the_first_rows():
    from voice_auth.training.train_antispoof import Split, keep_low_bins, max_freq_bins

    feats = np.arange(2 * 257 * 3, dtype=np.float16).reshape(2, 257, 3)
    split = keep_low_bins(Split(feats, np.array([0, 1]), np.array([0, 1]), augmented=feats + 1), 224)
    assert split.features.shape == (2, 224, 3) and np.shares_memory(split.features, feats)
    assert np.array_equal(split.features, feats[:, :224]) and np.array_equal(split.augmented, feats[:, :224] + 1)
    settings = Settings()  # 16 kHz, n_fft 512: 31.25 Hz per bin
    assert max_freq_bins(7000, settings) == 224 and max_freq_bins(7500, settings) == 240
    assert max_freq_bins(7010, settings) == 225  # bin 224 (7000 Hz) is below 7010 Hz


def test_train_spectrogram_refused_without_experiment_flag(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA")
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    before = db.load_settings()
    assert train_antispoof.main(["--asvspoof-root", str(root), "--workers", "0", "--features", "spectrogram"]) == 2
    assert "Refusing --features spectrogram: the configured antispoof_feature is 'mfcc'" in capsys.readouterr().out
    assert db.load_settings() == before and db.get_active_model(MODEL_NAME) is None
    assert not (home / "artifacts").exists()


def test_train_lcnn_experiment(tmp_path, home, capsys):
    from voice_auth.models.antispoof_model import AntiSpoofDetector

    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200))
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02", "--features", "lfcc",
                                 "--model", "lcnn"]) == 0
    assert "(dev only, lfcc, lcnn," in capsys.readouterr().out
    stored = db.load_settings()
    assert stored.antispoof_feature == "mfcc" and stored.antispoof_threshold == 0.5
    assert db.get_active_model(MODEL_NAME) is None
    # The LCNN reuses the ordinary LFCC caches.
    cache = home / "artifacts" / "cache"
    assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_lfcc.npy", "train_lfcc.npy"]

    (model_dir,) = (home / "artifacts" / "antispoof").iterdir()
    config = json.loads((model_dir / "config.json").read_text())
    assert config["status"] == "trained" and config["architecture"] == "lcnn"
    assert config["input_shape"] == [60, 200, 1]
    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert held["dev_all"]["n"] == 48 and set(held["per_attack_eer"]) == {"A01", "A02"}
    detector = AntiSpoofDetector.load(model_dir, Settings(antispoof_frames=200, antispoof_feature="lfcc"))
    assert any(type(layer).__name__ == "MaxFeatureMap" for layer in detector.model.layers)


@pytest.mark.parametrize("cache_tag, external", [(None, False), ("a2_tag", False), (None, True)])
def test_train_experiment_dir_writes_only_experiment_outputs(tmp_path, home, capsys, cache_tag, external):
    """--experiment-dir: model under artifacts/experiments, per-file held-out scores,
    and the database file is byte-for-byte unchanged (never initialized or written).
    With --cache-tag, new caches get their own names and an existing incomplete
    cache under the plain name is left untouched. With --artifacts-dir, caches and
    results go to that folder only, while the settings (here a non-default
    threshold) are still read from the project database."""
    import hashlib

    import pandas as pd

    root = make_fake_asvspoof(tmp_path / "LA", per_class=24)
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(antispoof_frames=200, antispoof_threshold=0.6976))
    db_file = home / "data" / "voice_auth.db"
    before = hashlib.sha256(db_file.read_bytes()).hexdigest()
    out = (tmp_path / "external_drive") if external else (home / "artifacts")
    cache = out / "cache"
    extra_args = []
    if cache_tag:
        cache.mkdir(parents=True)
        (cache / "train_lfcc.npy").write_bytes(b"interrupted write")
        extra_args = ["--cache-tag", cache_tag]
    if external:
        out.mkdir()
        extra_args = ["--artifacts-dir", str(out)]
    assert train_antispoof.main(["--asvspoof-root", str(root), "--epochs", "6", "--batch-size", "8",
                                 "--workers", "0", "--exclude-attacks", "a02", "--features", "lfcc",
                                 "--model", "lcnn", "--experiment-dir", "a2_test_run", *extra_args]) == 0
    assert "HELD-OUT ATTACK EXPERIMENT" in capsys.readouterr().out
    assert hashlib.sha256(db_file.read_bytes()).hexdigest() == before
    assert db.get_active_model(MODEL_NAME) is None
    assert not (home / "artifacts" / "antispoof").exists()
    assert not (home / "logs").exists()
    if external:
        assert not (home / "artifacts").exists()  # nothing written in the project folder
        assert sorted(p.name for p in out.iterdir()) == ["cache", "experiments"]
    (model_dir,) = (out / "experiments" / "a2_test_run").iterdir()
    assert json.loads((model_dir / "heldout_dev.json").read_text())["dev_all"]["threshold"] == 0.6976
    config = json.loads((model_dir / "config.json").read_text())
    assert config["architecture"] == "lcnn" and config["training"]["experiment_dir"] == "experiments/a2_test_run"
    assert config["input_shape"] == [60, 200, 1]
    if external:
        assert config["training"]["artifacts_dir"] == str(out.resolve())
    else:
        assert "artifacts_dir" not in config["training"]
    scores = pd.read_csv(model_dir / "heldout_dev_scores.csv")
    assert len(scores) == 48 and set(scores["system"]) == {"-", "A01", "A02"}
    held = json.loads((model_dir / "heldout_dev.json").read_text())
    assert held["dev_all"]["n"] == 48
    if external:
        assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_lfcc.npy", "train_lfcc.npy"]
    elif cache_tag:
        assert sorted(p.name for p in cache.glob("*.npy")) == ["a2_tag_dev_lfcc.npy", "a2_tag_train_lfcc.npy",
                                                               "train_lfcc.npy"]
        assert (cache / "train_lfcc.npy").read_bytes() == b"interrupted write"
        assert not (cache / "train_lfcc.json").exists()
        assert json.loads((cache / "a2_tag_train_lfcc.json").read_text())["complete"] is True
    else:
        assert sorted(p.name for p in cache.glob("*.npy")) == ["dev_lfcc.npy", "train_lfcc.npy"]


@pytest.mark.parametrize("args, message", [
    (["--experiment-dir", "x1", "--asvspoof-root", "r"], "it is for experiments only"),
    (["--experiment-dir", "../escape", "--no-register", "--asvspoof-root", "r"], "use a simple name"),
    (["--experiment-dir", "x1", "--no-register"], "without --asvspoof-root"),
    (["--cache-tag", "t1", "--no-register", "--asvspoof-root", "r"], "Add --experiment-dir"),
    (["--cache-tag", "../t", "--experiment-dir", "x1", "--no-register", "--asvspoof-root", "r"],
     "Refusing --cache-tag: use a simple name"),
    (["--artifacts-dir", "{ext}", "--no-register", "--asvspoof-root", "r"], "Add --experiment-dir"),
    (["--artifacts-dir", "{missing}", "--experiment-dir", "x1", "--no-register", "--asvspoof-root", "r"],
     "is not an existing folder"),
    (["--artifacts-dir", "{inside}", "--experiment-dir", "x1", "--no-register", "--asvspoof-root", "r"],
     "is inside the project folder"),
    (["--max-freq-hz", "7000", "--features", "spectrogram", "--no-register", "--asvspoof-root", "r"],
     "Refusing --max-freq-hz: it is for experiments only"),
    (["--max-freq-hz", "7000", "--features", "lfcc", "--experiment-dir", "x1", "--no-register",
      "--asvspoof-root", "r"], "applies to --features spectrogram only"),
    (["--max-freq-hz", "500", "--features", "spectrogram", "--experiment-dir", "x1", "--no-register",
      "--asvspoof-root", "r"], "must be above 1000 Hz"),
])
def test_train_experiment_dir_refused(tmp_path, home, capsys, args, message):
    """Refused before the database, the dataset or any artifact is touched."""
    ext = tmp_path / "ext"
    ext.mkdir()
    if "{inside}" in args:
        (home / "artifacts").mkdir(parents=True)  # an existing folder, but inside the project home
    paths = {"{ext}": str(ext), "{missing}": str(tmp_path / "no_such_drive"),
             "{inside}": str(home / "artifacts")}
    args = [paths.get(a, a) for a in args]
    before = sorted(home.rglob("*")) if home.exists() else None
    assert train_antispoof.main(["--workers", "0", *args]) == 2
    assert message in capsys.readouterr().out
    assert (sorted(home.rglob("*")) if home.exists() else None) == before
    if before is None:
        assert not home.exists()
    assert list(ext.iterdir()) == [] and not (tmp_path / "no_such_drive").exists()


def test_experiment_refuses_mismatched_cache_instead_of_rebuilding(tmp_path):
    """Default: a complete cache for other inputs is rebuilt; experiments refuse and keep it."""
    from voice_auth.training.feature_pipeline import FeatureCacheError

    paths = [str(save_audio_file(tmp_path / f"{i}.wav", synth_voice(seed=i), SR)) for i in range(3)]
    cache = tmp_path / "c" / "x.npy"
    extract_fixed_features(paths, Settings(), cache)
    data, meta = cache.read_bytes(), cache.with_suffix(".json").read_text()
    import gc

    gc.collect()
    with pytest.raises(FeatureCacheError, match="different inputs"):
        extract_fixed_features(paths[:2], Settings(), cache, rebuild_mismatched=False)
    assert cache.read_bytes() == data and cache.with_suffix(".json").read_text() == meta


def test_train_lcnn_refused_without_experiment_flag(home, capsys):
    """Refused before the database, the dataset or any artifact is touched."""
    assert train_antispoof.main(["--asvspoof-root", "no-such-folder", "--workers", "0", "--model", "lcnn"]) == 2
    assert "Refusing --model lcnn: an experimental architecture is never registered" in capsys.readouterr().out
    assert not home.exists()


@pytest.mark.parametrize("extra, message", [
    ([], "Refusing --features lfcc: the configured antispoof_feature is 'mfcc'"),
    (["--no-register"], "Refusing --features lfcc: n_mfcc must be <= n_lfcc_filters"),
])
def test_train_features_refused(tmp_path, home, capsys, extra, message):
    root = make_fake_asvspoof(tmp_path / "LA")
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    if extra:
        db.save_settings(Settings(n_lfcc_filters=10))
    before = db.load_settings()
    assert train_antispoof.main(["--asvspoof-root", str(root), "--workers", "0", "--features", "lfcc",
                                 *extra]) == 2
    assert message in capsys.readouterr().out
    assert db.load_settings() == before
    assert db.get_active_model(MODEL_NAME) is None
    assert not (home / "artifacts").exists()


@pytest.mark.parametrize("attacks, message", [
    ("A99", "unknown attack(s) A99"),
    ("A01,A02", "at least one attack must remain"),
])
def test_train_exclude_attacks_refused(tmp_path, home, capsys, attacks, message):
    root = make_fake_asvspoof(tmp_path / "LA")
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    assert train_antispoof.main(["--asvspoof-root", str(root), "--workers", "0",
                                 "--exclude-attacks", attacks]) == 2
    out = capsys.readouterr().out
    assert "Refusing --exclude-attacks" in out and message in out
    assert db.get_active_model(MODEL_NAME) is None
    assert not (home / "artifacts" / "antispoof").exists()


@pytest.mark.parametrize("args", [
    ["--partition", "eval", "--apply-threshold"],
    ["--partition", "eval", "--threshold", "0.3"],
    ["--partition", "eval", "--limit", "10"],
    ["--partition", "dev", "--apply-threshold", "--limit", "10"],
    ["--partition", "dev", "--apply-threshold", "--threshold", "0.3"],
    ["--partition", "dev", "--apply-threshold", "--version", "v1"],
    ["--partition", "train", "--apply-threshold"],
])
def test_evaluate_refuses_eval_tuning(home, capsys, args):
    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    assert evaluate_antispoof.main(args + ["--workers", "0"]) == 2
    assert "Refusing" in capsys.readouterr().out
    assert db.load_settings().antispoof_threshold == 0.5


def test_train_without_dataset_fails_cleanly(home, capsys):
    assert train_antispoof.main(["--workers", "0"]) == 2
    assert "Dataset error" in capsys.readouterr().out


def test_evaluate_without_model_fails_cleanly(home, capsys):
    assert evaluate_antispoof.main(["--workers", "0"]) == 2
    assert "No trained anti-spoofing model" in capsys.readouterr().out


# ------------------------------------------------------- speaker evaluation
def make_speaker_folder(root, speakers=3, per_speaker=6):
    profiles = [(100, 1.0), (170, 1.6), (230, 2.2), (140, 0.7)]
    for s in range(speakers):
        f0, tilt = profiles[s]
        for u in range(per_speaker):
            save_audio_file(root / f"spk{s}" / f"u{u}.wav", synth_voice(f0=f0 + u, tilt=tilt, seed=10 * s + u), SR)
    return root


def _speaker_status(home):
    db = DatabaseManager(home / "data" / "voice_auth.db")
    return ModelManager(db, home / "artifacts", db.load_settings()).speaker_status()


def test_evaluate_speaker_folder(tmp_path, home, capsys):
    folder = make_speaker_folder(tmp_path / "spk")
    args = ["--folder", str(folder), "--workers", "0", "--tests-per-speaker", "3"]
    assert evaluate_speaker.main(args + ["--register", "--apply-threshold"]) == 0
    out = capsys.readouterr().out
    assert "3 speakers, 9 target / 18 impostor trials" in out
    db = DatabaseManager(home / "data" / "voice_auth.db")
    # Recorded as the calibration (not as an evaluation), and the threshold is saved.
    assert db.get_active_model(SPEAKER_CALIBRATION_NAME) is None
    record = db.get_active_model(SPEAKER_THRESHOLD_NAME)
    assert record is not None and 0.0 <= record["metrics"]["eer"] <= 1.0
    assert db.load_settings().speaker_threshold == pytest.approx(record["metrics"]["eer_threshold"], abs=1e-4)
    assert record["metrics"]["threshold"] == db.load_settings().speaker_threshold
    # Calibrated, but not yet evaluated on other data.
    status = _speaker_status(home)
    assert not status.ready and status.calibrated and "NOT evaluated" in status.message


def _db_state(db):
    return db.load_settings(), db.list_models(), db.get_auth_logs(), db.list_users()


def test_evaluate_speaker_without_register_leaves_database_unchanged(tmp_path, home, capsys):
    import hashlib

    db = DatabaseManager(home / "data" / "voice_auth.db")
    db.initialize()
    db.save_settings(Settings(speaker_threshold=0.8, antispoof_threshold=0.6976))
    db.register_model(MODEL_NAME, "vactive", "antispoof/vactive", metrics={"eval": {"eer": 0.3}})
    digest = lambda: hashlib.sha256(db.db_path.read_bytes()).hexdigest()  # noqa: E731
    before, state = digest(), _db_state(db)
    folder = make_speaker_folder(tmp_path / "spk")
    assert evaluate_speaker.main(["--folder", str(folder), "--workers", "0", "--tests-per-speaker", "3"]) == 0
    out = capsys.readouterr().out
    assert "Not registered" in out and "3 speakers" in out
    # Byte-identical database file: not even the schema was re-applied.
    assert digest() == before and _db_state(db) == state
    (run,) = (home / "artifacts" / "speaker_eval").iterdir()
    report = json.loads((run / "metrics.json").read_text())
    assert report["registered"] is False and report["threshold"] == 0.8
    assert not _speaker_status(home).ready


def test_evaluate_speaker_without_register_creates_no_database(tmp_path, home, capsys):
    folder = make_speaker_folder(tmp_path / "spk")
    assert evaluate_speaker.main(["--folder", str(folder), "--workers", "0", "--tests-per-speaker", "3"]) == 0
    assert not (home / "data" / "voice_auth.db").exists()


@pytest.mark.parametrize("extra, message", [
    (["--apply-threshold"], "add --register"),
    (["--apply-threshold", "--register", "--threshold", "0.9"], "do not combine it with --threshold"),
    (["--include-spoof"], "need --asv-protocol"),
])
def test_evaluate_speaker_argument_refusals(tmp_path, home, capsys, extra, message):
    folder = make_speaker_folder(tmp_path / "spk")
    assert evaluate_speaker.main(["--folder", str(folder), "--workers", "0", *extra]) == 2
    out = capsys.readouterr().out
    assert "Refusing" in out and message in out
    assert not (home / "data" / "voice_auth.db").exists()


def test_speaker_calibration_refused_on_held_out_train_speakers(tmp_path, home, capsys):
    root = make_fake_asvspoof(tmp_path / "LA", per_class=3)
    assert evaluate_speaker.main(["--asvspoof-root", str(root), "--partition", "train", "--register",
                                  "--apply-threshold", "--workers", "0"]) == 2
    assert "held-out test set" in capsys.readouterr().out
    assert not (home / "data" / "voice_auth.db").exists()


def test_registered_default_threshold_is_never_ready(tmp_path, home, capsys):
    folder = make_speaker_folder(tmp_path / "spk")
    assert evaluate_speaker.main(["--folder", str(folder), "--workers", "0", "--tests-per-speaker", "3",
                                  "--register"]) == 0
    db = DatabaseManager(home / "data" / "voice_auth.db")
    record = db.get_active_model(SPEAKER_CALIBRATION_NAME)
    assert record["metrics"]["threshold"] == db.load_settings().speaker_threshold == 0.8
    status = _speaker_status(home)
    assert not status.ready and "NOT calibrated" in status.message


def test_speaker_ready_only_after_calibration_and_held_out_evaluation(tmp_path, home, capsys):
    calibration = make_speaker_folder(tmp_path / "calibration")
    held_out = make_speaker_folder(tmp_path / "heldout")
    common = ["--workers", "0", "--tests-per-speaker", "3", "--register"]
    assert evaluate_speaker.main(["--folder", str(calibration), *common, "--apply-threshold"]) == 0
    assert not _speaker_status(home).ready
    assert evaluate_speaker.main(["--folder", str(held_out), *common]) == 0
    status = _speaker_status(home)
    assert status.ready, status.message
    # Re-evaluating on the calibration data instead does not count.
    assert evaluate_speaker.main(["--folder", str(calibration), *common]) == 0
    status = _speaker_status(home)
    assert not status.ready and "same data" in status.message


@pytest.mark.parametrize("args", [
    ["--partition", "eval"],
    ["--partition", "eval", "--register"],
    ["--partition", "eval", "--register", "--apply-threshold"],
    ["--asv-protocol", "eval"],
    ["--asv-protocol", "eval", "--register"],
    ["--asv-protocol", "eval", "--register", "--apply-threshold"],
])
def test_evaluate_speaker_never_reads_eval(tmp_path, home, capsys, monkeypatch, args):
    """Refused before any file of either eval partition (CM or ASV) is opened."""
    import pathlib

    import pandas as pd
    import soundfile as sf

    root = make_fake_asvspoof(tmp_path / "LA", per_class=3)
    make_fake_asv_protocol(root, partition="eval")
    opened = []

    def guard(original):
        def wrapper(*a, **k):
            opened.append(str(a[0]))
            return original(*a, **k)
        return wrapper

    monkeypatch.setattr(pd, "read_csv", guard(pd.read_csv))
    monkeypatch.setattr(pathlib.Path, "read_text", guard(pathlib.Path.read_text))
    monkeypatch.setattr(sf, "read", guard(sf.read))
    assert evaluate_speaker.main(["--asvspoof-root", str(root), "--workers", "0", *args]) == 2
    assert "Refusing to read the ASVspoof eval partition" in capsys.readouterr().out
    assert not [p for p in opened if "eval" in p.lower()]
    assert not (home / "data" / "voice_auth.db").exists()


def test_asv_protocol_loader_refuses_eval_before_touching_files(tmp_path):
    for partition in ("eval", "train"):
        with pytest.raises(asvspoof.DatasetError, match="Refusing"):
            asvspoof.load_asv_protocol(tmp_path / "does-not-exist", partition)
    with pytest.raises(asvspoof.DatasetError, match="Refusing"):
        evaluate_speaker.asvspoof_utterances(str(tmp_path / "does-not-exist"), "eval")


def make_fake_asv_protocol(root, partition: str = "dev"):
    """Official-style ASV protocol: 3 target speakers (2 female, 1 male), 4 enrollment files each,
    2 target, 2 non-target and 2 spoof trials per speaker."""
    audio_dir = root / asvspoof.PARTITIONS[partition][0] / "flac"
    protocol_dir = root / asvspoof.ASV_PROTOCOL_DIR
    protocol_dir.mkdir(parents=True, exist_ok=True)
    speakers = {"LA_0101": ("female", 100, 1.0), "LA_0102": ("female", 170, 1.6), "LA_0103": ("male", 230, 2.2)}
    tag = partition[0].upper()
    enroll: dict[str, list[str]] = {"female": [], "male": []}
    trials = []
    for s, (speaker, (sex, f0, tilt)) in enumerate(speakers.items()):
        ids = []
        for u in range(4):
            fid = f"LA_{tag}_A{s}{u:03d}"
            _write_flac(audio_dir / f"{fid}.flac", synth_voice(f0=f0 + u, tilt=tilt, seed=50 * s + u))
            ids.append(fid)
        enroll[sex].append(f"{speaker} {','.join(ids)}")
        for u in range(2):
            fid = f"LA_{tag}_T{s}{u:03d}"
            _write_flac(audio_dir / f"{fid}.flac", synth_voice(f0=f0 + 5 + u, tilt=tilt, seed=50 * s + 10 + u))
            trials.append(f"{speaker} {fid} bonafide target")
            sid = f"LA_{tag}_S{s}{u:03d}"
            _write_flac(audio_dir / f"{sid}.flac", synth_spoof(f0=f0 + u, tilt=tilt, seed=50 * s + 20 + u))
            trials.append(f"{speaker} {sid} A0{1 + u} spoof")
    for s, speaker in enumerate(speakers):
        for u, other in enumerate(t for t in range(3) if t != s):
            trials.append(f"{speaker} LA_{tag}_T{other}{u:03d} bonafide nontarget")
    for sex, lines in enroll.items():
        (protocol_dir / f"ASVspoof2019.LA.asv.{partition}.{sex}.trn.txt").write_text("\n".join(lines) + "\n")
    (protocol_dir / f"ASVspoof2019.LA.asv.{partition}.gi.trl.txt").write_text("\n".join(trials) + "\n")
    return root


def test_load_asv_protocol_dev(tmp_path):
    root = make_fake_asv_protocol(tmp_path / "LA")
    protocol = asvspoof.load_asv_protocol(root, "dev")
    assert sorted(protocol.enrollment) == ["LA_0101", "LA_0102", "LA_0103"]
    assert all(len(files) == 4 for files in protocol.enrollment.values())
    assert protocol.gender["LA_0103"] == "male"
    assert protocol.trials["kind"].value_counts().to_dict() == {"target": 6, "spoof": 6, "nontarget": 6}
    assert all(Path(p).is_file() for p in protocol.trials["path"])


def test_evaluate_speaker_asv_protocol_dev(tmp_path, home, capsys):
    root = make_fake_asv_protocol(tmp_path / "LA")
    base = ["--asv-protocol", "dev", "--asvspoof-root", str(root), "--workers", "0"]
    assert evaluate_speaker.main(base) == 0
    out = capsys.readouterr().out
    assert "Embedding 18 utterances" in out and "3 speakers, 6 target / 6 impostor trials" in out
    assert "spoof trials" not in out and "Not registered" in out
    assert evaluate_speaker.main(base + ["--include-spoof", "--enroll-all"]) == 0
    out = capsys.readouterr().out
    assert "Embedding 24 utterances" in out and "spoof trials accepted by the speaker check alone" in out
    runs = sorted((home / "artifacts" / "speaker_eval").iterdir())
    report = json.loads((runs[-1] / "metrics.json").read_text())
    assert report["source"] == "asvspoof2019_la_asv_dev" and report["spoof_trials"] == 6
    assert report["enroll_per_speaker"] == 0  # all enrollment files
    assert set(report["by_group"]) == {"female", "male"}
    assert report["by_group"]["male"]["target_trials"] == 2
    assert not (home / "data" / "voice_auth.db").exists()


def test_build_trials_needs_two_speakers():
    with pytest.raises(ValueError, match="at least 2 speakers"):
        evaluate_speaker.build_trials({"a": [np.ones(3)] * 5}, enroll_n=3, tests_per_speaker=2)
