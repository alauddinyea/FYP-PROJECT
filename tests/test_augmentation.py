"""Tests for training-time augmentation and random cropping (synthetic data only)."""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.audio.preprocessing import preprocess
from voice_auth.config.settings import Settings
from voice_auth.training.augmentation import AugmentConfig, add_noise, apply_filter, augment
from voice_auth.training.feature_pipeline import extract_fixed_features
from voice_auth.training.train_antispoof import AUGMENTED_PROB, Split, _make_sequence, train_model


def _tone(hz: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _power(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def test_gain_is_removed_by_preprocessing(settings):
    """Why gain is not an augmentation: the VAD is peak-relative and the output is peak-normalized."""
    audio = synth_voice(seed=3)
    reference = preprocess(audio, SR, settings).signal
    for gain in (0.25, 2.0):
        assert np.allclose(preprocess(audio * gain, SR, settings).signal, reference, atol=1e-5)


def test_add_noise_hits_requested_snr():
    audio = _tone(440, 2.0)
    noisy = add_noise(audio, 20.0, np.random.default_rng(0))
    snr = 10 * np.log10(_power(audio) / _power(noisy - audio))
    assert snr == pytest.approx(20.0, abs=0.3)
    assert np.array_equal(add_noise(np.zeros(100, np.float32), 20.0, np.random.default_rng(0)), np.zeros(100))


def test_filters_attenuate_the_right_band():
    low, high = _tone(50), _tone(7000)
    assert _power(apply_filter(low, SR, "highpass", 250.0)) < 0.2 * _power(low)
    assert _power(apply_filter(_tone(1000), SR, "highpass", 250.0)) > 0.9 * _power(_tone(1000))
    assert _power(apply_filter(high, SR, "lowpass", 5000.0)) < 0.1 * _power(high)
    assert _power(apply_filter(_tone(1000), SR, "lowpass", 5000.0)) > 0.9 * _power(_tone(1000))


def test_augment_is_reproducible_and_always_changes_audio():
    config = AugmentConfig()
    audio = synth_voice(seed=1)
    first, applied = augment(audio, SR, config, index=7)
    again, applied_again = augment(audio, SR, config, index=7)
    assert np.array_equal(first, again) and applied == applied_again
    assert not np.array_equal(augment(audio, SR, config, index=8)[0], first)
    counts = {"snr_db": 0, "highpass": 0, "lowpass": 0}
    for index in range(300):
        out, applied = augment(audio, SR, config, index)
        assert applied and out.shape == audio.shape and np.isfinite(out).all()
        assert not np.array_equal(out, audio)
        for key in applied:
            counts[key] += 1
            low, high = {"snr_db": config.snr_db, "highpass": config.highpass_hz,
                         "lowpass": config.lowpass_hz}[key]
            assert low <= applied[key] <= high
    # noise 0.6 (+0.2 forced when nothing else was drawn), each filter 0.25
    assert 0.7 < counts["snr_db"] / 300 < 0.9
    assert 0.15 < counts["highpass"] / 300 < 0.35 and 0.15 < counts["lowpass"] / 300 < 0.35


def test_augment_config_survives_json_round_trip():
    config = AugmentConfig()
    assert json.loads(json.dumps(config.to_dict())) == config.to_dict()


def test_augmented_feature_cache(tmp_path):
    from tests.test_training_pipeline import _write_flac

    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.flac"
        _write_flac(path, synth_voice(f0=100 + 10 * i, seed=i))
        paths.append(str(path))
    settings = Settings(antispoof_frames=200)
    plain, _ = extract_fixed_features(paths, settings, tmp_path / "c" / "plain.npy")
    assert set(json.loads((tmp_path / "c" / "plain.json").read_text())["key"]) == {"paths", "settings"}
    long, ok = extract_fixed_features(paths, settings, tmp_path / "c" / "long.npy", frames=300)
    assert long.shape == (3, 60, 300) and ok.all()
    cache = tmp_path / "c" / "aug.npy"
    aug, ok = extract_fixed_features(paths, settings, cache, frames=300, augment_config=AugmentConfig())
    assert aug.shape == (3, 60, 300) and ok.all()
    assert not np.array_equal(np.asarray(aug), np.asarray(long))
    mtime = cache.stat().st_mtime_ns
    again, _ = extract_fixed_features(paths, settings, cache, frames=300, augment_config=AugmentConfig())
    assert cache.stat().st_mtime_ns == mtime and np.array_equal(np.asarray(again), np.asarray(aug))
    # A different augmentation seed is a different cache entry (release the memmaps first:
    # Windows cannot rewrite a mapped file).
    del aug, again
    gc.collect()
    extract_fixed_features(paths, settings, cache, frames=300, augment_config=AugmentConfig(seed=1))
    assert cache.stat().st_mtime_ns != mtime


def test_sequence_mixes_copies_and_crops():
    n, coeffs, frames, crop = 64, 2, 30, 10
    ramp = np.arange(frames, dtype=np.float32)
    original = np.stack([np.tile(i * 100 + ramp, (coeffs, 1)) for i in range(n)])
    split = Split(original, np.arange(n) % 2, np.arange(n), augmented=-original)
    mean, std = np.zeros(coeffs, np.float32), np.ones(coeffs, np.float32)
    x, y = _make_sequence(split, mean, std, n, shuffle=True, seed=0, crop=crop)[0]
    assert x.shape == (n, coeffs, crop, 1) and np.array_equal(y, np.arange(n) % 2)
    rows = x[..., 0][:, 0]
    from_augmented = rows[:, 0] < 0
    item = np.abs(rows[:, 0]) // 100
    assert np.array_equal(item, np.arange(n))  # labels stay with their own item
    starts = np.abs(rows[:, 0]) % 100
    assert np.all(np.abs(np.diff(np.abs(rows), axis=1)) == 1)  # contiguous windows
    assert starts.min() >= 0 and starts.max() <= frames - crop and len(set(starts)) > 5
    assert 0.25 < from_augmented.mean() < 0.75 and AUGMENTED_PROB == 0.5
    # Without an augmented copy or crop (dev), batches are the stored features.
    dev = _make_sequence(Split(original, np.arange(n) % 2, np.arange(n)), mean, std, n, shuffle=False, seed=0)
    assert np.array_equal(dev[0][0][..., 0], original)


def test_random_crop_needs_longer_items(tmp_path):
    settings = Settings(antispoof_frames=200)
    split = Split(np.zeros((4, 60, 200), np.float16), np.array([0, 1, 0, 1]), np.arange(4))
    with pytest.raises(ValueError, match="longer than antispoof_frames"):
        train_model(split, split, settings, tmp_path, "v", epochs=1, random_crop=True)
