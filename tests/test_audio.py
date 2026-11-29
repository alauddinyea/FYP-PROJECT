"""Tests for preprocessing, quality checks and MFCC/LFCC extraction."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import SR, synth_voice
from voice_auth.audio.preprocessing import (
    AudioError,
    load_audio_file,
    normalize_peak,
    preprocess,
    preprocess_file,
    resample,
    save_audio_file,
    to_mono,
)
from voice_auth.audio.quality_check import assess_quality
from voice_auth.config.settings import Settings, SettingsError
from voice_auth.features.lfcc_extractor import extract_lfcc, linear_filterbank
from voice_auth.features.mfcc_extractor import (
    FeatureError,
    antispoof_feature_dim,
    antispoof_features,
    apply_cmvn,
    extract_mfcc,
    fix_frames,
)
from voice_auth.features.spectrogram_extractor import extract_log_spectrogram


# ------------------------------------------------------------ basic transforms
def test_to_mono_averages_channels():
    stereo = np.stack([np.ones(10), -np.ones(10) * 0.5], axis=1)
    assert np.allclose(to_mono(stereo), 0.25)


def test_to_mono_rejects_3d():
    with pytest.raises(AudioError):
        to_mono(np.zeros((2, 2, 2)))


def test_resample_changes_length():
    audio = np.zeros(44100, dtype=np.float32)
    assert resample(audio, 44100, SR).size == SR


def test_normalize_peak_and_silence_passthrough():
    assert np.isclose(np.max(np.abs(normalize_peak(np.array([0.1, -0.2], np.float32)))), 0.95)
    silent = np.zeros(5, np.float32)
    assert np.array_equal(normalize_peak(silent), silent)


# --------------------------------------------------------------- quality checks
def test_good_recording_passes(settings):
    report = assess_quality(synth_voice(), SR, settings)
    assert report.ok, report.errors
    assert report.speech_s > 1.5
    assert report.snr_db is not None and report.snr_db > settings.min_snr_db


def test_silence_rejected(settings):
    report = assess_quality(np.zeros(SR * 3, np.float32), SR, settings)
    assert not report.ok
    assert any("silent" in e for e in report.errors)


def test_too_short_rejected(settings):
    report = assess_quality(synth_voice(seconds=0.4), SR, settings)
    assert not report.ok
    assert any("Too little speech" in e for e in report.errors)


def test_clipping_rejected(settings):
    clipped = np.clip(synth_voice() * 10, -1, 1)
    report = assess_quality(clipped, SR, settings)
    assert any("clipping" in e for e in report.errors)


def test_noisy_recording_rejected(settings):
    # Noise this loud makes the energy VAD label everything as speech, so the
    # SNR estimate must not depend on the VAD.
    report = assess_quality(synth_voice(noise_dbfs=-20), SR, settings)
    assert any("background noise" in e for e in report.errors)


def test_moderate_noise_accepted(settings):
    report = assess_quality(synth_voice(noise_dbfs=-45), SR, settings)
    assert report.ok, report.errors


def test_white_noise_rejected(settings):
    noise = np.random.default_rng(1).normal(0, 0.1, SR * 3).astype(np.float32)
    assert not assess_quality(noise, SR, settings).ok


def test_too_long_rejected(settings):
    report = assess_quality(synth_voice(seconds=settings.max_duration_seconds + 1), SR, settings)
    assert any("too long" in e for e in report.errors)


def test_summary_contains_no_audio(settings):
    summary = assess_quality(synth_voice(), SR, settings).summary()
    assert all(not isinstance(v, np.ndarray) for v in summary.values())


# ----------------------------------------------------------------- pipeline
def test_preprocess_trims_silence_and_normalizes(settings):
    raw = synth_voice()
    result = preprocess(raw, SR, settings)
    assert result.ok
    assert result.sample_rate == settings.sample_rate
    assert result.signal.size < raw.size
    assert np.isclose(np.max(np.abs(result.signal)), 0.95, atol=1e-3)


def test_preprocess_resamples_stereo_input(settings):
    mono = resample(synth_voice(), SR, 44100)
    stereo = np.stack([mono, mono], axis=1)
    result = preprocess(stereo, 44100, settings)
    assert result.ok and result.sample_rate == SR


def test_preprocess_rejects_nan(settings):
    audio = synth_voice()
    audio[100] = np.nan
    with pytest.raises(AudioError):
        preprocess(audio, SR, settings)


def test_preprocess_rejects_empty(settings):
    with pytest.raises(AudioError):
        preprocess(np.zeros(0, np.float32), SR, settings)


def test_file_roundtrip(tmp_path, settings):
    path = save_audio_file(tmp_path / "a.wav", synth_voice(), SR)
    audio, sr = load_audio_file(path)
    assert sr == SR and audio.ndim == 1
    assert preprocess_file(path, settings).ok


def test_missing_file_raises(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        load_audio_file(tmp_path / "missing.wav")


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "a.mp4"
    bad.write_bytes(b"x")
    with pytest.raises(AudioError, match="Unsupported"):
        load_audio_file(bad)


def test_corrupt_file_raises(tmp_path):
    bad = tmp_path / "a.wav"
    bad.write_bytes(b"not really a wav file")
    with pytest.raises(AudioError, match="decode"):
        load_audio_file(bad)


# ------------------------------------------------------------------- features
def test_mfcc_shapes(settings):
    signal = preprocess(synth_voice(), SR, settings).signal
    mfcc = extract_mfcc(signal, SR, settings)
    assert mfcc.shape[0] == settings.n_mfcc
    expected_frames = 1 + signal.size // settings.hop_length
    assert mfcc.shape[1] == expected_frames
    assert extract_mfcc(signal, SR, settings, deltas=True).shape[0] == 3 * settings.n_mfcc


def test_mfcc_too_short_raises(settings):
    with pytest.raises(FeatureError):
        extract_mfcc(np.zeros(10, np.float32), SR, settings)


def test_linear_filterbank_is_linearly_spaced():
    bank = linear_filterbank(SR, 512, 20)
    assert bank.shape == (20, 257)
    assert bank.min() >= 0 and np.allclose(bank.max(axis=1), 1, atol=0.05)
    peaks = bank.argmax(axis=1)
    assert np.all(np.diff(peaks) > 0) and np.ptp(np.diff(peaks)) <= 1  # equal spacing
    assert np.ptp(bank.sum(axis=1)) / bank.sum(axis=1).mean() < 0.05  # equal widths, unlike mel


def test_lfcc_shapes_match_mfcc_frames(settings):
    signal = preprocess(synth_voice(), SR, settings).signal
    lfcc = extract_lfcc(signal, SR, settings)
    assert lfcc.shape == extract_mfcc(signal, SR, settings).shape == (settings.n_mfcc, lfcc.shape[1])
    with_deltas = extract_lfcc(signal, SR, settings, deltas=True)
    assert with_deltas.shape == (3 * settings.n_mfcc, lfcc.shape[1])
    assert with_deltas.dtype == np.float32 and np.isfinite(with_deltas).all()
    assert np.array_equal(with_deltas[:settings.n_mfcc], lfcc)


def test_lfcc_sees_high_frequency_detail(settings):
    """LFCC has more filters above 4 kHz than MFCC, so it separates two high tones better."""
    t = np.arange(SR) / SR

    def distance(extract):
        a, b = (extract((0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32), SR, settings)
                for hz in (6000, 6400))
        return np.linalg.norm(a.mean(axis=1) - b.mean(axis=1))

    assert distance(extract_lfcc) > distance(extract_mfcc)


def test_lfcc_too_short_raises(settings):
    with pytest.raises(FeatureError):
        extract_lfcc(np.zeros(10, np.float32), SR, settings)


def test_antispoof_features_selects_cepstrum(settings):
    signal = preprocess(synth_voice(), SR, settings).signal
    assert np.array_equal(antispoof_features(signal, SR, settings), extract_mfcc(signal, SR, settings, True))
    lfcc_settings = Settings(antispoof_feature="lfcc")
    assert np.array_equal(antispoof_features(signal, SR, lfcc_settings),
                          extract_lfcc(signal, SR, lfcc_settings, True))
    with pytest.raises(FeatureError, match="Unknown"):
        antispoof_features(signal, SR, Settings(antispoof_feature="plp"))
    spec_settings = Settings(antispoof_feature="spectrogram")
    assert np.array_equal(antispoof_features(signal, SR, spec_settings),
                          extract_log_spectrogram(signal, SR, spec_settings))


def test_log_spectrogram_shape_and_db_scale(settings):
    signal = preprocess(synth_voice(), SR, settings).signal
    spec = extract_log_spectrogram(signal, SR, settings)
    # Same frames as the cepstra, all n_fft // 2 + 1 bins, no deltas.
    assert spec.shape == (settings.n_fft // 2 + 1, extract_lfcc(signal, SR, settings).shape[1]) == (257, spec.shape[1])
    assert spec.dtype == np.float32 and np.isfinite(spec).all()
    # Power in dB (as for LFCC), floored by librosa at 80 dB below the maximum.
    assert spec.max() - spec.min() <= 80.0 + 1e-3
    with pytest.raises(FeatureError):
        extract_log_spectrogram(np.zeros(10, np.float32), SR, settings)


def test_log_spectrogram_frequency_resolution(settings):
    """Each bin is SR / n_fft = 31.25 Hz wide: tones 100 Hz apart peak about 3 bins apart."""
    t = np.arange(SR) / SR
    peaks = [int(np.argmax(extract_log_spectrogram((0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32),
                                                   SR, settings).mean(axis=1)))
             for hz in (3000, 3100)]
    assert peaks[0] == round(3000 / (SR / settings.n_fft)) == 96
    assert abs(peaks[1] - peaks[0] - 3) <= 1


def test_antispoof_feature_dim(settings):
    signal = preprocess(synth_voice(), SR, settings).signal
    for feature, rows in (("mfcc", 60), ("lfcc", 60), ("spectrogram", 257)):
        s = Settings(antispoof_feature=feature)
        assert antispoof_feature_dim(s) == rows == antispoof_features(signal, SR, s).shape[0]


def test_antispoof_feature_settings_validated():
    assert Settings().antispoof_feature == "mfcc"
    assert Settings.from_dict({"antispoof_feature": "lfcc"}).antispoof_feature == "lfcc"
    assert Settings.from_dict({"antispoof_feature": "spectrogram"}).antispoof_feature == "spectrogram"
    Settings.from_dict({"antispoof_feature": "spectrogram", "n_lfcc_filters": 10})  # irrelevant here
    with pytest.raises(SettingsError, match="antispoof_feature"):
        Settings.from_dict({"antispoof_feature": "plp"})
    with pytest.raises(SettingsError, match="n_mfcc must be <= n_lfcc_filters"):
        Settings.from_dict({"antispoof_feature": "lfcc", "n_lfcc_filters": 10})
    Settings.from_dict({"n_lfcc_filters": 10})  # irrelevant while MFCC is used
    with pytest.raises(SettingsError, match="n_lfcc_filters"):
        Settings.from_dict({"n_lfcc_filters": 300})


def test_cmvn_zero_mean_unit_var():
    feats = np.random.default_rng(0).normal(5, 3, (20, 300)).astype(np.float32)
    norm = apply_cmvn(feats)
    assert np.allclose(norm.mean(axis=1), 0, atol=1e-4)
    assert np.allclose(norm.std(axis=1), 1, atol=1e-3)


def test_fix_frames_pad_and_crop():
    feats = np.arange(30, dtype=np.float32).reshape(3, 10)
    assert fix_frames(feats, 25).shape == (3, 25)
    cropped = fix_frames(feats, 4)
    assert cropped.shape == (3, 4) and cropped[0, 0] == 3  # centred crop
    assert fix_frames(feats, 4, offset=0)[0, 0] == 0
