"""Shared fixtures. Tests use synthetic signals only: no microphone, no dataset."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from voice_auth.config.settings import Settings
from voice_auth.database.db_manager import DatabaseManager


@pytest.fixture(autouse=True)
def _collect_garbage_on_main_thread():
    """Finalise each test's garbage (e.g. destroyed Tk windows' Variables) on the MAIN thread.

    Otherwise the cyclic garbage of many destroyed test windows can be collected later inside a
    GUI background thread, where every Tk ``Variable.__del__`` fails ("main thread is not in main
    loop") after a wait, or Tcl aborts. The application has one window for its lifetime and is
    not affected; this only keeps the GUI tests independent of their order.
    """
    yield
    gc.collect()

SR = 16000


def synth_voice(
    seconds: float = 3.0,
    f0: float = 120.0,
    sr: int = SR,
    noise_dbfs: float = -65.0,
    tilt: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Voice-like test signal: harmonic 'syllables' separated by short pauses,
    with 0.5 s of near-silence at both ends and a low noise floor.

    ``f0`` and ``tilt`` (spectral slope) act as a crude synthetic 'speaker'.
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    jitter = 1.0 + 0.02 * np.sin(2 * np.pi * 3.0 * t)
    phase = 2 * np.pi * np.cumsum(f0 * jitter) / sr
    voice = sum(np.sin(k * phase) / k**tilt for k in range(1, 30) if k * f0 < sr / 2)
    syllable = (np.sin(2 * np.pi * t / 0.35) > -0.3).astype(float)  # on/off pattern
    voice = 0.3 * voice / np.max(np.abs(voice)) * syllable
    pad = np.zeros(int(0.5 * sr))
    signal = np.concatenate([pad, voice, pad])
    noise = rng.normal(0.0, 10 ** (noise_dbfs / 20), signal.size)
    return (signal + noise).astype(np.float32)


def synth_spoof(seed: int = 0, **kwargs) -> np.ndarray:
    """Synthetic stand-in for 'spoofed' audio: the voice signal band-limited
    to ~3 kHz (as by a low-quality vocoder). Only used to check that the
    training pipeline can learn a separable pattern; it is NOT a realistic
    spoofing attack."""
    from voice_auth.audio.preprocessing import resample

    voice = synth_voice(seed=seed, **kwargs)
    return resample(resample(voice, SR, 6000), 6000, SR)


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def db(tmp_path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "test.db")
    manager.initialize()
    return manager
