"""Microphone recording and playback via ``sounddevice``.

``sounddevice`` is imported lazily so that the rest of the application (and
the test suite) still works on machines without PortAudio or a microphone.
"""

from __future__ import annotations

import logging
import threading
from types import ModuleType
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class MicrophoneError(RuntimeError):
    """Raised when the audio device is unavailable or recording fails."""


def _sounddevice() -> ModuleType:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:  # OSError: PortAudio library missing
        raise MicrophoneError(f"Audio subsystem unavailable: {exc}") from exc
    return sd


def list_input_devices() -> list[dict[str, Any]]:
    """Return ``[{'index', 'name', 'default_samplerate'}]`` for input devices."""
    sd = _sounddevice()
    try:
        devices = sd.query_devices()
    except Exception as exc:  # PortAudioError is not exported consistently
        raise MicrophoneError(f"Could not query audio devices: {exc}") from exc
    return [
        {"index": i, "name": d["name"], "default_samplerate": d["default_samplerate"]}
        for i, d in enumerate(devices)
        if d["max_input_channels"] > 0
    ]


def has_input_device() -> bool:
    try:
        return bool(list_input_devices())
    except MicrophoneError:
        return False


class AudioRecorder:
    """Non-blocking recorder with explicit start/stop (used by the GUI).

    Recording stops automatically after ``max_seconds`` to bound memory use.
    """

    def __init__(self, sample_rate: int, max_seconds: float = 30.0, device: int | None = None) -> None:
        self.sample_rate = sample_rate
        self.max_frames = int(max_seconds * sample_rate)
        self.device = device
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._lock = threading.Lock()
        self._stream: Any = None

    @property
    def is_recording(self) -> bool:
        return self._stream is not None and self._stream.active

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            return self._frames / self.sample_rate

    def _callback(self, indata: np.ndarray, frames: int, _time: Any, status: Any) -> None:
        if status:
            logger.warning("Audio input status: %s", status)
        with self._lock:
            remaining = self.max_frames - self._frames
            chunk = indata[:remaining, 0].copy()
            self._chunks.append(chunk)
            self._frames += chunk.size
            full = self._frames >= self.max_frames
        if full:
            raise _sounddevice().CallbackStop

    def start(self) -> None:
        if self.is_recording:
            raise MicrophoneError("Recording is already in progress.")
        sd = _sounddevice()
        with self._lock:
            self._chunks, self._frames = [], 0
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise MicrophoneError(f"Could not open microphone: {exc}") from exc
        logger.info("Recording started at %d Hz", self.sample_rate)

    def stop(self) -> np.ndarray:
        """Stop recording and return the captured mono float32 audio."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.warning("Error closing input stream: %s", exc)
            finally:
                self._stream = None
        with self._lock:
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
            self._chunks = []
        logger.info("Recording stopped (%.2f s)", audio.size / self.sample_rate)
        return audio.astype(np.float32)

    def record(self, seconds: float) -> np.ndarray:
        """Blocking fixed-length recording."""
        sd = _sounddevice()
        frames = int(seconds * self.sample_rate)
        try:
            audio = sd.rec(frames, samplerate=self.sample_rate, channels=1, dtype="float32", device=self.device)
            sd.wait()
        except Exception as exc:
            raise MicrophoneError(f"Recording failed: {exc}") from exc
        return audio[:, 0].copy()


def play(audio: np.ndarray, sample_rate: int, blocking: bool = False) -> None:
    sd = _sounddevice()
    try:
        sd.play(np.asarray(audio, dtype=np.float32), samplerate=sample_rate, blocking=blocking)
    except Exception as exc:
        raise MicrophoneError(f"Playback failed: {exc}") from exc


def stop_playback() -> None:
    try:
        _sounddevice().stop()
    except MicrophoneError:
        pass
