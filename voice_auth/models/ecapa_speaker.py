"""ECAPA-TDNN speaker verification (EXPERIMENTAL primary method when configured).

Selection: the optional file ``artifacts/speaker_ecapa.json`` (next to the anti-spoofing
backend file) makes ECAPA-TDNN the primary speaker-verification method. Without that
file nothing changes: ``mfcc_stats_v1`` stays the active method with its own strict
readiness rule. With an invalid file the speaker check is NOT READY (fail closed, no
fallback to MFCC).

Model and runtime: the pretrained ``speechbrain/spkrec-ecapa-voxceleb`` model (the exact
files and revision used by the independent LibriSpeech and microphone experiments, never
trained or fine-tuned here). VoiceID's environment has no PyTorch, so the model runs in
ONE background worker process (:mod:`voice_auth.models.ecapa_worker`) started with the
configured ECAPA Python environment; it is loaded once and reused. Every model file is
verified against the SHA-256 recorded in the selection file before use.

Representation (as in the experiments): VoiceID ``preprocess()`` output (16 kHz, speech
only, peak-normalised) -> 192-dim ECAPA embedding -> L2-normalised. Template = L2-normalised
mean of the enrollment embeddings. Score = cosine similarity; MATCH if score >= threshold.

Threshold: configurable in the selection file. The shipped value 0.606 is an EXPERIMENTAL
REFERENCE (balanced threshold from a 10-speaker LibriSpeech calibration group); it is NOT
validated for production and readiness reports it as such.

Fail-safe: any problem (missing/altered files, worker cannot start, crash, timeout,
malformed answer, wrong sample rate, non-finite values) raises :class:`EcapaError`
(a ``ValueError``), which enrollment reports as a failed sample and authentication turns
into a denial. Nothing here can accept a user.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.models.speaker_verification import l2_normalize

logger = logging.getLogger(__name__)

ECAPA_CONFIG = "speaker_ecapa.json"          # artifacts/speaker_ecapa.json
ECAPA_KIND = "speaker_ecapa"
ECAPA_PREFIX = "ecapa_tdnn_spkrec_voxceleb"
ECAPA_DIM = 192
ECAPA_SAMPLE_RATE = 16000
REQUIRED_FILES = ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt")
WORKER_SCRIPT = Path(__file__).with_name("ecapa_worker.py")
PROTOCOL_PREFIX = "ECAPA1 "
THRESHOLD_STATUS = "EXPERIMENTAL - UNVALIDATED for production"


class EcapaError(ValueError):
    """ECAPA cannot produce a trustworthy embedding (treated as a failed check)."""


def ecapa_method(revision: str) -> str:
    """Template method tag; it carries the model revision so other models' templates are refused."""
    return f"{ECAPA_PREFIX}@{revision[:12]}"


@dataclass(frozen=True)
class EcapaConfig:
    python: Path
    model_dir: Path
    savedir: Path
    model: str
    revision: str
    threshold: float
    threshold_source: str
    files: dict[str, str]
    start_timeout_s: float = 180.0
    request_timeout_s: float = 60.0

    @property
    def method(self) -> str:
        return ecapa_method(self.revision)


def _abs_path(value: Any, key: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise EcapaError(f"{ECAPA_CONFIG}: '{key}' must be a path.")
    path = Path(value)
    if not path.is_absolute():
        raise EcapaError(f"{ECAPA_CONFIG}: '{key}' must be an absolute path.")
    return path


def load_ecapa_config(artifacts_dir: Path) -> tuple[bool, EcapaConfig | None, str | None]:
    """``(present, config, problem)``. Absent or ``"enabled": false`` -> ``(False, None, None)``."""
    path = Path(artifacts_dir) / ECAPA_CONFIG
    if not path.exists():
        return False, None, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return True, None, f"{ECAPA_CONFIG} is unreadable: {exc}"
    if isinstance(raw, dict) and raw.get("enabled") is False:
        return False, None, None
    try:
        if not isinstance(raw, dict) or raw.get("kind") != ECAPA_KIND or raw.get("enabled") is not True:
            raise EcapaError(f"{ECAPA_CONFIG} is not an enabled '{ECAPA_KIND}' selection file.")
        threshold = raw.get("threshold")
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not -1.0 < threshold < 1.0):
            raise EcapaError(f"{ECAPA_CONFIG}: 'threshold' must be a number between -1 and 1.")
        revision = raw.get("revision")
        if not isinstance(revision, str) or len(revision) < 12 or not revision.isalnum():
            raise EcapaError(f"{ECAPA_CONFIG}: 'revision' must be the model's commit hash.")
        files = raw.get("files")
        if (not isinstance(files, dict) or any(f not in files for f in REQUIRED_FILES)
                or not all(isinstance(k, str) and Path(k).name == k and isinstance(v, str) and len(v) == 64
                           for k, v in files.items())):
            raise EcapaError(f"{ECAPA_CONFIG}: 'files' must give the SHA-256 of {', '.join(REQUIRED_FILES)}.")
        config = EcapaConfig(
            python=_abs_path(raw.get("python"), "python"), model_dir=_abs_path(raw.get("model_dir"), "model_dir"),
            savedir=_abs_path(raw.get("savedir"), "savedir"), model=str(raw.get("model", "")),
            revision=revision, threshold=float(threshold), threshold_source=str(raw.get("threshold_source", "")),
            files={k: v.lower() for k, v in files.items()},
            start_timeout_s=float(raw.get("start_timeout_s", 180.0)),
            request_timeout_s=float(raw.get("request_timeout_s", 60.0)))
    except EcapaError as exc:
        return True, None, str(exc)
    return True, config, None


_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_HASH_LOCK = threading.Lock()


def _sha256_cached(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _HASH_LOCK:
        if key not in _HASH_CACHE:
            digest = hashlib.sha256()
            with open(path, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(block)
            _HASH_CACHE[key] = digest.hexdigest()
        return _HASH_CACHE[key]


def package_problem(config: EcapaConfig) -> str | None:
    """Why the ECAPA runtime or model files cannot be trusted, or None."""
    if not config.python.is_file():
        return f"ECAPA Python environment not found: {config.python}"
    if not WORKER_SCRIPT.is_file():
        return f"ECAPA worker script not found: {WORKER_SCRIPT}"
    if not config.model_dir.is_dir():
        return f"ECAPA model folder not found: {config.model_dir}"
    for name, expected in sorted(config.files.items()):
        path = config.model_dir / name
        if not path.is_file():
            return f"ECAPA model file missing: {name}"
        if _sha256_cached(path) != expected:
            return f"ECAPA model file {name} does not match its recorded SHA-256."
    return None


class EcapaWorker:
    """One persistent ECAPA worker process (thread-safe; started lazily; restarted after a failure)."""

    def __init__(self, config: EcapaConfig, log_path: Path | None = None, script: Path = WORKER_SCRIPT) -> None:
        self.config = config
        self.log_path = log_path
        self.script = Path(script)  # tests substitute a fake worker; the application always uses WORKER_SCRIPT
        self.info: dict[str, Any] = {}
        self.last_error: str | None = None
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0
        atexit.register(self.close)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reader(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith(PROTOCOL_PREFIX):
                self._lines.put(line[len(PROTOCOL_PREFIX):])
        self._lines.put(None)  # end of output: the process has gone

    def _receive(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise EcapaError(f"ECAPA worker did not answer within {timeout:g} s.") from None
        if line is None:
            raise EcapaError("ECAPA worker stopped unexpectedly.")
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            raise EcapaError("ECAPA worker sent a malformed answer.") from None
        if not isinstance(message, dict):
            raise EcapaError("ECAPA worker sent a malformed answer.")
        return message

    def _start_locked(self) -> None:
        if self.running:
            return
        self._kill_locked()
        cfg = self.config
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "HF_HOME": str(cfg.model_dir.parent / ".hf_home"), "PYTHONIOENCODING": "utf-8"}
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            env.pop(key, None)
        stderr = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            stderr = open(self.log_path, "ab")  # noqa: SIM115 - owned by the child process
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        cfg.savedir.mkdir(parents=True, exist_ok=True)
        try:
            self._proc = subprocess.Popen(
                [str(cfg.python), "-I", str(self.script), "--model-dir", str(cfg.model_dir),
                 "--savedir", str(cfg.savedir)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, cwd=str(cfg.savedir),
                env=env, creationflags=flags)
        except OSError as exc:
            raise EcapaError(f"Cannot start the ECAPA worker: {exc}") from None
        finally:
            if stderr is not subprocess.DEVNULL:
                stderr.close()
        self._lines = queue.Queue()
        threading.Thread(target=self._reader, args=(self._proc.stdout,), daemon=True).start()
        try:
            hello = self._receive(cfg.start_timeout_s)
        except EcapaError:
            self._kill_locked()
            raise
        if hello.get("ready") is not True or hello.get("weights_match_checkpoint") is not True:
            self._kill_locked()
            raise EcapaError(f"ECAPA worker could not load the model: {hello.get('error', 'unknown error')}")
        self.info = hello
        logger.info("ECAPA worker ready (pid %s, torch %s, speechbrain %s)", self._proc.pid,
                    hello.get("torch"), hello.get("speechbrain"))

    def start(self) -> None:
        with self._lock:
            try:
                self._start_locked()
                self.last_error = None
            except EcapaError as exc:
                self.last_error = str(exc)
                raise

    def embed_raw(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        x = np.ascontiguousarray(signal, dtype="<f4").ravel()
        with self._lock:
            try:
                self._start_locked()
                self._next_id += 1
                rid = self._next_id
                header = json.dumps({"id": rid, "samples": int(x.size), "sample_rate": int(sample_rate)})
                try:
                    assert self._proc is not None and self._proc.stdin is not None
                    self._proc.stdin.write(header.encode("utf-8") + b"\n" + x.tobytes())
                    self._proc.stdin.flush()
                except (OSError, ValueError) as exc:
                    raise EcapaError(f"Cannot send audio to the ECAPA worker: {exc}") from None
                answer = self._receive(self.config.request_timeout_s)
                if answer.get("id") != rid:
                    raise EcapaError("ECAPA worker answered a different request.")
                if answer.get("ok") is not True:
                    raise EcapaError(f"ECAPA embedding failed: {answer.get('error', 'unknown error')}")
                emb = np.asarray(answer.get("embedding"), dtype=np.float64)
            except EcapaError as exc:
                self.last_error = str(exc)
                self._kill_locked()  # never reuse a worker in an unknown state
                raise
            self.last_error = None
            return emb

    def _kill_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def close(self) -> None:
        with self._lock:
            self._kill_locked()


class EcapaEmbedder:
    """:class:`SpeakerEmbedder` for ECAPA-TDNN: L2-normalised 192-dim embedding of preprocessed speech."""

    def __init__(self, config: EcapaConfig, worker: EcapaWorker | None = None) -> None:
        self.config = config
        self.method = config.method
        self.worker = worker if worker is not None else EcapaWorker(config)

    def embed(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        x = np.asarray(signal, dtype=np.float32).ravel()
        if int(sample_rate) != ECAPA_SAMPLE_RATE:
            raise EcapaError(f"ECAPA needs {ECAPA_SAMPLE_RATE} Hz audio, got {sample_rate} Hz.")
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise EcapaError("ECAPA input audio is empty or not finite.")
        emb = self.worker.embed_raw(x, ECAPA_SAMPLE_RATE)
        if emb.shape != (ECAPA_DIM,) or not np.all(np.isfinite(emb)):
            raise EcapaError(f"ECAPA returned an invalid embedding (shape {emb.shape}).")
        return l2_normalize(emb)


class ManagedEcapaEmbedder:
    """Late-bound ECAPA embedder for long-lived services: asks the ModelManager on every call,
    so readiness is re-checked and a NOT READY model fails the sample instead of being used."""

    def __init__(self, models: Any) -> None:
        self.models = models
        try:
            self.method = models.ecapa_method()
        except Exception:  # invalid selection: every embed() fails, so nothing can be enrolled with it
            self.method = f"{ECAPA_PREFIX}@invalid-configuration"

    def embed(self, signal: np.ndarray, sample_rate: int) -> np.ndarray:
        try:
            embedder = self.models.ecapa_embedder()
        except EcapaError:
            raise
        except Exception as exc:  # ModelNotReadyError and anything else: a failed sample, never a pass
            raise EcapaError(f"ECAPA speaker model unavailable: {exc}") from None
        return embedder.embed(signal, sample_rate)
