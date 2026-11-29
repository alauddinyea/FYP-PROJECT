"""Parallel feature extraction for training and evaluation.

Uses exactly the same preprocessing as the live application
(``audio.preprocessing.preprocess``), so the model sees the same kind of
input at training and inference time. Unlike live authentication, dataset
files are not rejected for quality: if the VAD finds no speech, the whole
standardized signal is used. Training files can optionally be augmented
(``training.augmentation``) before that preprocessing.

This module must not import TensorFlow, because it is imported by worker
processes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.audio.preprocessing import load_audio_file, normalize_peak, preprocess, standardize
from voice_auth.config.settings import Settings
from voice_auth.features.mfcc_extractor import antispoof_feature_dim, antispoof_features, fix_frames
from voice_auth.training.augmentation import AugmentConfig, augment

logger = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]

# Items written to a cache memmap between flushes, so that the operating
# system never holds gigabytes of unwritten data (a single flush of a 5 GB
# cache failed with a disk I/O error). 256 spectrogram items are ~50 MB.
FLUSH_EVERY = 256


class FeatureCacheError(RuntimeError):
    """A cache file exists but cannot be used, and is never overwritten."""


def speech_signal(path: str, settings: Settings, augment_config: AugmentConfig | None = None,
                  index: int = 0) -> np.ndarray:
    """Load a file and return the preprocessed speech used for features.

    With ``augment_config``, the standardized audio is augmented (draws keyed
    on ``index``) before the VAD and normalization.
    """
    audio, sr = load_audio_file(path)
    if augment_config is not None:
        audio = augment(standardize(audio, sr, settings), settings.sample_rate, augment_config, index)[0]
        sr = settings.sample_rate
    processed = preprocess(audio, sr, settings)
    if processed.signal.size >= settings.n_fft:
        return processed.signal
    return normalize_peak(standardize(audio, sr, settings))


def _variable_worker(args: tuple[int, str, Settings, AugmentConfig | None]) -> tuple[int, np.ndarray | None, str]:
    index, path, settings, augment_config = args
    try:
        feats = antispoof_features(speech_signal(path, settings, augment_config, index),
                                   settings.sample_rate, settings)
        return index, feats.astype(np.float16), ""
    except Exception as exc:  # report per-file failures, never abort the whole run
        return index, None, f"{Path(path).name}: {exc}"


def _embedding_worker(args: tuple[int, str, Settings]) -> tuple[int, np.ndarray | None, str]:
    """Speaker embedding using the same quality gate as enrollment."""
    from voice_auth.models.speaker_verification import MfccStatsEmbedder

    index, path, settings = args
    try:
        audio, sr = load_audio_file(path)
        processed = preprocess(audio, sr, settings)
        if not processed.ok:
            return index, None, f"{Path(path).name}: {'; '.join(processed.quality.errors)}"
        return index, MfccStatsEmbedder(settings).embed(processed.signal, processed.sample_rate), ""
    except Exception as exc:
        return index, None, f"{Path(path).name}: {exc}"


def _run(worker: Callable, paths: Sequence[str], settings: Settings,
         workers: int, extra: tuple = ()) -> Iterator[tuple[int, np.ndarray | None, str]]:
    jobs = [(i, p, settings, *extra) for i, p in enumerate(paths)]
    if workers <= 0:
        yield from map(worker, jobs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(worker, jobs, chunksize=16)


def iter_features(
    paths: Sequence[str], settings: Settings, workers: int = 0, augment_config: AugmentConfig | None = None
) -> Iterator[tuple[int, np.ndarray | None, str]]:
    """Yield ``(index, anti-spoofing features or None, error)`` per path, in order.

    ``workers=0`` runs in-process (used by the tests).
    """
    yield from _run(_variable_worker, paths, settings, workers, (augment_config,))


def iter_embeddings(
    paths: Sequence[str], settings: Settings, workers: int = 0
) -> Iterator[tuple[int, np.ndarray | None, str]]:
    """Yield ``(index, speaker embedding or None, error)`` per path, in order."""
    yield from _run(_embedding_worker, paths, settings, workers)


def extract_fixed_features(
    paths: Sequence[str],
    settings: Settings,
    cache_file: Path,
    workers: int = 0,
    progress: ProgressFn | None = None,
    frames: int | None = None,
    augment_config: AugmentConfig | None = None,
    flush_every: int = FLUSH_EVERY,
    rebuild_mismatched: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-length ``(n, antispoof_feature_dim(settings), frames)`` float16 features.

    ``frames`` defaults to ``antispoof_frames``; training with random crops
    stores longer items. ``augment_config`` extracts an augmented copy.
    Results are cached as a ``.npy`` memmap plus a ``.json`` sidecar keyed
    on the file list, feature settings and these options, so re-running
    training does not re-extract. Returns ``(features, ok_mask)``; failed
    files have ``ok_mask == False`` and must be excluded by the caller.

    The memmap is flushed every ``flush_every`` items, and the sidecar is
    written only after the final flush succeeded. A ``.npy`` without a
    complete sidecar is an interrupted write: it is refused
    (``FeatureCacheError``), never read and never overwritten. With
    ``rebuild_mismatched=False`` (experiments), a complete cache built for
    different inputs is refused as well instead of being rebuilt.
    """
    if flush_every < 1:
        raise ValueError("flush_every must be at least 1")
    meta_file = cache_file.with_suffix(".json")
    key: dict[str, Any] = {"paths": list(paths), "settings": settings.to_dict()}
    # Added only when used, so existing caches keep their keys.
    if frames is not None:
        key["frames"] = frames
    if augment_config is not None:
        key["augment"] = augment_config.to_dict()
    n, coeffs, frames = len(paths), antispoof_feature_dim(settings), frames or settings.antispoof_frames
    if cache_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.is_file() else {}
        if not meta.get("complete"):
            raise FeatureCacheError(
                f"Incomplete feature cache {cache_file} (no complete .json sidecar): an interrupted "
                "write. It is never read or overwritten; use a different cache name.")
        if meta.get("key") == key:
            logger.info("Using cached features %s", cache_file)
            return np.load(cache_file, mmap_mode="r"), np.asarray(meta["ok"], dtype=bool)
        if not rebuild_mismatched:
            raise FeatureCacheError(
                f"Feature cache {cache_file} was built for different inputs; it is not overwritten. "
                "Use a different cache name.")
        # A complete cache for different inputs is rebuilt below (unchanged default behaviour).

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    # Marked incomplete before writing, so an interrupted write is never mistaken for a valid cache.
    meta_file.write_text(json.dumps({"key": key, "complete": False}), encoding="utf-8")
    out = np.lib.format.open_memmap(cache_file, mode="w+", dtype=np.float16, shape=(n, coeffs, frames))
    ok = np.zeros(n, dtype=bool)
    errors: list[str] = []
    for done, (index, feats, error) in enumerate(iter_features(paths, settings, workers, augment_config),
                                                 start=1):
        if feats is not None:
            out[index] = fix_frames(feats, frames)
            ok[index] = True
        else:
            errors.append(error)
        if done % flush_every == 0:
            out.flush()
        if progress and (done % 200 == 0 or done == n):
            progress(done, n)
    out.flush()
    del out
    if errors:
        logger.warning("%d file(s) failed feature extraction, e.g. %s", len(errors), errors[:3])
    meta_file.write_text(json.dumps({"key": key, "complete": True, "ok": ok.tolist(),
                                     "errors": errors}), encoding="utf-8")
    return np.load(cache_file, mmap_mode="r"), ok


def normalization_stats(features: np.ndarray, ok: np.ndarray, max_items: int = 5000,
                        seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per-coefficient mean/std over (a random sample of) training items."""
    indices = np.flatnonzero(ok)
    if indices.size == 0:
        raise ValueError("No valid training features.")
    if indices.size > max_items:
        indices = np.sort(np.random.default_rng(seed).choice(indices, max_items, replace=False))
    sample = np.asarray(features[indices], dtype=np.float32)
    mean = sample.mean(axis=(0, 2))
    std = sample.std(axis=(0, 2)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)
