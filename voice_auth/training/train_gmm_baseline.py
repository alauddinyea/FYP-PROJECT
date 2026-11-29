"""A1: LFCC-GMM reference baseline for anti-spoofing (experiment only, dev only).

The classic ASVspoof 2019 baseline recipe, on this project's audio pipeline:

* Features: LFCC (``n_mfcc`` = 20 coefficients) + delta + delta-delta, i.e.
  60 values per 10 ms frame, over the WHOLE utterance after the project's
  own preprocessing (VAD silence removal, peak normalization). No padding
  and no cropping: frames are stored in a variable-length cache.
* Models: two diagonal-covariance GMMs (bona fide, spoof) trained on frames
  sampled at random from the ASVspoof 2019 LA **train** partition.
* Score: mean over frames of log p(x | bona fide) - log p(x | spoof). Higher
  means "more bona fide"; 0 is the equal-prior Bayes threshold.
* Folds: ``full`` (all training attacks) and held-out-attack folds, where
  the held-out attack is removed from the spoof GMM's training data. The
  bona fide GMM is shared by all folds (bona fide data is the same).
* Evaluation: the **dev** partition only. Nothing is tuned on dev; all
  settings are fixed by the command-line defaults.

Safety: only the train and dev partitions are loaded, and every audio path
is checked against the eval partition before any file is opened (also in
the worker processes). The database is only read (settings), never written;
nothing is registered and no threshold is changed. Outputs go to new paths
only: ``artifacts/cache/a1_lfcc_var_*`` and
``artifacts/experiments/a1_lfcc_gmm/<version>/``; an existing cache with a
different key or an existing output folder is refused, never overwritten.

    python -m voice_auth.training.train_gmm_baseline --asvspoof-root PATH\\TO\\LA

A2a diagnostic: ``--vad off`` keeps silence (the whole standardized,
peak-normalized signal is used, with no VAD). It exists only to measure how
much silence removal matters; it writes to its own caches
(``a2_lfcc_var_novad_*``) and folder (``experiments/a2_vad_diagnostic``).
Silence is a known label shortcut in ASVspoof 2019 LA, so results with
silence kept are not a candidate for the application. The default
(``--vad on``) is unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voice_auth.audio.preprocessing import load_audio_file, normalize_peak, standardize
from voice_auth.config.settings import Settings, default_artifacts_dir
from voice_auth.features.mfcc_extractor import antispoof_features
from voice_auth.training import asvspoof
from voice_auth.training.common import default_workers, headline, print_progress, timestamp_version, write_json
from voice_auth.training.evaluate_antispoof import per_attack_eer
from voice_auth.training.feature_pipeline import _run, speech_signal
from voice_auth.utils.metrics import classification_report

logger = logging.getLogger(__name__)

ALLOWED_PARTITIONS = ("train", "dev")
EVAL_MARKERS = ("asvspoof2019_la_eval", ".cm.eval.", ".asv.eval.", "asvspoof2019_la_asv_scores")
CACHE_PREFIX = "a1_lfcc_var_"
CACHE_FORMAT = "a1-variable-length-v1"
EXPERIMENT_SUBDIR = Path("experiments") / "a1_lfcc_gmm"
NOVAD_CACHE_PREFIX = "a2_lfcc_var_novad_"
NOVAD_EXPERIMENT_SUBDIR = Path("experiments") / "a2_vad_diagnostic"
DEFAULT_FOLDS = "full,A01,A04,A06"
LLR_THRESHOLD = 0.0  # equal-prior Bayes decision threshold of a log-likelihood ratio
SCORE_CHUNK = 100_000


class ExperimentError(RuntimeError):
    """The experiment cannot run safely as requested."""


# ------------------------------------------------------------------ safety
def is_eval_path(path: str | Path) -> bool:
    p = str(path).replace("\\", "/").lower()
    return any(marker in p for marker in EVAL_MARKERS)


def refuse_eval_paths(paths: Sequence[str]) -> None:
    bad = [p for p in paths if is_eval_path(p)]
    if bad:
        raise ExperimentError(f"Refusing to read evaluation-partition data ({len(bad)} path(s), e.g. {bad[0]}).")


def lfcc_settings(settings: Settings) -> Settings:
    return dataclasses.replace(settings, antispoof_feature="lfcc")


# ---------------------------------------------------------- feature cache
def full_signal(path: str, settings: Settings) -> np.ndarray:
    """The whole standardized, peak-normalized signal, silence kept (A2a ``--vad off``)."""
    audio, sr = load_audio_file(path)
    return normalize_peak(standardize(audio, sr, settings))


def _lfcc_worker(args: tuple) -> tuple[int, np.ndarray | None, str]:
    """Whole-utterance LFCC+deltas, ``(frames, 60)`` float16. Re-checks the path first.

    ``args`` is ``(index, path, settings)`` or ``(index, path, settings, vad)``.
    """
    index, path, settings, *rest = args
    vad = rest[0] if rest else True
    if is_eval_path(path):
        return index, None, f"{Path(path).name}: refused (evaluation partition)"
    try:
        signal = speech_signal(path, settings) if vad else full_signal(path, settings)
        feats = antispoof_features(signal, settings.sample_rate, settings)
        return index, np.ascontiguousarray(feats.T, dtype=np.float16), ""
    except Exception as exc:  # report per-file failures, never abort the whole run
        return index, None, f"{Path(path).name}: {exc}"


@dataclasses.dataclass
class FrameCache:
    frames: np.ndarray      # (total_frames, dim) float16, all utterances concatenated
    offsets: np.ndarray     # (n + 1,) start of each utterance; failed ones have length 0
    ok: np.ndarray          # (n,) bool
    errors: list[str]

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)


def build_frame_cache(paths: Sequence[str], settings: Settings, cache_file: Path, workers: int = 0,
                      progress=None, vad: bool = True) -> FrameCache:
    """Load the cache if its key matches; otherwise extract it. A cache file
    with a different key is refused (never overwritten)."""
    refuse_eval_paths(paths)
    meta_file = cache_file.with_suffix(".json")
    key = {"format": CACHE_FORMAT, "paths": list(paths), "settings": settings.to_dict()}
    if not vad:  # added only when used, so A1 cache keys are unchanged
        key["vad"] = "off"
    if cache_file.exists() or meta_file.exists():
        if not (cache_file.is_file() and meta_file.is_file()):
            raise ExperimentError(f"Incomplete cache {cache_file}; refusing to overwrite it.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("key") != key or not meta.get("complete"):
            raise ExperimentError(f"Cache {cache_file} was built for different inputs; refusing to overwrite it.")
        logger.info("Using cached features %s", cache_file)
        return FrameCache(np.load(cache_file, mmap_mode="r"), np.asarray(meta["offsets"], dtype=np.int64),
                          np.asarray(meta["ok"], dtype=bool), meta["errors"])

    n = len(paths)
    parts: list[np.ndarray | None] = [None] * n
    errors: list[str] = []
    jobs = _run(_lfcc_worker, paths, settings, workers, () if vad else (False,))
    for done, (index, feats, error) in enumerate(jobs, start=1):
        if feats is None or feats.shape[0] == 0:
            errors.append(error or f"{Path(paths[index]).name}: no frames")
        else:
            parts[index] = feats
        if progress and (done % 500 == 0 or done == n):
            progress(done, n)
    ok = np.array([p is not None for p in parts])
    lengths = np.array([0 if p is None else p.shape[0] for p in parts], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    dim = next((p.shape[1] for p in parts if p is not None), 0)
    frames = (np.concatenate([p for p in parts if p is not None]) if ok.any()
              else np.zeros((0, dim), np.float16))
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "xb") as f:  # "x": never overwrite
        np.save(f, frames)
    with open(meta_file, "x", encoding="utf-8") as f:
        json.dump({"key": key, "complete": True, "ok": ok.tolist(), "offsets": offsets.tolist(),
                   "errors": errors}, f)
    return FrameCache(np.load(cache_file, mmap_mode="r"), offsets, ok, errors)


# ------------------------------------------------------------------ GMMs
def frame_rows(cache: FrameCache, utterances: np.ndarray) -> np.ndarray:
    """Row indices of every frame of the given utterances."""
    starts, ends = cache.offsets[utterances], cache.offsets[utterances + 1]
    if len(utterances) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in zip(starts, ends)])


def sample_frames(cache: FrameCache, utterances: np.ndarray, limit: int, seed: int) -> np.ndarray:
    rows = frame_rows(cache, utterances)
    if rows.size == 0:
        raise ExperimentError("No training frames available.")
    if rows.size > limit:
        rows = np.sort(np.random.default_rng(seed).choice(rows, size=limit, replace=False))
    return np.asarray(cache.frames[rows], dtype=np.float64)


def train_gmm(frames: np.ndarray, components: int, max_iter: int, seed: int):
    from sklearn.mixture import GaussianMixture

    gmm = GaussianMixture(n_components=components, covariance_type="diag", max_iter=max_iter, tol=1e-3,
                          reg_covar=1e-6, init_params="k-means++", random_state=seed)
    start = time.perf_counter()
    gmm.fit(frames)
    info = {"n_frames": int(frames.shape[0]), "components": components, "n_iter": int(gmm.n_iter_),
            "converged": bool(gmm.converged_), "lower_bound": float(gmm.lower_bound_),
            "seconds": round(time.perf_counter() - start, 1)}
    return gmm, info


def utterance_scores(bona, spoof, cache: FrameCache, chunk: int = SCORE_CHUNK) -> np.ndarray:
    """Mean frame log-likelihood ratio per utterance (NaN for failed utterances)."""
    total = cache.frames.shape[0]
    llr = np.empty(total, dtype=np.float64)
    for start in range(0, total, chunk):
        x = np.asarray(cache.frames[start:start + chunk], dtype=np.float64)
        llr[start:start + chunk] = bona.score_samples(x) - spoof.score_samples(x)
    cumulative = np.concatenate([[0.0], np.cumsum(llr)])
    lengths = cache.lengths()
    scores = np.full(lengths.size, np.nan)
    good = lengths > 0
    scores[good] = (cumulative[cache.offsets[1:][good]] - cumulative[cache.offsets[:-1][good]]) / lengths[good]
    return scores


def gmm_params(gmm) -> dict[str, np.ndarray]:
    return {"weights": gmm.weights_, "means": gmm.means_, "covariances": gmm.covariances_}


# --------------------------------------------------------------- reports
def fold_report(scored: pd.DataFrame, excluded: Sequence[str], threshold: float = LLR_THRESHOLD) -> dict[str, Any]:
    def summary(rows: pd.DataFrame) -> dict[str, Any]:
        return headline(classification_report(rows["label"], rows["score"], threshold))

    report: dict[str, Any] = {"excluded_attacks": list(excluded), "dev_all": summary(scored)}
    if excluded:
        held, bona = scored["system"].isin(excluded), scored["label"] == 1
        report["dev_seen"] = summary(scored[~held])
        report["dev_heldout"] = summary(scored[held | bona])
    report["per_attack_eer"] = per_attack_eer(scored)
    return report


def parse_folds(text: str, train_df: pd.DataFrame) -> list[list[str]]:
    attacks = set(train_df.loc[train_df["label"] == 0, "system"])
    folds: list[list[str]] = []
    for item in (t.strip() for t in text.split(",") if t.strip()):
        if item.lower() == "full":
            folds.append([])
            continue
        attack = item.upper()
        if attack not in attacks:
            raise ExperimentError(f"Attack {attack} is not in the training partition ({sorted(attacks)}).")
        if attacks == {attack}:
            raise ExperimentError(f"Holding out {attack} would leave no spoofed training data.")
        folds.append([attack])
    if not folds:
        raise ExperimentError("No folds given.")
    return folds


def read_settings() -> Settings:
    """Stored settings, read-only (the database is never created or changed)."""
    from voice_auth.training.evaluate_speaker import read_only_settings

    return read_only_settings()


# ------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A1: LFCC-GMM anti-spoofing baseline (dev only, never registered)")
    p.add_argument("--asvspoof-root", help="ASVspoof 2019 'LA' folder (default: the stored setting)")
    p.add_argument("--folds", default=DEFAULT_FOLDS, help=f"comma list of 'full' and attack IDs (default {DEFAULT_FOLDS})")
    p.add_argument("--components", type=int, default=512)
    p.add_argument("--frames-per-class", type=int, default=400_000)
    p.add_argument("--max-iter", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--limit-train", type=int, help="stratified subset (tests and pilots only)")
    p.add_argument("--limit-dev", type=int, help="stratified subset (tests and pilots only)")
    p.add_argument("--vad", choices=("on", "off"), default="on",
                   help="'off' keeps silence (A2a diagnostic only; own caches and output folder)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
    try:
        return run(args)
    except (ExperimentError, asvspoof.DatasetError) as exc:
        print(f"Error: {exc}")
        return 2


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    settings = lfcc_settings(read_settings())
    root = args.asvspoof_root or settings.asvspoof_root
    if not root:
        raise ExperimentError("No ASVspoof root given (--asvspoof-root).")
    if is_eval_path(root):
        raise ExperimentError("The dataset root points into the evaluation partition.")
    frames_dfs = {}
    for partition, limit in (("train", args.limit_train), ("dev", args.limit_dev)):
        assert partition in ALLOWED_PARTITIONS
        df = asvspoof.stratified_subset(asvspoof.load_partition(root, partition), limit, args.seed)
        refuse_eval_paths(df["path"].tolist())
        frames_dfs[partition] = df.reset_index(drop=True)
    train_df, dev_df = frames_dfs["train"], frames_dfs["dev"]
    folds = parse_folds(args.folds, train_df)

    vad = args.vad == "on"
    cache_prefix = CACHE_PREFIX if vad else NOVAD_CACHE_PREFIX
    artifacts = default_artifacts_dir()
    version = timestamp_version()
    out_dir = artifacts / (EXPERIMENT_SUBDIR if vad else NOVAD_EXPERIMENT_SUBDIR) / version
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an existing result

    caches: dict[str, FrameCache] = {}
    extraction: dict[str, Any] = {}
    for partition, df, limit in (("train", train_df, args.limit_train), ("dev", dev_df, args.limit_dev)):
        name = f"{cache_prefix}{partition}" + (f"_n{limit}" if limit else "")
        print(f"LFCC features ({partition}, {len(df)} files, whole utterances, "
              f"{'silence removed (VAD on)' if vad else 'SILENCE KEPT (VAD off, diagnostic)'})...")
        t0 = time.perf_counter()
        cache = build_frame_cache(df["path"].tolist(), settings, artifacts / "cache" / f"{name}.npy",
                                  args.workers, progress=print_progress, vad=vad)
        caches[partition] = cache
        lengths = cache.lengths()[cache.ok]
        extraction[partition] = {
            "cache": f"cache/{name}.npy", "files": int(len(df)), "ok": int(cache.ok.sum()),
            "failed": int((~cache.ok).sum()), "errors_sample": cache.errors[:5],
            "total_frames": int(cache.frames.shape[0]), "dim": int(cache.frames.shape[1]),
            "frames_per_utterance_min_median_max": [int(lengths.min()), int(np.median(lengths)), int(lengths.max())],
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"  {partition}: {extraction[partition]['ok']} ok, {extraction[partition]['failed']} failed, "
              f"{extraction[partition]['total_frames']:,} frames")

    train_cache = caches["train"]
    labels, systems = train_df["label"].to_numpy(), train_df["system"].to_numpy()
    usable = train_cache.ok
    bona_utts = np.flatnonzero(usable & (labels == 1))
    print(f"Training bona fide GMM ({len(bona_utts)} utterances)...")
    bona, bona_info = train_gmm(sample_frames(train_cache, bona_utts, args.frames_per_class, args.seed),
                                args.components, args.max_iter, args.seed)
    print(f"  {bona_info}")
    np.savez(out_dir / "gmm_bonafide.npz", **gmm_params(bona))

    results: dict[str, Any] = {}
    for excluded in folds:
        fold = "full" if not excluded else f"heldout_{excluded[0]}"
        spoof_utts = np.flatnonzero(usable & (labels == 0) & ~np.isin(systems, excluded))
        print(f"Fold {fold}: training spoof GMM ({len(spoof_utts)} utterances, "
              f"attacks {sorted(set(systems[spoof_utts]))})...")
        spoof, spoof_info = train_gmm(sample_frames(train_cache, spoof_utts, args.frames_per_class, args.seed + 1),
                                      args.components, args.max_iter, args.seed + 1)
        print(f"  {spoof_info}")
        np.savez(out_dir / f"gmm_spoof_{fold}.npz", **gmm_params(spoof))
        t0 = time.perf_counter()
        scores = utterance_scores(bona, spoof, caches["dev"])
        scored_all = dev_df.assign(score=scores)
        scored = scored_all[caches["dev"].ok].reset_index(drop=True)
        scored_all[["file_id", "system", "label", "score"]].to_csv(out_dir / f"dev_scores_{fold}.csv", index=False)
        report = fold_report(scored, excluded)
        report.update({"spoof_gmm": spoof_info, "spoof_training_utterances": int(len(spoof_utts)),
                       "spoof_training_attacks": sorted(set(systems[spoof_utts])),
                       "scoring_seconds": round(time.perf_counter() - t0, 1)})
        results[fold] = report
        line = f"  dev_all EER {report['dev_all']['eer']:.2%} AUC {report['dev_all']['roc_auc']:.3f}"
        if excluded:
            h = report["dev_heldout"]
            line += f" | held-out {excluded[0]} EER {h['eer']:.2%} AUC {h['roc_auc']:.3f}"
        print(line)

    report = {
        "experiment": "A1 LFCC-GMM baseline" if vad else "A2a LFCC-GMM with silence kept (VAD off, diagnostic)",
        "vad": args.vad,
        "version": version,
        "status": "experiment (dev only; never registered; not used by the application)",
        "scoring": "whole utterance: mean frame log-likelihood ratio (bona fide minus spoof)",
        "decision_threshold_for_report": LLR_THRESHOLD,
        "note": "Nothing was tuned on dev. Held-out attacks were excluded from the spoof GMM's training data.",
        "feature_settings": settings.to_dict(),
        "gmm": {"components": args.components, "covariance": "diag", "frames_per_class": args.frames_per_class,
                "max_iter": args.max_iter, "init": "k-means++", "seed": args.seed},
        "data": {"train": asvspoof.describe(train_df), "dev": asvspoof.describe(dev_df),
                 "limit_train": args.limit_train, "limit_dev": args.limit_dev},
        "extraction": extraction,
        "bonafide_gmm": bona_info,
        "folds": results,
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    write_json(out_dir / "report.json", report)
    print(f"\n{'A1' if vad else 'A2a (VAD off)'} LFCC-GMM (dev only, not registered): report in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
