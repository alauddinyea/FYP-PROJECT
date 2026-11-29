"""Standalone LFCC-GMM inference for single audio files (diagnostic; read-only).

Scores audio files with the A1 LFCC-GMM baseline
(``artifacts/experiments/a1_lfcc_gmm/<version>/``) exactly as the experiment did:

1. ``speech_signal``: standardize to 16 kHz mono -> project VAD (silence removed)
   -> peak normalization (the whole signal if no speech is found);
2. LFCC + deltas + delta-deltas (60 dims) with the feature settings stored in
   the run's ``report.json``; frames rounded to float16 as in the experiment cache;
3. score = mean frame log-likelihood ratio log p(x|bona fide) - log p(x|spoof),
   computed from the saved diagonal-covariance GMM parameters (``.npz``).

Higher scores mean "more bona fide". The default threshold 0.0 is the
equal-prior Bayes point of a log-likelihood ratio and is UNCALIBRATED: it was
never tuned for this model or for any operating condition.

Safety: model files and reports are only read; the database is not opened
(feature settings come from ``report.json``); nothing is registered; paths in
the ASVspoof evaluation partition are refused before reading.

Usage::

    python -m voice_auth.training.gmm_infer FILE [FILE ...] [--model full|heldout_A01|heldout_A06]
    python -m voice_auth.training.gmm_infer --dev-check --asvspoof-root C:\\...\\LA
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import PROJECT_ROOT, Settings
from voice_auth.features.mfcc_extractor import antispoof_features
from voice_auth.training.feature_pipeline import speech_signal
from voice_auth.training.train_gmm_baseline import is_eval_path, lfcc_settings

DEFAULT_RUN = PROJECT_ROOT / "artifacts" / "experiments" / "a1_lfcc_gmm" / "v20261119-173556"
UNCALIBRATED_THRESHOLD = 0.0
MODELS = ("full", "heldout_A01", "heldout_A04", "heldout_A06")
DEV_CHECK_SEED = 42
DEV_CHECK_PER_CLASS = 10


class InferenceError(RuntimeError):
    """A model file, report or input cannot be used."""


@dataclass(frozen=True)
class DiagGmm:
    """A diagonal-covariance GMM rebuilt from saved parameters."""

    weights: np.ndarray      # (k,)
    means: np.ndarray        # (k, d)
    covariances: np.ndarray  # (k, d)

    @classmethod
    def load(cls, path: Path) -> "DiagGmm":
        if not path.is_file():
            raise InferenceError(f"GMM parameter file not found: {path}")
        with np.load(path, allow_pickle=False) as z:
            gmm = cls(np.asarray(z["weights"], np.float64), np.asarray(z["means"], np.float64),
                      np.asarray(z["covariances"], np.float64))
        k, d = gmm.means.shape
        if gmm.weights.shape != (k,) or gmm.covariances.shape != (k, d) or np.any(gmm.covariances <= 0):
            raise InferenceError(f"Invalid GMM parameters in {path}")
        return gmm

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Per-frame log-likelihood, ``(n,)`` (same formula as scikit-learn's diagonal GMM)."""
        precision = 1.0 / self.covariances
        d = self.means.shape[1]
        log_det = np.sum(np.log(self.covariances), axis=1)
        maha = (x ** 2) @ precision.T - 2.0 * x @ (self.means * precision).T + np.sum(self.means ** 2 * precision, axis=1)
        log_prob = -0.5 * (d * np.log(2.0 * np.pi) + log_det + maha) + np.log(self.weights)
        top = log_prob.max(axis=1, keepdims=True)
        return (top + np.log(np.exp(log_prob - top).sum(axis=1, keepdims=True))).ravel()


@dataclass(frozen=True)
class GmmPair:
    name: str
    bonafide: DiagGmm
    spoof: DiagGmm
    settings: Settings
    run_dir: Path
    dev_eer_threshold: float | None  # measured on dev in the experiment; information only


def load_pair(run_dir: Path = DEFAULT_RUN, model: str = "full") -> GmmPair:
    if model not in MODELS:
        raise InferenceError(f"Unknown model {model!r}; expected one of {', '.join(MODELS)}.")
    report_file = run_dir / "report.json"
    if not report_file.is_file():
        raise InferenceError(f"Experiment report not found: {report_file}")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    settings = lfcc_settings(Settings.from_dict(report["feature_settings"]))
    fold = report.get("folds", {}).get(model, {})
    dev = fold.get("dev_heldout") or fold.get("dev_all") or {}
    return GmmPair(model, DiagGmm.load(run_dir / "gmm_bonafide.npz"), DiagGmm.load(run_dir / f"gmm_spoof_{model}.npz"),
                   settings, run_dir, dev.get("eer_threshold"))


def lfcc_frames(path: str | Path, settings: Settings) -> np.ndarray:
    """``(frames, 60)`` features exactly as in the A1 experiment cache (float16 values, float64 array)."""
    if is_eval_path(path):
        raise InferenceError(f"Refusing to read evaluation-partition data: {path}")
    signal = speech_signal(str(path), settings)
    feats = antispoof_features(signal, settings.sample_rate, settings)
    return np.ascontiguousarray(feats.T, dtype=np.float16).astype(np.float64)


def score_file(path: str | Path, pair: GmmPair, threshold: float = UNCALIBRATED_THRESHOLD) -> dict[str, Any]:
    t0 = time.perf_counter()
    frames = lfcc_frames(path, pair.settings)
    t1 = time.perf_counter()
    llr = float(np.mean(pair.bonafide.score_samples(frames) - pair.spoof.score_samples(frames)))
    t2 = time.perf_counter()
    return {
        "file": Path(path).name,
        "model": pair.name,
        "predicted": "BONAFIDE" if llr >= threshold else "SPOOF",
        "llr": llr,
        "threshold": threshold,
        "threshold_status": "uncalibrated" if threshold == UNCALIBRATED_THRESHOLD else "user-supplied (not stored)",
        "frames": int(frames.shape[0]),
        "speech_seconds": round(frames.shape[0] * pair.settings.hop_length / pair.settings.sample_rate, 2),
        "feature_ms": round((t1 - t0) * 1000, 1),
        "scoring_ms": round((t2 - t1) * 1000, 1),
        "total_ms": round((t2 - t0) * 1000, 1),
    }


# ------------------------------------------------------------- dev check
def dev_check(root: Path, run_dir: Path = DEFAULT_RUN, per_class: int = DEV_CHECK_PER_CLASS,
              seed: int = DEV_CHECK_SEED, threshold: float = UNCALIBRATED_THRESHOLD) -> list[dict[str, Any]]:
    """Score a seeded dev sample (bona fide, A01, A06) and compare with the saved dev scores.

    A01 files use the model trained without A01, A06 files the model trained
    without A06; bona fide files are scored with both held-out models.
    """
    import pandas as pd

    if is_eval_path(root):
        raise InferenceError("The dataset root points into the evaluation partition.")
    flac = Path(root) / "ASVspoof2019_LA_dev" / "flac"
    saved = {m: pd.read_csv(run_dir / f"dev_scores_{m}.csv").set_index("file_id") for m in ("heldout_A01", "heldout_A06")}
    ref = saved["heldout_A01"]
    rng = np.random.default_rng(seed)
    picks = {cls: sorted(rng.choice(ref.index[ref["system"] == cls].to_numpy(), per_class, replace=False))
             for cls in ("-", "A01", "A06")}
    pairs = {m: load_pair(run_dir, m) for m in saved}
    plan = [(fid, "BONAFIDE", m) for fid in picks["-"] for m in ("heldout_A01", "heldout_A06")]
    plan += [(fid, "SPOOF (A01)", "heldout_A01") for fid in picks["A01"]]
    plan += [(fid, "SPOOF (A06)", "heldout_A06") for fid in picks["A06"]]
    rows = []
    for fid, actual, model in plan:
        path = flac / f"{fid}.flac"
        if not path.is_file():
            raise InferenceError(f"Dev file not found: {path}")
        r = score_file(path, pairs[model], threshold)
        saved_score = float(saved[model].loc[fid, "score"])
        r.update(actual=actual, saved_llr=saved_score, abs_diff=abs(r["llr"] - saved_score),
                 correct=(r["predicted"] == "BONAFIDE") == (actual == "BONAFIDE"))
        rows.append(r)
    return rows


def print_rows(rows: list[dict[str, Any]], with_reference: bool) -> None:
    head = f"{'file':16} {'model':12} {'actual':12} {'predicted':9} {'LLR':>9} {'thr':>5} {'ok':3} {'ms':>7}"
    if with_reference:
        head += f" {'saved LLR':>10} {'|diff|':>9}"
    print(head)
    for r in rows:
        line = (f"{r['file']:16} {r['model']:12} {r.get('actual', '?'):12} {r['predicted']:9} {r['llr']:9.4f} "
                f"{r['threshold']:5.2f} {('yes' if r.get('correct') else 'NO') if 'correct' in r else '-':3} "
                f"{r['total_ms']:7.1f}")
        if with_reference:
            line += f" {r['saved_llr']:10.4f} {r['abs_diff']:9.2e}"
        print(line)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LFCC-GMM inference (diagnostic; threshold 0.0 is uncalibrated)")
    p.add_argument("files", nargs="*", help="audio files to score")
    p.add_argument("--model", choices=MODELS, default="full", help="spoof GMM to use (default: full)")
    p.add_argument("--threshold", type=float, default=UNCALIBRATED_THRESHOLD,
                   help="decision threshold for this run only (default 0.0, uncalibrated; never stored)")
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="A1 experiment folder")
    p.add_argument("--dev-check", action="store_true",
                   help="score 10 bona fide + 10 A01 + 10 A06 dev files and compare with the saved dev scores")
    p.add_argument("--asvspoof-root", type=Path, help="ASVspoof 2019 'LA' folder (for --dev-check)")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    args = p.parse_args(argv)
    try:
        if args.dev_check:
            if not args.asvspoof_root:
                raise InferenceError("--dev-check needs --asvspoof-root.")
            rows = dev_check(args.asvspoof_root, args.run_dir, threshold=args.threshold)
        else:
            if not args.files:
                raise InferenceError("No audio files given.")
            pair = load_pair(args.run_dir, args.model)
            rows = [score_file(f, pair, args.threshold) for f in args.files]
    except InferenceError as exc:
        print(f"Error: {exc}")
        return 2
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"Threshold {args.threshold:g} ({rows[0]['threshold_status']}); score = mean frame LLR "
              "(bona fide - spoof); BONAFIDE if score >= threshold.")
        print_rows(rows, with_reference=args.dev_check)
        if args.dev_check:
            n_ok = sum(r["correct"] for r in rows)
            print(f"\ncorrect {n_ok}/{len(rows)} | max |score - saved score| = {max(r['abs_diff'] for r in rows):.2e} "
                  f"| mean time {np.mean([r['total_ms'] for r in rows]):.1f} ms, max {max(r['total_ms'] for r in rows):.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
