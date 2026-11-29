"""Evaluate a trained anti-spoofing model on an ASVspoof 2019 LA partition.

    python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold
    python -m voice_auth.training.evaluate_antispoof --partition eval

Scores every utterance through the same inference path as live
authentication (full-length features, sliding 4 s windows, mean
probability). Reports EER (threshold-free), accuracy/precision/recall/F1 and
the confusion matrix at the configured threshold, and per-attack EER.

``--apply-threshold`` (full dev partition of the active model only) sets
``antispoof_threshold`` to the dev EER threshold of this live scoring path
and records it as the model's calibration.

The eval partition contains attacks unseen in training (A07-A19), so its
results measure generalization. It is refused until the configured threshold
is the dev calibration, runs once per model version, in full, and never
sets or overrides the threshold.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voice_auth.models.antispoof_model import MODEL_NAME, AntiSpoofDetector, ModelNotReadyError
from voice_auth.models.model_manager import CALIBRATION_KEY, calibration_problem
from voice_auth.training import asvspoof
from voice_auth.training.common import default_workers, headline, open_environment, print_progress, write_json
from voice_auth.training.feature_pipeline import iter_features
from voice_auth.training.plots import plot_confusion_matrix, plot_score_distribution
from voice_auth.utils.metrics import classification_report, compute_eer

logger = logging.getLogger(__name__)

# Dev scored on the live path; kept apart from training's crop-based "dev" record.
DEV_INFERENCE_KEY = "dev_inference"


def calibrated_threshold(report: dict[str, Any]) -> float:
    """Dev EER threshold, rounded and clamped the way settings store it."""
    return min(max(round(float(report["eer_threshold"]), 4), 0.001), 0.999)


def argument_problem(args: argparse.Namespace) -> str | None:
    """Why these arguments could tune the threshold on eval (refused), or None."""
    if args.apply_threshold and (args.partition != "dev" or args.limit or args.threshold is not None
                                 or args.version):
        return ("--apply-threshold is only allowed on the full dev partition of the active model, "
                "without --threshold, --limit or --version.")
    if args.partition == "eval" and (args.threshold is not None or args.limit):
        return "eval is evaluated once, in full, at the dev-calibrated threshold (no --threshold or --limit)."
    return None


def score_files(detector: AntiSpoofDetector, paths: list[str], workers: int = 0, chunk: int = 256,
                progress=None) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (scores, ok_mask, mean model-inference ms per file)."""
    scores = np.full(len(paths), np.nan)
    ok = np.zeros(len(paths), dtype=bool)
    buffer: list[tuple[int, np.ndarray]] = []
    infer_seconds = 0.0

    def flush() -> None:
        nonlocal infer_seconds
        if not buffer:
            return
        start = time.perf_counter()
        values = detector.score_many([f.astype(np.float32) for _, f in buffer])
        infer_seconds += time.perf_counter() - start
        for (index, _), value in zip(buffer, values):
            scores[index], ok[index] = value, True
        buffer.clear()

    for done, (index, feats, error) in enumerate(iter_features(paths, detector_settings(detector), workers), 1):
        if feats is None:
            logger.warning("Skipped %s", error)
        else:
            buffer.append((index, feats))
        if len(buffer) >= chunk:
            flush()
        if progress and (done % 200 == 0 or done == len(paths)):
            progress(done, len(paths))
    flush()
    per_file_ms = 1000 * infer_seconds / max(1, int(ok.sum()))
    return scores, ok, per_file_ms


def detector_settings(detector: AntiSpoofDetector):
    """Settings object matching the detector's training-time features."""
    from voice_auth.config.settings import Settings

    return Settings.from_dict(detector.config["feature_settings"])


def per_attack_eer(df: pd.DataFrame) -> dict[str, float]:
    """EER of each attack system against all bona fide utterances."""
    bona = df[df["label"] == 1]
    result: dict[str, float] = {}
    for system, spoof in df[df["label"] == 0].groupby("system"):
        subset = pd.concat([bona, spoof])
        result[str(system)] = compute_eer(subset["label"], subset["score"])[0]
    return dict(sorted(result.items()))


def evaluate(detector: AntiSpoofDetector, df: pd.DataFrame, threshold: float, out_dir: Path,
             partition: str, workers: int = 0) -> dict[str, Any]:
    start = time.perf_counter()
    scores, ok, per_file_ms = score_files(detector, df["path"].tolist(), workers, progress=print_progress)
    scored = df.assign(score=scores)[ok].reset_index(drop=True)
    if scored.empty:
        raise RuntimeError("No file could be scored.")
    report = classification_report(scored["label"], scored["score"], threshold)
    report.update({
        "partition": partition,
        "model_version": detector.version,
        "files_total": int(len(df)),
        "files_failed": int((~ok).sum()),
        "per_attack_eer": per_attack_eer(scored) if scored["label"].nunique() == 2 else {},
        "mean_inference_ms_per_file": round(per_file_ms, 2),
        "wall_clock_seconds": round(time.perf_counter() - start, 1),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", report)
    scored[["file_id", "speaker", "system", "key", "label", "score"]].to_csv(out_dir / "scores.csv", index=False)
    plot_confusion_matrix(report["confusion_matrix"], ["spoof", "bonafide"],
                          f"{partition} @ threshold {threshold:.2f}", out_dir / "confusion.png")
    plot_score_distribution(scored["label"].to_numpy(), scored["score"].to_numpy(), threshold,
                            ("spoof", "bonafide"), f"{partition} score distribution", out_dir / "scores.png")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--partition", choices=list(asvspoof.PARTITIONS), default="eval")
    parser.add_argument("--asvspoof-root")
    parser.add_argument("--version", help="model version (default: the active model)")
    parser.add_argument("--threshold", type=float, help="decision threshold (default: from settings)")
    parser.add_argument("--limit", type=int, help="stratified subset (quick checks only; stored separately)")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--apply-threshold", action="store_true",
                        help="dev only: set antispoof_threshold to the dev EER threshold (live scoring path)")
    args = parser.parse_args(argv)
    if problem := argument_problem(args):
        print(f"Refusing: {problem}")
        return 2

    db, settings, artifacts_dir = open_environment()
    record = db.get_model(MODEL_NAME, args.version) if args.version else db.get_active_model(MODEL_NAME)
    if record is None:
        print("No trained anti-spoofing model found. Train one first: python -m voice_auth.training.train_antispoof")
        return 2
    try:
        detector = AntiSpoofDetector.load(artifacts_dir / record["path"], settings)
        df = asvspoof.load_partition(args.asvspoof_root or settings.asvspoof_root, args.partition)
    except (ModelNotReadyError, asvspoof.DatasetError) as exc:
        print(f"Error: {exc}")
        return 2
    if args.partition == "eval":
        if "eval" in record["metrics"]:
            print(f"Refusing: {record['version']} already has an eval result; eval is run once per model.")
            return 2
        if problem := calibration_problem(record["metrics"], settings.antispoof_threshold):
            print(f"Refusing: {problem}")
            return 2
    df = asvspoof.stratified_subset(df, args.limit, args.seed)
    threshold = settings.antispoof_threshold if args.threshold is None else args.threshold
    base = DEV_INFERENCE_KEY if args.partition == "dev" else args.partition
    key = base if not args.limit else f"{base}_subset{args.limit}"
    out_dir = artifacts_dir / record["path"] / f"eval_{key}"

    print(f"Evaluating {record['version']} on {key}: {asvspoof.describe(df)}")
    report = evaluate(detector, df, threshold, out_dir, key, args.workers)
    db.update_model_metrics(MODEL_NAME, record["version"], key, headline(report))
    if args.apply_threshold:
        # Record the calibration first: if saving the setting fails, the two
        # disagree and the check stays NOT READY.
        calibrated = calibrated_threshold(report)
        db.update_model_metrics(MODEL_NAME, record["version"], CALIBRATION_KEY, {
            "partition": "dev", "scoring": "sliding_window_mean", "threshold": calibrated,
            "n": report["n"], "eer": report["eer"]})
        settings.antispoof_threshold = calibrated
        db.save_settings(settings)

    print(f"\n{key.upper()} RESULTS ({report['n']} files, {report['files_failed']} failed)")
    print(f"  EER            {report['eer']:.2%} (threshold at EER {report['eer_threshold']:.3f})")
    print(f"  ROC AUC        {report['roc_auc']:.4f}")
    print(f"  @ threshold {threshold:.2f}: accuracy {report['accuracy']:.2%}, precision {report['precision']:.3f}, "
          f"recall {report['recall']:.3f}, F1 {report['f1']:.3f}")
    print(f"  spoof accepted (FAR) {report['far']:.2%}, bona fide rejected (FRR) {report['frr']:.2%}")
    print(f"  confusion [[spoof->spoof, spoof->bona], [bona->spoof, bona->bona]] = {report['confusion_matrix']}")
    if report["per_attack_eer"]:
        print("  per-attack EER: " + ", ".join(f"{k} {v:.1%}" for k, v in report["per_attack_eer"].items()))
    print(f"  mean model inference {report['mean_inference_ms_per_file']} ms/file (excludes feature extraction)")
    print(f"Report: {out_dir}")
    if args.limit:
        print("NOTE: SUBSET evaluation - not a full-partition result.")
    if args.apply_threshold:
        print(f"antispoof_threshold set to {settings.antispoof_threshold} (dev EER, live scoring path).")
        print("Next: python -m voice_auth.training.evaluate_antispoof --partition eval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
