"""A2a-1: silence-only probe (diagnostic experiment, dev only).

How much of the bona fide / spoof label can be predicted from silence
alone? For each file, only the project's own VAD (``vad_top_db``) is used to
measure: total duration, leading and trailing silence, the non-speech share
and the number of speech segments. No spectral content is used. A logistic
regression trained on the ASVspoof 2019 LA **train** partition is scored on
**dev**, with the same folds as A1 (``full`` and held-out attacks).

A low EER here means silence is a label shortcut in the data, so any gain
from keeping silence in a detector (``train_gmm_baseline --vad off``) cannot
be trusted as genuine spoof detection.

Safety: only train and dev are loaded; every path is checked against the
evaluation partition before it is read (also in the worker processes). The
database is never opened for writing; nothing is registered. Results go to a
new folder ``artifacts/experiments/a2_silence_probe/<version>/`` (an existing
folder is refused).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voice_auth.audio.preprocessing import load_audio_file, standardize
from voice_auth.audio.quality_check import detect_speech_intervals
from voice_auth.config.settings import Settings, default_artifacts_dir
from voice_auth.training import asvspoof
from voice_auth.training.common import default_workers, print_progress, timestamp_version, write_json
from voice_auth.training.feature_pipeline import _run
from voice_auth.training.train_gmm_baseline import (
    DEFAULT_FOLDS,
    ExperimentError,
    fold_report,
    is_eval_path,
    parse_folds,
    read_settings,
    refuse_eval_paths,
)
from voice_auth.utils.metrics import compute_eer

logger = logging.getLogger(__name__)

FEATURES = ("duration_s", "leading_silence_s", "trailing_silence_s", "nonspeech_ratio", "n_segments")
EXPERIMENT_SUBDIR = Path("experiments") / "a2_silence_probe"
PROBA_THRESHOLD = 0.5


def silence_features(audio: np.ndarray, sample_rate: int, settings: Settings) -> dict[str, float]:
    """Silence measurements of a standardized signal (no spectral content)."""
    n = audio.size
    duration = n / sample_rate
    intervals = detect_speech_intervals(audio, settings)
    if intervals.size == 0:
        return {"duration_s": duration, "leading_silence_s": duration, "trailing_silence_s": 0.0,
                "nonspeech_ratio": 1.0, "n_segments": 0.0}
    speech = float(np.sum(intervals[:, 1] - intervals[:, 0]))
    return {
        "duration_s": duration,
        "leading_silence_s": intervals[0, 0] / sample_rate,
        "trailing_silence_s": (n - intervals[-1, 1]) / sample_rate,
        "nonspeech_ratio": 1.0 - speech / n,
        "n_segments": float(len(intervals)),
    }


def _silence_worker(args: tuple[int, str, Settings]) -> tuple[int, dict[str, float] | None, str]:
    index, path, settings = args
    if is_eval_path(path):
        return index, None, f"{Path(path).name}: refused (evaluation partition)"
    try:
        audio, sr = load_audio_file(path)
        return index, silence_features(standardize(audio, sr, settings), settings.sample_rate, settings), ""
    except Exception as exc:
        return index, None, f"{Path(path).name}: {exc}"


def extract(df: pd.DataFrame, settings: Settings, workers: int) -> tuple[pd.DataFrame, list[str]]:
    paths = df["path"].tolist()
    refuse_eval_paths(paths)
    rows: list[dict[str, float] | None] = [None] * len(paths)
    errors: list[str] = []
    for done, (index, feats, error) in enumerate(_run(_silence_worker, paths, settings, workers), start=1):
        if feats is None:
            errors.append(error)
        else:
            rows[index] = feats
        if done % 1000 == 0 or done == len(paths):
            print_progress(done, len(paths))
    ok = np.array([r is not None for r in rows])
    table = pd.DataFrame([r if r is not None else {k: np.nan for k in FEATURES} for r in rows])
    out = pd.concat([df[["file_id", "system", "label"]].reset_index(drop=True), table], axis=1)
    return out[ok].reset_index(drop=True), errors


def make_model(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))


def univariate_auc(dev: pd.DataFrame, attack: str) -> dict[str, float]:
    """AUC of each single silence measurement for bona fide vs one attack (direction-free: max(AUC, 1-AUC))."""
    from sklearn.metrics import roc_auc_score

    rows = dev[(dev["label"] == 1) | (dev["system"] == attack)]
    result = {}
    for name in FEATURES:
        auc = float(roc_auc_score(rows["label"], rows[name]))
        result[name] = round(max(auc, 1.0 - auc), 4)
    return result


def single_feature_eer(dev: pd.DataFrame, attack: str) -> dict[str, float]:
    """EER of each single silence measurement for bona fide vs one attack (best direction)."""
    rows = dev[(dev["label"] == 1) | (dev["system"] == attack)]
    return {name: round(min(compute_eer(rows["label"], rows[name])[0],
                            compute_eer(rows["label"], -rows[name])[0]), 4) for name in FEATURES}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="A2a-1: silence-only probe (dev only, diagnostic)")
    p.add_argument("--asvspoof-root", help="ASVspoof 2019 'LA' folder (default: the stored setting)")
    p.add_argument("--folds", default=DEFAULT_FOLDS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--limit-train", type=int, help="stratified subset (tests only)")
    p.add_argument("--limit-dev", type=int, help="stratified subset (tests only)")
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
    settings = read_settings()
    root = args.asvspoof_root or settings.asvspoof_root
    if not root:
        raise ExperimentError("No ASVspoof root given (--asvspoof-root).")
    if is_eval_path(root):
        raise ExperimentError("The dataset root points into the evaluation partition.")
    data = {}
    for partition, limit in (("train", args.limit_train), ("dev", args.limit_dev)):
        df = asvspoof.stratified_subset(asvspoof.load_partition(root, partition), limit, args.seed)
        refuse_eval_paths(df["path"].tolist())
        data[partition] = df.reset_index(drop=True)
    folds = parse_folds(args.folds, data["train"])
    out_dir = default_artifacts_dir() / EXPERIMENT_SUBDIR / timestamp_version()
    out_dir.mkdir(parents=True, exist_ok=False)

    tables, extraction = {}, {}
    for partition, df in data.items():
        print(f"Silence measurements ({partition}, {len(df)} files)...")
        t0 = time.perf_counter()
        table, errors = extract(df, settings, args.workers)
        table.to_csv(out_dir / f"silence_features_{partition}.csv", index=False)
        tables[partition] = table
        extraction[partition] = {"files": len(df), "ok": len(table), "failed": len(errors),
                                 "errors_sample": errors[:5], "seconds": round(time.perf_counter() - t0, 1)}
        print(f"  {partition}: {len(table)} ok, {len(errors)} failed")

    train, dev = tables["train"], tables["dev"]
    results: dict[str, Any] = {}
    for excluded in folds:
        fold = "full" if not excluded else f"heldout_{excluded[0]}"
        rows = train[~train["system"].isin(excluded)]
        model = make_model(args.seed).fit(rows[list(FEATURES)], rows["label"])
        scored = dev.assign(score=model.predict_proba(dev[list(FEATURES)])[:, 1])
        scored[["file_id", "system", "label", "score"]].to_csv(out_dir / f"dev_scores_{fold}.csv", index=False)
        report = fold_report(scored, excluded, PROBA_THRESHOLD)
        report["training_attacks"] = sorted(set(rows.loc[rows["label"] == 0, "system"]))
        report["coefficients_standardized"] = dict(zip(FEATURES, np.round(model[-1].coef_[0], 4).tolist()))
        results[fold] = report
        line = f"  {fold}: dev_all EER {report['dev_all']['eer']:.2%} AUC {report['dev_all']['roc_auc']:.3f}"
        if excluded:
            line += f" | held-out {excluded[0]} EER {report['dev_heldout']['eer']:.2%} " \
                    f"AUC {report['dev_heldout']['roc_auc']:.3f}"
        print(line)

    attacks = sorted(set(dev.loc[dev["label"] == 0, "system"]))
    means = dev.groupby("system")[list(FEATURES)].mean().round(4)
    report = {
        "experiment": "A2a-1 silence-only probe (diagnostic)",
        "status": "experiment (dev only; never registered; not used by the application)",
        "method": "standardized signal -> project VAD (top_db) -> 5 silence measurements -> "
                  "standardized logistic regression (class-balanced)",
        "features": list(FEATURES),
        "vad_top_db": settings.vad_top_db,
        "data": {"train": asvspoof.describe(data["train"]), "dev": asvspoof.describe(data["dev"]),
                 "limit_train": args.limit_train, "limit_dev": args.limit_dev},
        "extraction": extraction,
        "folds": results,
        "dev_univariate_auc_per_attack": {a: univariate_auc(dev, a) for a in attacks},
        "dev_feature_means_by_system": means.to_dict(orient="index"),
        "dev_single_feature_eer_A04": single_feature_eer(dev, "A04") if "A04" in attacks else {},
        "total_seconds": round(time.perf_counter() - started, 1),
    }
    write_json(out_dir / "report.json", report)
    print(f"\nA2a-1 silence probe (dev only, diagnostic): report in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
