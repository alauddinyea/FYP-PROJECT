"""Train the CNN anti-spoofing model on ASVspoof 2019 LA.

    python -m voice_auth.training.train_antispoof --asvspoof-root C:\\datasets\\ASVspoof2019\\LA\\LA

Data usage (no leakage):
    * train partition   : model weights and feature-normalization statistics
    * dev partition     : early stopping and the reported dev metrics
    * eval partition    : NOT used here; see evaluate_antispoof.py

Outputs ``artifacts/antispoof/<version>/`` (model, config, history, dev
metrics, plots) and registers the version as the active model. A model is
written as "trained" only after training completes successfully and its
inference-mode dev scores are not collapsed; a collapsed model is saved as
"collapsed" (never loadable) and is not registered (exit code 3).

Training never sets the decision threshold: its dev scores use one 4 s crop
per file, unlike live inference. Calibrate afterwards on dev with the live
scoring path: python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold

Held-out-attack experiments (dev only): ``--exclude-attacks A04`` removes
those spoofing systems from training and from the dev set used for early
stopping, then scores the whole dev partition and reports seen vs. held-out
(unseen) attack EER in ``heldout_dev.json``. Such a model is never registered.

Feature experiments: ``--features lfcc`` (or ``spectrogram``, the full
log-power spectrogram) trains on LFCC instead of the
configured ``antispoof_feature`` for this run only (settings are not
changed; features are cached separately). Because the application could not
load such a model, it must be combined with ``--no-register`` or
``--exclude-attacks``.

Augmentation (training only): ``--augment`` adds one augmented copy of each
train file (noise and/or filtering, see ``augmentation.py``) and trains on
random 4 s crops of up to 6 s of features; each item is drawn from the
original or the augmented copy with equal probability. Dev features,
normalization statistics and the reported metrics are unchanged.

Architecture experiments: ``--model lcnn`` trains the light CNN with
max-feature-map (``build_lcnn``) instead of the default CNN. It is refused
unless combined with ``--no-register`` or ``--exclude-attacks``, so an
experimental architecture never becomes the active model.

Separate experiment output: ``--experiment-dir NAME`` (only with
``--no-register`` or ``--exclude-attacks``, and with ``--asvspoof-root``)
saves the model under ``artifacts/experiments/NAME/<version>/`` instead of
``artifacts/antispoof/``, writes the held-out per-file dev scores
(``heldout_dev_scores.csv``) and NEVER opens the database for writing:
settings are read read-only and nothing is saved to them.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import ANTISPOOF_FEATURES, Settings, SettingsError
from voice_auth.models.antispoof_model import (
    ARCHITECTURES,
    MODEL_NAME,
    STATUS_COLLAPSED,
    AntiSpoofDetector,
    STATUS_TRAINED,
    build_model,
    collapse_problem,
    feature_settings,
    normalize,
    save_model,
    score_diagnostics,
)
from voice_auth.training import asvspoof
from voice_auth.training.common import (
    default_workers,
    headline,
    open_environment,
    print_progress,
    timestamp_version,
    write_json,
)
from voice_auth.training.augmentation import AugmentConfig
from voice_auth.training.evaluate_antispoof import per_attack_eer
from voice_auth.training.feature_pipeline import FeatureCacheError, extract_fixed_features, normalization_stats
from voice_auth.training.plots import plot_confusion_matrix, plot_history, plot_score_distribution
from voice_auth.utils.metrics import classification_report

# --experiment-dir names: a single lower-case folder name (no path separators).
EXPERIMENT_NAME = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")

logger = logging.getLogger(__name__)

# Probability that a training item is read from its augmented copy (--augment).
AUGMENTED_PROB = 0.5
# --augment stores this many times antispoof_frames for random crops.
CROP_SOURCE_RATIO = 1.5


@dataclass
class Split:
    """Features (possibly a memmap), 0/1 labels and the usable row indices.

    ``augmented`` optionally holds an augmented copy of every row (training only).
    """

    features: np.ndarray
    labels: np.ndarray
    indices: np.ndarray
    augmented: np.ndarray | None = field(default=None, repr=False)

    @property
    def size(self) -> int:
        return int(self.indices.size)


@dataclass
class TrainingOutcome:
    version: str
    model_dir: Path
    dev_report: dict[str, Any]
    epochs_run: int
    seconds: float
    collapsed: str | None = None  # reason if inference-mode dev scores collapsed


def _make_sequence(split: Split, mean: np.ndarray, std: np.ndarray, batch_size: int,
                   shuffle: bool, seed: int, crop: int | None = None) -> Any:
    """Keras PyDataset reading batches from (memmapped) features.

    With ``split.augmented``, each item is read from the augmented copy with
    probability ``AUGMENTED_PROB``; with ``crop``, a random ``crop``-frame
    window is taken. Neither is used for dev (no augmented copy, no crop).
    """
    import keras

    class _Batches(keras.utils.PyDataset):
        def __init__(self) -> None:
            super().__init__()
            self.rng = np.random.default_rng(seed)
            self.order = np.sort(split.indices)
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self) -> int:
            return math.ceil(self.order.size / batch_size)

        def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
            # Sorted indices give sequential memmap reads within a batch.
            idx = np.sort(self.order[i * batch_size:(i + 1) * batch_size])
            x = np.asarray(split.features[idx])
            if split.augmented is not None:
                use = self.rng.random(idx.size) < AUGMENTED_PROB
                if use.any():
                    x[use] = split.augmented[idx[use]]
            if crop is not None:
                starts = self.rng.integers(0, x.shape[2] - crop + 1, idx.size)
                x = np.stack([row[:, s:s + crop] for row, s in zip(x, starts)])
            return normalize(x, mean, std), split.labels[idx].astype(np.float32)

        def on_epoch_end(self) -> None:
            if shuffle:
                self.rng.shuffle(self.order)

    return _Batches()


def class_weights(labels: np.ndarray) -> dict[int, float]:
    """Inverse-frequency weights (ASVspoof train is ~9:1 spoof:bona fide)."""
    n = labels.size
    counts = np.bincount(labels.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError("Training data must contain both bona fide and spoof samples.")
    return {c: float(n / (2 * counts[c])) for c in (0, 1)}


def train_model(
    train: Split,
    dev: Split,
    settings: Settings,
    out_dir: Path,
    version: str,
    epochs: int = 20,
    batch_size: int = 64,
    patience: int = 4,
    seed: int = 42,
    training_info: dict[str, Any] | None = None,
    extra_callbacks: Sequence[Any] = (),
    random_crop: bool = False,
    architecture: str = "cnn",
) -> TrainingOutcome:
    """Train, select the best epoch on dev, save artifacts and dev metrics.

    With ``random_crop``, ``train`` holds items longer than
    ``antispoof_frames`` and each epoch sees a random window of each.
    ``architecture`` is one of ``ARCHITECTURES`` (default: the CNN).
    """
    import keras

    if train.size == 0 or dev.size == 0:
        raise ValueError("Training and validation sets must not be empty.")
    start = time.perf_counter()
    model_dir = out_dir / version
    model_dir.mkdir(parents=True, exist_ok=True)

    ok = np.zeros(train.features.shape[0], dtype=bool)
    ok[train.indices] = True
    mean, std = normalization_stats(train.features, ok, seed=seed)

    n_coeffs, n_frames = train.features.shape[1:]
    crop = None
    if random_crop:
        if n_frames <= settings.antispoof_frames:
            raise ValueError("Random cropping needs training items longer than antispoof_frames.")
        n_frames = crop = settings.antispoof_frames
    model = build_model(architecture, n_coeffs, n_frames, seed=seed)
    history_file = model_dir / "history.csv"
    # Select on dev AUC, not the (unweighted) dev loss: the loss rewards outputs
    # near the class prior for every file, which is how a collapsed model wins.
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5,
                                          patience=max(1, patience // 2)),
        keras.callbacks.CSVLogger(str(history_file)),
        *extra_callbacks,
    ]
    history = model.fit(
        _make_sequence(train, mean, std, batch_size, shuffle=True, seed=seed, crop=crop),
        validation_data=_make_sequence(dev, mean, std, batch_size, shuffle=False, seed=seed),
        epochs=epochs,
        class_weight=class_weights(train.labels[train.indices]),
        callbacks=callbacks,
        verbose=2,
    )
    epochs_run = len(history.history["loss"])

    # Dev metrics with the restored best weights (fixed-length 4 s crops).
    dev_order = np.sort(dev.indices)
    scores = model.predict(_make_sequence(dev, mean, std, batch_size, shuffle=False, seed=seed),
                           verbose=0).ravel()
    dev_labels = dev.labels[dev_order]
    report = classification_report(dev_labels, scores, settings.antispoof_threshold)
    report["note"] = "dev partition, fixed-length centre crops; dev was also used for early stopping"
    diagnostics = score_diagnostics(scores)
    collapsed = collapse_problem(diagnostics)
    report["score_diagnostics"] = diagnostics
    if collapsed:
        logger.warning("Model %s rejected: %s", version, collapsed)
    seconds = time.perf_counter() - start

    config = {
        "model_name": MODEL_NAME,
        "version": version,
        "status": STATUS_COLLAPSED if collapsed else STATUS_TRAINED,
        "collapse_reason": collapsed,
        "score_diagnostics": diagnostics,
        "architecture": architecture,
        "label_convention": "output = P(bona fide); 1 = bona fide, 0 = spoof",
        "input_shape": [int(n_coeffs), int(n_frames), 1],
        "feature_settings": feature_settings(settings),
        "norm_mean": mean.tolist(),
        "norm_std": std.tolist(),
        "training": {
            **(training_info or {}),
            "epochs_requested": epochs,
            "epochs_run": epochs_run,
            "batch_size": batch_size,
            "patience": patience,
            "selection_metric": "val_auc",
            "seed": seed,
            "train_size": train.size,
            "dev_size": dev.size,
            "class_weights": class_weights(train.labels[train.indices]),
            "training_seconds": round(seconds, 1),
            "keras_version": keras.__version__,
        },
        "dev_metrics": headline(report),
    }
    save_model(model, model_dir, config)
    write_json(model_dir / "dev_metrics.json", report)
    plot_history(history_file, model_dir / "training_history.png")
    plot_confusion_matrix(report["confusion_matrix"], ["spoof", "bonafide"],
                          f"Dev @ threshold {report['threshold']:.2f}", model_dir / "dev_confusion.png")
    plot_score_distribution(dev_labels, scores, report["threshold"], ("spoof", "bonafide"),
                            "Dev score distribution", model_dir / "dev_scores.png")
    logger.info("Model %s saved to %s", version, model_dir)
    return TrainingOutcome(version, model_dir, report, epochs_run, seconds, collapsed)


def _split_from_partition(df, settings: Settings, cache_file: Path, workers: int, frames: int | None = None,
                          augment_config: AugmentConfig | None = None, rebuild_mismatched: bool = True) -> Split:
    features, ok = extract_fixed_features(df["path"].tolist(), settings, cache_file, workers, print_progress,
                                          frames, augment_config, rebuild_mismatched=rebuild_mismatched)
    return Split(features, df["label"].to_numpy(dtype=np.int64), np.flatnonzero(ok))


def parse_attacks(value: str | None) -> list[str]:
    return sorted({a.strip().upper() for a in value.split(",") if a.strip()}) if value else []


def exclusion_problem(excluded: Sequence[str], train_df) -> str | None:
    """Why ``excluded`` cannot be held out of this training partition, or None."""
    attacks = set(train_df.loc[train_df["label"] == 0, "system"])
    unknown = sorted(set(excluded) - attacks)
    if unknown:
        return f"unknown attack(s) {', '.join(unknown)}; the train partition has {', '.join(sorted(attacks))}."
    if attacks <= set(excluded):
        return "at least one attack must remain in training."
    return None


def keep_low_bins(split: Split, n_bins: int) -> Split:
    """The split restricted to its first ``n_bins`` frequency rows (a read-only view, no copy)."""
    augmented = None if split.augmented is None else split.augmented[:, :n_bins, :]
    return replace(split, features=split.features[:, :n_bins, :], augmented=augmented)


def max_freq_bins(max_freq_hz: float, settings: Settings) -> int:
    """Number of spectrogram bins whose centre frequency is below ``max_freq_hz``."""
    return int(math.ceil(max_freq_hz / (settings.sample_rate / settings.n_fft)))


def without_attacks(split: Split, systems: np.ndarray, excluded: Sequence[str]) -> Split:
    """The split minus the spoofed rows of the excluded systems (bona fide is kept)."""
    keep = ~np.isin(systems[split.indices], list(excluded))
    return replace(split, indices=split.indices[keep])


def heldout_report(model_dir: Path, dev: Split, dev_df, excluded: Sequence[str], settings: Settings,
                   batch_size: int, seed: int, scores_file: Path | None = None) -> dict[str, Any]:
    """Dev metrics of a model trained without ``excluded``: all, seen and held-out attacks.

    With ``scores_file``, the per-file dev scores are also written (CSV).
    """
    detector = AntiSpoofDetector.load(model_dir, settings)
    scores = detector.model.predict(_make_sequence(dev, detector.mean, detector.std, batch_size,
                                                   shuffle=False, seed=seed), verbose=0).ravel()
    scored = dev_df.iloc[np.sort(dev.indices)].assign(score=scores)
    if scores_file is not None:
        scored[["file_id", "system", "label", "score"]].to_csv(scores_file, index=False)
    held, bona = scored["system"].isin(excluded), scored["label"] == 1

    def summary(rows) -> dict[str, Any]:
        return headline(classification_report(rows["label"], rows["score"], settings.antispoof_threshold))

    return {
        "excluded_attacks": list(excluded),
        "scoring": "fixed-length centre crops (training path)",
        "note": "dev only; seen attacks were also used for early stopping, held-out attacks were not",
        "dev_all": summary(scored),
        "dev_seen": summary(scored[~held]),
        "dev_heldout": summary(scored[held | bona]),
        "per_attack_eer": per_attack_eer(scored),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asvspoof-root", help="path to the ASVspoof 2019 'LA' folder (saved to settings)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=4, help="early-stopping patience (epochs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, help="stratified subset size (quick experiments only)")
    parser.add_argument("--limit-dev", type=int, help="stratified subset size (quick experiments only)")
    parser.add_argument("--workers", type=int, default=default_workers(), help="feature-extraction processes")
    parser.add_argument("--no-register", action="store_true", help="do not make this the active model")
    parser.add_argument("--apply-threshold", action="store_true",
                        help="REFUSED: calibrate with evaluate_antispoof --partition dev --apply-threshold")
    parser.add_argument("--exclude-attacks",
                        help="comma-separated attacks (e.g. A04) held out of training and early stopping, "
                             "reported on dev as unseen; the model is never registered")
    parser.add_argument("--features", choices=ANTISPOOF_FEATURES,
                        help="CNN input features for this run (default: the configured antispoof_feature); "
                             "a different one needs --no-register or --exclude-attacks")
    parser.add_argument("--augment", action="store_true",
                        help="train on augmented copies (noise/filtering) and random 4 s crops; dev is unchanged")
    parser.add_argument("--model", choices=ARCHITECTURES, default="cnn",
                        help="network architecture; 'lcnn' needs --no-register or --exclude-attacks")
    parser.add_argument("--experiment-dir", metavar="NAME",
                        help="save under artifacts/experiments/NAME/ (needs --no-register or --exclude-attacks "
                             "and --asvspoof-root); the database is never written")
    parser.add_argument("--cache-tag", metavar="TAG",
                        help="prefix for this run's feature cache files (TAG_train..., TAG_dev...), so new "
                             "caches never touch existing ones; needs --experiment-dir")
    parser.add_argument("--artifacts-dir", metavar="PATH",
                        help="existing folder (e.g. on another drive) for this experiment's caches and results "
                             "(PATH/cache, PATH/experiments/NAME); settings are still read, read-only, from "
                             "the project database; needs --experiment-dir; not inside the project folder")
    parser.add_argument("--max-freq-hz", type=float, metavar="HZ",
                        help="keep only spectrogram bins whose centre frequency is below HZ (e.g. 7000), for "
                             "train, dev and held-out scoring alike; needs --experiment-dir and --features "
                             "spectrogram; the model is for experiments only")
    args = parser.parse_args(argv)
    if args.apply_threshold:
        print("Refusing --apply-threshold: training dev scores use 4 s crops, not the live scoring path. "
              "After training, calibrate with: "
              "python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold")
        return 2
    # Checked before the database or the dataset is opened.
    if args.model != "cnn" and not (args.no_register or args.exclude_attacks):
        print(f"Refusing --model {args.model}: an experimental architecture is never registered. "
              "Add --no-register (or --exclude-attacks) for an experiment.")
        return 2
    if args.experiment_dir is not None:
        if not (args.no_register or args.exclude_attacks):
            print("Refusing --experiment-dir: it is for experiments only. Add --no-register (or --exclude-attacks).")
            return 2
        if not EXPERIMENT_NAME.fullmatch(args.experiment_dir):
            print("Refusing --experiment-dir: use a simple name (lower-case letters, digits, '_').")
            return 2
        if not args.asvspoof_root:
            print("Refusing --experiment-dir without --asvspoof-root (settings are not changed in this mode).")
            return 2
    if args.cache_tag is not None:
        if args.experiment_dir is None:
            print("Refusing --cache-tag: it is for experiments only. Add --experiment-dir.")
            return 2
        if not EXPERIMENT_NAME.fullmatch(args.cache_tag):
            print("Refusing --cache-tag: use a simple name (lower-case letters, digits, '_').")
            return 2
    if args.max_freq_hz is not None:
        if args.experiment_dir is None:
            print("Refusing --max-freq-hz: it is for experiments only. Add --experiment-dir.")
            return 2
        if args.features != "spectrogram":
            print("Refusing --max-freq-hz: it applies to --features spectrogram only.")
            return 2
        if not 1000 < args.max_freq_hz:
            print("Refusing --max-freq-hz: the value must be above 1000 Hz.")
            return 2
    external_dir: Path | None = None
    if args.artifacts_dir is not None:
        if args.experiment_dir is None:
            print("Refusing --artifacts-dir: it is for experiments only. Add --experiment-dir.")
            return 2
        from voice_auth.config.settings import app_home

        external_dir = Path(args.artifacts_dir).expanduser().resolve()
        if not external_dir.is_dir():
            print(f"Refusing --artifacts-dir: {external_dir} is not an existing folder (it is never created).")
            return 2
        home = app_home().resolve()
        if external_dir == home or home in external_dir.parents:
            print(f"Refusing --artifacts-dir: {external_dir} is inside the project folder {home}; "
                  "use the default location instead.")
            return 2

    if args.experiment_dir is not None:
        # Experiment mode: the database is only read (never initialized, migrated or written).
        from voice_auth.config.settings import default_artifacts_dir
        from voice_auth.training.evaluate_speaker import read_only_settings

        # Settings always come from the project database (read-only), also with --artifacts-dir.
        db, settings = None, read_only_settings()
        artifacts_dir = external_dir if external_dir is not None else default_artifacts_dir()
    else:
        db, settings, artifacts_dir = open_environment()
    root = args.asvspoof_root or settings.asvspoof_root
    try:
        train_df = asvspoof.stratified_subset(asvspoof.load_partition(root, "train"), args.limit_train, args.seed)
        dev_df = asvspoof.stratified_subset(asvspoof.load_partition(root, "dev"), args.limit_dev, args.seed)
    except asvspoof.DatasetError as exc:
        print(f"Dataset error: {exc}")
        return 2
    excluded = parse_attacks(args.exclude_attacks)
    if excluded and (problem := exclusion_problem(excluded, train_df)):
        print(f"Refusing --exclude-attacks: {problem}")
        return 2
    features = args.features or settings.antispoof_feature
    if features != settings.antispoof_feature and not (args.no_register or excluded):
        print(f"Refusing --features {features}: the configured antispoof_feature is "
              f"'{settings.antispoof_feature}', so the application could not load this model. "
              "Add --no-register (or --exclude-attacks) for an experiment.")
        return 2
    try:
        replace(settings, antispoof_feature=features).validate()
    except SettingsError as exc:
        print(f"Refusing --features {features}: {exc}")
        return 2
    if db is not None and args.asvspoof_root and args.asvspoof_root != settings.asvspoof_root:
        settings.asvspoof_root = str(Path(args.asvspoof_root).resolve())
        db.save_settings(settings)
    # Used for this run only; the stored settings are never changed to it.
    run_settings = replace(settings, antispoof_feature=features)

    print(f"train: {asvspoof.describe(train_df)}  dev: {asvspoof.describe(dev_df)}  features: {features}")
    cache = artifacts_dir / "cache"
    # MFCC keeps the original cache names; other features get their own files.
    tag = "" if features == "mfcc" else f"_{features}"
    suffix = lambda limit: f"{tag}_n{limit}" if limit else tag  # noqa: E731
    prefix = f"{args.cache_tag}_" if args.cache_tag else ""
    print("Extracting train features (cached after the first run)...")
    augment_config = AugmentConfig(seed=args.seed) if args.augment else None
    augmented_failures = 0
    # Experiments never rebuild (overwrite) a complete cache that was built for other inputs.
    rebuild = args.experiment_dir is None
    try:
        if augment_config is None:
            train = _split_from_partition(train_df, run_settings,
                                          cache / f"{prefix}train{suffix(args.limit_train)}.npy", args.workers,
                                          rebuild_mismatched=rebuild)
        else:
            frames = int(run_settings.antispoof_frames * CROP_SOURCE_RATIO)
            stem = f"{prefix}train{suffix(args.limit_train)}"
            train = _split_from_partition(train_df, run_settings, cache / f"{stem}_crop{frames}.npy",
                                          args.workers, frames, rebuild_mismatched=rebuild)
            print("Extracting augmented train copies (cached after the first run)...")
            copies = _split_from_partition(train_df, run_settings, cache / f"{stem}_aug{frames}.npy",
                                           args.workers, frames, augment_config, rebuild_mismatched=rebuild)
            augmented_failures = len(train_df) - copies.size
            # Only files whose original and augmented features both exist are used.
            train = replace(train, indices=np.intersect1d(train.indices, copies.indices),
                            augmented=copies.features)
        print("Extracting dev features...")
        dev = _split_from_partition(dev_df, run_settings, cache / f"{prefix}dev{suffix(args.limit_dev)}.npy",
                                    args.workers, rebuild_mismatched=rebuild)
    except FeatureCacheError as exc:
        print(f"Refusing to continue: {exc}")
        return 2
    n_freq_bins = None
    if args.max_freq_hz is not None:
        nyquist = run_settings.sample_rate / 2
        if args.max_freq_hz >= nyquist:
            print(f"Refusing --max-freq-hz: the value must be below the Nyquist frequency ({nyquist:g} Hz).")
            return 2
        n_freq_bins = max_freq_bins(args.max_freq_hz, run_settings)
        all_bins = train.features.shape[1]
        # Train, early-stopping dev and held-out dev all get the same bins.
        train, dev = keep_low_bins(train, n_freq_bins), keep_low_bins(dev, n_freq_bins)
        top = (n_freq_bins - 1) * run_settings.sample_rate / run_settings.n_fft
        print(f"Keeping {n_freq_bins} of {all_bins} frequency bins "
              f"(centres 0-{top:g} Hz, below {args.max_freq_hz:g} Hz).")
    full_dev = dev
    if excluded:
        print(f"Holding out {', '.join(excluded)} from training and early stopping.")
        train = without_attacks(train, train_df["system"].to_numpy(), excluded)
        dev = without_attacks(dev, dev_df["system"].to_numpy(), excluded)
    train_used = train_df[~train_df["system"].isin(excluded)]
    dev_used = dev_df[~dev_df["system"].isin(excluded)]

    version = timestamp_version()
    info = {
        "dataset": "ASVspoof 2019 LA",
        "train_partition": asvspoof.describe(train_used) | {"subset_limit": args.limit_train},
        "dev_partition": asvspoof.describe(dev_used) | {"subset_limit": args.limit_dev},
        "feature_failures": {"train": int(len(train_used) - train.size), "dev": int(len(dev_used) - dev.size)},
    }
    if excluded:
        info["excluded_attacks"] = excluded
    if augment_config is not None:
        info["augmentation"] = augment_config.to_dict() | {
            "augmented_prob": AUGMENTED_PROB, "random_crop_frames": run_settings.antispoof_frames,
            "crop_source_frames": frames, "augmented_failures_all_train": augmented_failures}
    out_root = (artifacts_dir / "experiments" / args.experiment_dir if args.experiment_dir
                else artifacts_dir / "antispoof")
    if (out_root / version).exists():
        print(f"Refusing to overwrite the existing result folder {out_root / version}.")
        return 2
    if args.experiment_dir:
        info["experiment_dir"] = f"experiments/{args.experiment_dir}"
    if external_dir is not None:
        info["artifacts_dir"] = str(external_dir)
    if n_freq_bins is not None:
        info["max_freq_hz"] = args.max_freq_hz
        info["n_freq_bins"] = n_freq_bins
    outcome = train_model(train, dev, run_settings, out_root, version, epochs=args.epochs,
                          batch_size=args.batch_size, patience=args.patience, seed=args.seed,
                          training_info=info, random_crop=augment_config is not None, architecture=args.model)
    if outcome.collapsed:
        print(f"\nREJECTED {version}: {outcome.collapsed}")
        print(f"Saved as status '{STATUS_COLLAPSED}' for diagnosis only (not registered, not loadable): "
              f"{outcome.model_dir}")
        return 3
    register = not args.no_register and not excluded and db is not None
    if register:
        db.register_model(MODEL_NAME, version, f"antispoof/{version}", config=info,
                          metrics={"dev": headline(outcome.dev_report)})

    r = outcome.dev_report
    print(f"\nTrained {version} in {outcome.seconds / 60:.1f} min ({outcome.epochs_run} epochs).")
    print(f"DEV (also used for early stopping): EER={r['eer']:.2%}  AUC={r['roc_auc']:.4f}  "
          f"acc@{r['threshold']:.2f}={r['accuracy']:.2%}  F1={r['f1']:.3f}")
    print(f"Artifacts: {outcome.model_dir}")
    print(f"Dev EER threshold on 4 s crops is {r['eer_threshold']:.4f} (for reference only, not used for "
          f"calibration); antispoof_threshold is unchanged at {settings.antispoof_threshold}.")
    if args.limit_train or args.limit_dev:
        print("NOTE: trained on a SUBSET - for experiments only, not for reported results.")
    if excluded:
        held = heldout_report(outcome.model_dir, full_dev, dev_df, excluded, run_settings, args.batch_size,
                              args.seed, scores_file=(outcome.model_dir / "heldout_dev_scores.csv"
                                                      if args.experiment_dir else None))
        write_json(outcome.model_dir / "heldout_dev.json", held)
        print(f"\nHELD-OUT ATTACK EXPERIMENT (dev only, {features}{', augmented' if args.augment else ''}"
              f"{', ' + args.model if args.model != 'cnn' else ''}, "
              "4 s crops; NOT registered): "
              f"held out {', '.join(excluded)}")
        for key, label in (("dev_all", "all dev attacks"), ("dev_seen", "seen attacks"),
                           ("dev_heldout", "held-out attacks")):
            m = held[key]
            print(f"  {label:17} EER={m['eer']:.2%}  AUC={m['roc_auc']:.4f}  (n={m['n']})")
        print("  per-attack EER: " + ", ".join(f"{k} {v:.1%}" for k, v in held["per_attack_eer"].items()))
        print(f"Report: {outcome.model_dir / 'heldout_dev.json'}")
    if register:
        print("Next: python -m voice_auth.training.evaluate_antispoof --partition dev --apply-threshold")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
