"""Evaluate (and calibrate) the speaker-verification baseline.

Data sources:
    --folder ROOT                        ROOT/<speaker_id>/*.wav|flac|ogg (own recordings, VoxCeleb subset...)
    --asvspoof-root LA --partition dev   bona fide utterances of ASVspoof 2019 LA, grouped by speaker
                                         (train or dev; the eval partition is refused)
    --asv-protocol dev                   the official ASVspoof 2019 LA dev speaker-verification protocol:
                                         its enrollment lists and target / non-target (and, with
                                         --include-spoof, spoof) trials (dev only; eval is refused)

Protocol (text-independent, mirrors live enrollment):
    For each speaker with enough valid utterances, ``enrollment_samples``
    random utterances form the template (mean of L2-normalized embeddings).
    Up to ``--tests-per-speaker`` other utterances are test trials. Every test
    utterance is scored against every template: same speaker = target trial,
    different speaker = non-target (impostor) trial. Utterances failing the
    enrollment quality checks are excluded and counted. With
    ``--asv-protocol``, templates come from the official enrollment lists
    (``enrollment_samples`` of them, or all with ``--enroll-all``) and the
    official trial list is scored.

Reports EER, the threshold at the EER, and FAR/FRR at the configured (or
``--threshold``) threshold, writing ``artifacts/speaker_eval/<run>/``.

Database writes are opt-in. Without ``--register`` the database is opened
read-only (it is never created or modified): nothing is registered and no
setting changes. With ``--register`` the run is recorded as an evaluation
(``speaker_baseline``) at its threshold; with ``--register --apply-threshold``
it is recorded instead as the calibration (``speaker_threshold``) and its EER
threshold is saved into the settings. Calibration is refused on the train
partition (the held-out speakers). The ASVspoof eval partitions are never read.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from voice_auth.config.settings import Settings, default_artifacts_dir, default_db_path, default_log_dir
from voice_auth.models.model_manager import SPEAKER_CALIBRATION_NAME, SPEAKER_THRESHOLD_NAME
from voice_auth.models.speaker_verification import MfccStatsEmbedder, cosine_similarity, l2_normalize
from voice_auth.training import asvspoof
from voice_auth.training.common import (
    default_workers,
    open_environment,
    print_progress,
    timestamp_version,
    write_json,
)
from voice_auth.training.feature_pipeline import iter_embeddings
from voice_auth.training.plots import plot_score_distribution
from voice_auth.utils.logging_config import setup_logging
from voice_auth.utils.metrics import classification_report, compute_eer
from voice_auth.utils.validators import ALLOWED_AUDIO_EXTENSIONS

logger = logging.getLogger(__name__)
EVAL_REFUSED = "Refusing to read the ASVspoof eval partition: it is reserved for final testing."


@dataclass
class Trials:
    labels: np.ndarray            # 1 = target, 0 = non-target
    scores: np.ndarray            # cosine similarity
    speakers_used: int
    enroll_per_speaker: int
    tests_per_speaker: int
    groups: np.ndarray | None = None                     # e.g. claimed speaker's gender, per trial
    spoof_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))  # spoof trials (ASV protocol)


def folder_utterances(root: Path) -> list[tuple[str, str]]:
    """``(speaker, path)`` pairs from ``root/<speaker>/<audio files>``."""
    if not root.is_dir():
        raise asvspoof.DatasetError(f"Folder not found: {root}")
    items = [(d.name, str(f)) for d in sorted(root.iterdir()) if d.is_dir()
             for f in sorted(d.iterdir()) if f.suffix.lower() in ALLOWED_AUDIO_EXTENSIONS]
    if not items:
        raise asvspoof.DatasetError(f"No audio found in speaker sub-folders of {root}")
    return items


def asvspoof_utterances(root: str, partition: str) -> list[tuple[str, str]]:
    if partition == "eval":
        raise asvspoof.DatasetError(EVAL_REFUSED)
    df = asvspoof.load_partition(root, partition)
    bona = df[df["label"] == 1]
    return list(zip(bona["speaker"], bona["path"]))


def build_trials(embeddings: dict[str, list[np.ndarray]], enroll_n: int, tests_per_speaker: int,
                 seed: int = 42) -> Trials:
    rng = np.random.default_rng(seed)
    templates: dict[str, np.ndarray] = {}
    tests: list[tuple[str, np.ndarray]] = []
    for speaker in sorted(embeddings):
        embs = embeddings[speaker]
        if len(embs) < enroll_n + 1:
            continue
        order = rng.permutation(len(embs))
        templates[speaker] = l2_normalize(np.mean([embs[i] for i in order[:enroll_n]], axis=0))
        tests += [(speaker, embs[i]) for i in order[enroll_n:enroll_n + tests_per_speaker]]
    if len(templates) < 2:
        raise ValueError(f"Need at least 2 speakers with >= {enroll_n + 1} valid utterances "
                         f"(found {len(templates)}).")
    labels, scores = [], []
    for speaker, template in templates.items():
        for test_speaker, emb in tests:
            labels.append(int(speaker == test_speaker))
            scores.append(cosine_similarity(template, emb))
    return Trials(np.array(labels), np.array(scores), len(templates), enroll_n, tests_per_speaker)


def build_asv_trials(protocol: asvspoof.AsvProtocol, embeddings: dict[str, np.ndarray],
                     enroll_n: int | None, seed: int = 42) -> Trials:
    """Score the official trial list. ``enroll_n=None`` uses every valid enrollment file.

    Trials whose test file or claimed speaker's template is unavailable are skipped.
    """
    rng = np.random.default_rng(seed)
    templates: dict[str, np.ndarray] = {}
    for speaker in sorted(protocol.enrollment):
        embs = [embeddings[p] for p in protocol.enrollment[speaker] if p in embeddings]
        n = len(embs) if enroll_n is None else enroll_n
        if len(embs) < max(1, n):
            continue
        chosen = rng.permutation(len(embs))[:n]
        templates[speaker] = l2_normalize(np.mean([embs[i] for i in chosen], axis=0))
    if len(templates) < 2:
        raise ValueError(f"Need at least 2 target speakers with enough valid enrollment files "
                         f"(found {len(templates)}).")
    trials = protocol.trials
    rows = trials[trials["speaker"].isin(templates) & trials["path"].isin(embeddings)]
    score = [cosine_similarity(templates[s], embeddings[p]) for s, p in zip(rows["speaker"], rows["path"])]
    rows = rows.assign(score=score)
    bona = rows[rows["kind"] != "spoof"]
    return Trials((bona["kind"] == "target").astype(int).to_numpy(), bona["score"].to_numpy(dtype=float),
                  len(templates), enroll_n or 0, 0, groups=bona["gender"].to_numpy(),
                  spoof_scores=rows.loc[rows["kind"] == "spoof", "score"].to_numpy(dtype=float))


def embed_utterances(utterances: list[tuple[str, str]], settings, workers: int
                     ) -> tuple[dict[str, list[np.ndarray]], list[str]]:
    speakers = [s for s, _ in utterances]
    by_speaker: dict[str, list[np.ndarray]] = defaultdict(list)
    errors: list[str] = []
    paths = [p for _, p in utterances]
    for done, (index, emb, error) in enumerate(iter_embeddings(paths, settings, workers), 1):
        if emb is None:
            errors.append(error)
        else:
            by_speaker[speakers[index]].append(emb)
        if done % 200 == 0 or done == len(paths):
            print_progress(done, len(paths))
    return dict(by_speaker), errors


def embed_paths(paths: list[str], settings, workers: int) -> tuple[dict[str, np.ndarray], list[str]]:
    """Embedding per path (failed files are left out and their errors returned)."""
    by_path: dict[str, np.ndarray] = {}
    errors: list[str] = []
    for done, (index, emb, error) in enumerate(iter_embeddings(paths, settings, workers), 1):
        if emb is None:
            errors.append(error)
        else:
            by_path[paths[index]] = emb
        if done % 200 == 0 or done == len(paths):
            print_progress(done, len(paths))
    return by_path, errors


def evaluate(trials: Trials, threshold: float, out_dir: Path, source: str) -> dict[str, Any]:
    report = classification_report(trials.labels, trials.scores, threshold)
    report.update({
        "source": source,
        "method": MfccStatsEmbedder.method,
        "speakers": trials.speakers_used,
        "enroll_per_speaker": trials.enroll_per_speaker,
        "tests_per_speaker": trials.tests_per_speaker,
        "target_trials": int(trials.labels.sum()),
        "nontarget_trials": int((trials.labels == 0).sum()),
        "note": "positive class = target (same speaker); FAR = impostors accepted, FRR = genuine rejected",
    })
    if trials.groups is not None:
        report["by_group"] = {}
        for group in sorted(set(trials.groups)):
            mask = trials.groups == group
            if len(set(trials.labels[mask])) == 2:
                eer, eer_threshold = compute_eer(trials.labels[mask], trials.scores[mask])
                report["by_group"][str(group)] = {"eer": eer, "eer_threshold": eer_threshold,
                                                  "target_trials": int(trials.labels[mask].sum()),
                                                  "nontarget_trials": int((trials.labels[mask] == 0).sum())}
    if trials.spoof_scores.size:
        report["spoof_trials"] = int(trials.spoof_scores.size)
        report["spoof_accept_rate"] = float(np.mean(trials.spoof_scores >= threshold))
        report["spoof_accept_rate_at_eer_threshold"] = float(
            np.mean(trials.spoof_scores >= report["eer_threshold"]))
    write_json(out_dir / "metrics.json", report)
    plot_score_distribution(trials.labels, trials.scores, threshold, ("impostor", "target"),
                            f"Speaker verification: {source}", out_dir / "scores.png")
    return report


def read_only_settings() -> Settings:
    """Stored settings, opening the database read-only (never creating or changing it)."""
    path = default_db_path()
    if not path.is_file():
        return Settings()
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    finally:
        conn.close()
    return Settings.from_dict({key: json.loads(value) for key, value in rows})


def argument_problem(args: argparse.Namespace) -> str | None:
    if "eval" in (args.partition, args.asv_protocol):
        return EVAL_REFUSED
    if args.asv_protocol and args.asv_protocol not in asvspoof.ASV_PARTITIONS:
        return f"--asv-protocol must be one of {', '.join(asvspoof.ASV_PARTITIONS)}."
    if args.apply_threshold and not args.register:
        return "--apply-threshold changes the database; add --register to allow that."
    if args.apply_threshold and not args.folder and not args.asv_protocol and args.partition == "train":
        return "--apply-threshold on train is not allowed: train speakers are the held-out test set."
    if args.apply_threshold and args.threshold is not None:
        return "--apply-threshold uses the EER threshold of this run; do not combine it with --threshold."
    if (args.enroll_all or args.include_spoof) and not args.asv_protocol:
        return "--enroll-all and --include-spoof need --asv-protocol."
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--folder", help="ROOT/<speaker>/*.wav layout")
    src.add_argument("--asv-protocol", metavar="PARTITION", help="official ASVspoof 2019 LA ASV protocol (dev)")
    parser.add_argument("--asvspoof-root", help="ASVspoof 2019 LA folder (default: from settings)")
    parser.add_argument("--partition", choices=list(asvspoof.PARTITIONS), default="dev",
                        help="bona fide utterances of this partition (eval is refused)")
    parser.add_argument("--tests-per-speaker", type=int, default=10)
    parser.add_argument("--enroll-all", action="store_true", help="ASV protocol: use all enrollment files")
    parser.add_argument("--include-spoof", action="store_true", help="ASV protocol: also score spoof trials")
    parser.add_argument("--threshold", type=float, help="threshold for FAR/FRR (default: from settings)")
    parser.add_argument("--register", action="store_true",
                        help="record the run in the database (otherwise the database is not modified)")
    parser.add_argument("--apply-threshold", action="store_true",
                        help="with --register: record as the calibration and save its EER threshold to settings")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if problem := argument_problem(args):
        print(f"Refusing: {problem}")
        return 2

    if args.register:
        db, settings, artifacts_dir = open_environment()
    else:
        setup_logging(default_log_dir())
        db, settings, artifacts_dir = None, read_only_settings(), default_artifacts_dir()
    root = args.asvspoof_root or settings.asvspoof_root
    try:
        if args.folder:
            source = f"folder:{Path(args.folder).name}"
            utterances = folder_utterances(Path(args.folder))
        elif args.asv_protocol:
            source = f"asvspoof2019_la_asv_{args.asv_protocol}"
            protocol = asvspoof.load_asv_protocol(root, args.asv_protocol)
        else:
            source = f"asvspoof2019_la_{args.partition}_bonafide"
            utterances = asvspoof_utterances(root, args.partition)
    except asvspoof.DatasetError as exc:
        print(f"Dataset error: {exc}")
        return 2

    try:
        if args.asv_protocol:
            if not args.include_spoof:
                protocol = replace(protocol, trials=protocol.trials[protocol.trials["kind"] != "spoof"])
            paths = sorted({p for files in protocol.enrollment.values() for p in files}
                           | set(protocol.trials["path"]))
            print(f"Embedding {len(paths)} utterances from {source}...")
            by_path, errors = embed_paths(paths, settings, args.workers)
            trials = build_asv_trials(protocol, by_path,
                                      None if args.enroll_all else settings.enrollment_samples, args.seed)
        else:
            print(f"Embedding {len(utterances)} utterances from {source}...")
            embeddings, errors = embed_utterances(utterances, settings, args.workers)
            trials = build_trials(embeddings, settings.enrollment_samples, args.tests_per_speaker, args.seed)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 2
    if errors:
        print(f"  {len(errors)} utterance(s) excluded by quality checks, e.g. {errors[0]}")

    threshold = settings.speaker_threshold if args.threshold is None else args.threshold
    version = f"{timestamp_version()}_{source.replace(':', '-')}"
    out_dir = artifacts_dir / "speaker_eval" / version
    report = evaluate(trials, threshold, out_dir, source)
    report["utterances_excluded"] = len(errors)
    report["registered"] = bool(args.register)
    write_json(out_dir / "metrics.json", report)

    print(f"\nSPEAKER VERIFICATION ({MfccStatsEmbedder.method}, BASELINE) on {source}")
    print(f"  {report['speakers']} speakers, {report['target_trials']} target / "
          f"{report['nontarget_trials']} impostor trials")
    print(f"  EER {report['eer']:.2%} at threshold {report['eer_threshold']:.3f}")
    print(f"  @ threshold {threshold:.3f}: FAR {report['far']:.2%}, FRR {report['frr']:.2%}")
    for group, m in report.get("by_group", {}).items():
        print(f"  {group}: EER {m['eer']:.2%} ({m['target_trials']} target / {m['nontarget_trials']} impostor)")
    if "spoof_accept_rate" in report:
        print(f"  spoof trials accepted by the speaker check alone: {report['spoof_accept_rate']:.2%} "
              f"@ {threshold:.3f}, {report['spoof_accept_rate_at_eer_threshold']:.2%} @ EER threshold "
              f"({report['spoof_trials']} trials)")
    print(f"Report: {out_dir}")

    keys = ("eer", "eer_threshold", "far", "frr", "threshold", "speakers", "target_trials", "nontarget_trials",
            "source")
    if not args.register:
        print("Not registered (no --register): the database and the settings were not modified.")
    elif args.apply_threshold:
        new_threshold = round(float(report["eer_threshold"]), 4)
        db.register_model(SPEAKER_THRESHOLD_NAME, version, f"speaker_eval/{version}",
                          config={"source": source, "seed": args.seed},
                          metrics={k: report[k] for k in keys} | {"threshold": new_threshold})
        settings.speaker_threshold = new_threshold
        db.save_settings(settings)
        print(f"speaker_threshold set to {new_threshold} (EER operating point on {source}); "
              "evaluate it on held-out data before it can be used.")
    else:
        db.register_model(SPEAKER_CALIBRATION_NAME, version, f"speaker_eval/{version}",
                          config={"source": source, "seed": args.seed},
                          metrics={k: report[k] for k in keys})
        print(f"Registered as a speaker-verification evaluation at threshold {threshold}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
