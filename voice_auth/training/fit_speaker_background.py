"""Fit the EXPERIMENTAL S2 speaker background statistics (per-dimension mean / std).

S2 (research strategy, ``research/sv_sprint_20261123``) standardizes the
``mfcc_stats_v1`` embedding with statistics fitted on calibration speakers only.
This script computes v1 embeddings of the bona fide utterances of one ASVspoof
2019 LA partition (dev by default; the eval partition is refused), with the
application's quality gate, and writes a NEW versioned package::

    <artifacts>/speaker_s2/<version>/background.npz   (mu, sd)
    <artifacts>/speaker_s2/<version>/config.json      (kind, method, source, speakers, settings, SHA-256)

Nothing else is changed: no database is opened for writing, no setting or
threshold changes, nothing is registered or activated (the application keeps
using mfcc_stats_v1). An existing package folder is never overwritten.

    python -m voice_auth.training.fit_speaker_background --asvspoof-root PATH\\TO\\LA [--partition dev]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from voice_auth.config.settings import default_artifacts_dir
from voice_auth.models.speaker_verification import S2_DIR, write_background
from voice_auth.training import asvspoof
from voice_auth.training.common import default_workers, timestamp_version
from voice_auth.training.evaluate_speaker import EVAL_REFUSED, asvspoof_utterances, read_only_settings
from voice_auth.training.feature_pipeline import iter_embeddings

ALLOWED = ("dev", "train")


def fit(root: str, partition: str, out_root: Path, workers: int, version: str | None = None):
    if partition not in ALLOWED:
        raise asvspoof.DatasetError(EVAL_REFUSED if partition == "eval" else f"Use one of {ALLOWED}.")
    settings = read_only_settings()
    utterances = asvspoof_utterances(root, partition)
    paths = [p for _, p in utterances]
    speakers = [s for s, _ in utterances]
    emb, used_speakers, errors = [], set(), []
    for index, vector, error in iter_embeddings(paths, settings, workers):
        if vector is None:
            errors.append(error)
        else:
            emb.append(vector)
            used_speakers.add(speakers[index])
    from voice_auth.models.speaker_verification import fit_background

    mu, sd = fit_background(np.stack(emb))
    source = f"asvspoof2019_la_{partition}_bonafide"
    version = version or f"{timestamp_version()}_{source}"
    pkg = write_background(Path(out_root) / S2_DIR / version, mu, sd, source=source,
                           speakers=sorted(used_speakers), n_utterances=len(emb), settings=settings,
                           extra={"utterances_excluded": len(errors), "utterances_total": len(paths)})
    return pkg, len(errors)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit S2 speaker background statistics (experimental; not activated)")
    p.add_argument("--asvspoof-root", required=True, help="ASVspoof 2019 'LA' folder")
    p.add_argument("--partition", default="dev", help="dev (default) or train; eval is refused")
    p.add_argument("--artifacts-dir", type=Path, default=None, help="default: the application's artifacts folder")
    p.add_argument("--workers", type=int, default=default_workers())
    args = p.parse_args(argv)
    try:
        pkg, excluded = fit(args.asvspoof_root, args.partition, args.artifacts_dir or default_artifacts_dir(),
                            args.workers)
    except (asvspoof.DatasetError, ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 2
    print(f"S2 background {pkg.version}: {pkg.n_utterances} utterances from {pkg.n_speakers} speakers "
          f"({excluded} excluded by the quality check). Not activated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
