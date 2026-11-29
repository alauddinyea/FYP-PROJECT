"""Speaker-separated threshold calibration and validation (v1 and experimental S2).

Methodology (experimental; nothing is registered, applied or activated):

1. Embeddings: the application's quality gate + ``mfcc_stats_v1`` for every bona fide
   utterance of two ASVspoof 2019 LA partitions with disjoint speakers (the eval partition
   is refused). S2 vectors are derived from the same v1 vectors with a verified S2 package
   (``StandardizedMfccStatsEmbedder.from_base``), so both methods see identical data.
2. Trials (mirrors live enrollment): per speaker, a template from ``enroll_n`` random
   utterances (template = L2-normalized mean of the method's embeddings, as
   ``EnrollmentService``); every other utterance is a test; every template is scored against
   every test (same speaker = genuine, otherwise impostor). Several random draws.
3. Calibration (calibration speakers only): the threshold minimizing |FAR - FRR| over all
   observed scores (ties: lower FAR + FRR, then the lower threshold), where
   FAR = impostor score >= t and FRR = genuine score < t. Decision rule: accept if score >= t.
4. Validation (validation speakers only): the threshold is frozen; FAR, FRR, confusion counts
   and, for reference, the validation EER; 95% intervals from a bootstrap over claimed
   (template) speakers; per-speaker rates.

No database is opened. Outputs go to a NEW folder (never overwritten).

    python -m voice_auth.training.speaker_calibration --asvspoof-root PATH\\TO\\LA \\
        --s2-package artifacts\\speaker_s2\\<version> --out-dir NEW_FOLDER
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from voice_auth.models.speaker_verification import BackgroundStats, StandardizedMfccStatsEmbedder, l2_normalize
from voice_auth.utils.metrics import compute_eer

ALLOWED_PARTITIONS = ("dev", "train")


@dataclass(frozen=True)
class TrialSet:
    """Flattened all-templates x all-tests trials of one draw."""

    labels: np.ndarray    # 1 genuine, 0 impostor
    scores: np.ndarray
    claimed: np.ndarray   # template (claimed) speaker per trial
    tested: np.ndarray    # true speaker of the test utterance


def make_draw(by_speaker: dict[str, np.ndarray], enroll_n: int, seed: int):
    """Random enrollment split: (template speakers, template member rows, test rows, test speakers)."""
    rng = np.random.default_rng(seed)
    tspk, members, tests, test_spk = [], [], [], []
    for spk in sorted(by_speaker):
        e = by_speaker[spk]
        if len(e) < enroll_n + 1:
            continue
        order = rng.permutation(len(e))
        tspk.append(spk)
        members.append(e[order[:enroll_n]])
        tests.append(e[order[enroll_n:]])
        test_spk += [spk] * (len(e) - enroll_n)
    if len(tspk) < 2:
        raise ValueError("Need at least 2 speakers with enough utterances.")
    return tspk, members, np.concatenate(tests), np.array(test_spk)


def score_draw(draw, transform: Callable[[np.ndarray], np.ndarray]) -> TrialSet:
    """Score one draw with ``transform`` (v1 -> method embedding, row-wise)."""
    tspk, members, tests, test_spk = draw
    templates = np.stack([l2_normalize(np.mean([transform(r) for r in m], axis=0)) for m in members])
    x = np.stack([transform(r) for r in tests]).astype(np.float64)
    t = templates.astype(np.float64)
    s = (t / np.linalg.norm(t, axis=1, keepdims=True)) @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T
    claimed = np.repeat(np.array(tspk), len(test_spk))
    tested = np.tile(test_spk, len(tspk))
    return TrialSet((claimed == tested).astype(int), s.ravel(), claimed, tested)


def concat(sets: list[TrialSet]) -> TrialSet:
    return TrialSet(*(np.concatenate([getattr(s, f) for s in sets]) for f in ("labels", "scores", "claimed", "tested")))


def rates_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    g, i = scores[labels == 1], scores[labels == 0]
    if g.size == 0 or i.size == 0:
        raise ValueError("Need genuine and impostor trials.")
    tp, fn = int(np.sum(g >= threshold)), int(np.sum(g < threshold))
    fp, tn = int(np.sum(i >= threshold)), int(np.sum(i < threshold))
    return {"threshold": float(threshold), "far": fp / i.size, "frr": fn / g.size, "tp": tp, "fn": fn, "fp": fp,
            "tn": tn, "n_genuine": int(g.size), "n_impostor": int(i.size)}


def balanced_threshold(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Threshold minimizing |FAR - FRR| over observed scores (exact, O(n log n))."""
    g = np.sort(scores[labels == 1])
    i = np.sort(scores[labels == 0])
    cand = np.unique(scores)
    frr = np.searchsorted(g, cand, side="left") / g.size          # genuine < t
    far = 1.0 - np.searchsorted(i, cand, side="left") / i.size    # impostor >= t
    key = np.lexsort((cand, far + frr, np.abs(far - frr)))        # primary |FAR-FRR|, then total, then t
    best = key[0]
    out = rates_at(labels, scores, float(cand[best]))
    out["abs_far_minus_frr"] = float(abs(far[best] - frr[best]))
    return out


def eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    e, t = compute_eer(labels, scores)
    return float(e), float(t)


def speaker_bootstrap(ts: TrialSet, threshold: float, n: int = 2000, seed: int = 42,
                      other: TrialSet | None = None, other_threshold: float | None = None) -> dict[str, Any]:
    """95% intervals by resampling claimed speakers (with replacement). With ``other`` (same trials,
    another method) also the paired difference other - this for EER, FAR and FRR."""
    rng = np.random.default_rng(seed)
    speakers = np.unique(ts.claimed)
    index = {s: np.flatnonzero(ts.claimed == s) for s in speakers}
    keys = ["far", "frr", "eer"] + (["d_eer", "d_far", "d_frr"] if other is not None else [])
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n):
        idx = np.concatenate([index[s] for s in rng.choice(speakers, speakers.size, replace=True)])
        lab, sc = ts.labels[idx], ts.scores[idx]
        if lab.min() == lab.max():
            continue
        r = rates_at(lab, sc, threshold)
        e = eer(lab, sc)[0]
        vals["far"].append(r["far"])
        vals["frr"].append(r["frr"])
        vals["eer"].append(e)
        if other is not None:
            ro = rates_at(other.labels[idx], other.scores[idx], other_threshold)
            vals["d_eer"].append(eer(other.labels[idx], other.scores[idx])[0] - e)
            vals["d_far"].append(ro["far"] - r["far"])
            vals["d_frr"].append(ro["frr"] - r["frr"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()} | {
        "replicates": len(vals["far"]), "speakers": int(speakers.size)}


def per_speaker(ts: TrialSet, threshold: float) -> list[dict[str, Any]]:
    """FRR and FAR per claimed speaker, and how often each speaker's tests are accepted as someone else."""
    rows = []
    for s in np.unique(ts.claimed):
        m = ts.claimed == s
        g, i = ts.scores[m & (ts.labels == 1)], ts.scores[m & (ts.labels == 0)]
        as_imp = ts.scores[(ts.tested == s) & (ts.labels == 0)]
        rows.append({"speaker": str(s), "n_genuine": int(g.size), "frr": float(np.mean(g < threshold)),
                     "n_impostor_vs_template": int(i.size), "far_against_template": float(np.mean(i >= threshold)),
                     "far_as_impostor": float(np.mean(as_imp >= threshold))})
    return rows


# ------------------------------------------------------------------ CLI
def embed_partition(root: str, partition: str, settings, workers: int):
    from voice_auth.training.evaluate_speaker import asvspoof_utterances
    from voice_auth.training.feature_pipeline import iter_embeddings

    if partition not in ALLOWED_PARTITIONS:
        raise ValueError(f"Partition {partition!r} is not allowed (eval is reserved for final testing).")
    utt = asvspoof_utterances(root, partition)
    paths, speakers = [p for _, p in utt], [s for s, _ in utt]
    by: dict[str, list[np.ndarray]] = {}
    excluded = 0
    for index, vector, _err in iter_embeddings(paths, settings, workers):
        if vector is None:
            excluded += 1
        else:
            by.setdefault(speakers[index], []).append(vector)
    return {s: np.stack(v) for s, v in by.items()}, len(paths), excluded


def run(root: str, s2_package: Path, out_dir: Path, calibration: str = "dev", validation: str = "train",
        draws: int = 5, enroll_n: int = 3, n_boot: int = 2000, workers: int = 0, settings=None) -> dict[str, Any]:
    from voice_auth.training.evaluate_speaker import read_only_settings

    if calibration == validation or {calibration, validation} - set(ALLOWED_PARTITIONS):
        raise ValueError("Calibration and validation must be the two different partitions dev and train.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    settings = settings or read_only_settings()
    bg = BackgroundStats.load(s2_package, settings)  # verified (SHA-256, settings, not eval-fitted)
    s2 =StandardizedMfccStatsEmbedder(settings, bg)
    methods = {"v1": lambda r: r, "S2": s2.from_base}
    emb = {}
    info: dict[str, Any] = {"settings": {k: getattr(settings, k) for k in ("sample_rate", "n_mfcc", "n_mels", "n_fft",
                                                                          "win_length", "hop_length", "vad_top_db",
                                                                          "min_speech_seconds", "speaker_threshold")},
                            "s2_method": s2.method, "s2_source": bg.source, "enroll_n": enroll_n, "draws": draws,
                            "bootstrap": n_boot, "partitions": {"calibration": calibration, "validation": validation}}
    for part in (calibration, validation):
        emb[part], total, excluded = embed_partition(root, part, settings, workers)
        info[f"{part}_utterances"] = {"total": total, "usable": int(sum(len(v) for v in emb[part].values())),
                                      "excluded_quality": excluded, "speakers": len(emb[part])}
    cal_spk, val_spk = set(emb[calibration]), set(emb[validation])
    fit_spk = set(json.loads((Path(s2_package) / "config.json").read_text(encoding="utf-8"))["speakers"])
    info["checks"] = {"calibration_validation_speakers_disjoint": not (cal_spk & val_spk),
                      "s2_fit_speakers_disjoint_from_validation": not (fit_spk & val_spk),
                      "s2_fit_speakers_within_calibration": fit_spk <= cal_spk}
    if not all(info["checks"].values()):
        raise ValueError(f"Speaker separation check failed: {info['checks']}")

    cal_draws = [make_draw(emb[calibration], enroll_n, 100 + d) for d in range(draws)]
    val_draws = [make_draw(emb[validation], enroll_n, d) for d in range(draws)]
    res: dict[str, Any] = {}
    for name, fn in methods.items():
        cal = concat([score_draw(d, fn) for d in cal_draws])
        chosen = balanced_threshold(cal.labels, cal.scores)        # calibration speakers only
        ce, cet = eer(cal.labels, cal.scores)
        frozen = chosen["threshold"]                               # FROZEN before validation
        val = concat([score_draw(d, fn) for d in val_draws])
        v = rates_at(val.labels, val.scores, frozen)
        ve, vet = eer(val.labels, val.scores)
        per_draw = [rates_at(s.labels, s.scores, frozen) | {"eer": eer(s.labels, s.scores)[0]}
                    for s in (score_draw(d, fn) for d in val_draws)]
        res[name] = {"calibration": chosen | {"eer": ce, "eer_threshold": cet},
                     "validation": v | {"eer": ve, "eer_threshold_reference_only": vet},
                     "validation_per_draw": per_draw, "per_speaker": per_speaker(val, frozen), "_val": val,
                     "_frozen": frozen}
        if name == "v1":
            res[name]["validation_at_configured_0.8"] = rates_at(val.labels, val.scores, settings.speaker_threshold)
            res[name]["calibration_at_configured_0.8"] = rates_at(cal.labels, cal.scores, settings.speaker_threshold)
    res["v1"]["bootstrap"] = speaker_bootstrap(res["v1"]["_val"], res["v1"]["_frozen"], n_boot)
    res["S2"]["bootstrap"] = speaker_bootstrap(res["v1"]["_val"], res["v1"]["_frozen"], n_boot, other=res["S2"]["_val"],
                                               other_threshold=res["S2"]["_frozen"])
    res["S2"]["bootstrap_own"] = speaker_bootstrap(res["S2"]["_val"], res["S2"]["_frozen"], n_boot)
    for name in methods:
        res[name].pop("_val")
        res[name].pop("_frozen")
    info["seconds"] = round(time.time() - t0, 1)
    out = {"info": info, "results": res}
    (out_dir / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    _write_csvs(out_dir, out)
    return out


def _write_csvs(out_dir: Path, out: dict[str, Any]) -> None:
    res = out["results"]
    cols = ["method", "threshold", "far", "frr", "eer", "eer_threshold", "abs_far_minus_frr", "tp", "fn", "fp", "tn",
            "n_genuine", "n_impostor"]
    with (out_dir / "CALIBRATION_RESULTS.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["partition", "selection"] + cols, extrasaction="ignore")
        w.writeheader()
        for m in ("v1", "S2"):
            w.writerow({"partition": out["info"]["partitions"]["calibration"], "selection": "balanced |FAR-FRR|",
                        "method": m, **res[m]["calibration"]})
        w.writerow({"partition": out["info"]["partitions"]["calibration"], "selection": "configured (reference)",
                    "method": "v1", **res["v1"]["calibration_at_configured_0.8"]})
    vcols = ["method", "operating_point", "threshold", "far", "far_ci_low", "far_ci_high", "frr", "frr_ci_low",
             "frr_ci_high", "eer", "eer_ci_low", "eer_ci_high", "tp", "fn", "fp", "tn", "n_genuine", "n_impostor"]
    with (out_dir / "VALIDATION_RESULTS.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["partition"] + vcols, extrasaction="ignore")
        w.writeheader()
        for m, boot in (("v1", res["v1"]["bootstrap"]), ("S2", res["S2"]["bootstrap_own"])):
            v = res[m]["validation"]
            w.writerow({"partition": out["info"]["partitions"]["validation"], "method": m,
                        "operating_point": "frozen calibration threshold", **v,
                        "far_ci_low": boot["far"][0], "far_ci_high": boot["far"][1], "frr_ci_low": boot["frr"][0],
                        "frr_ci_high": boot["frr"][1], "eer_ci_low": boot["eer"][0], "eer_ci_high": boot["eer"][1]})
        w.writerow({"partition": out["info"]["partitions"]["validation"], "method": "v1",
                    "operating_point": "configured 0.8 (reference)", **res["v1"]["validation_at_configured_0.8"],
                    "eer": res["v1"]["validation"]["eer"]})
    with (out_dir / "V1_VS_S2_COMPARISON.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric (validation speakers, frozen thresholds)", "v1", "S2", "S2_minus_v1",
                    "diff_ci_low", "diff_ci_high"])
        b = res["S2"]["bootstrap"]
        for key, ci in (("eer", "d_eer"), ("far", "d_far"), ("frr", "d_frr")):
            a, s = res["v1"]["validation"][key], res["S2"]["validation"][key]
            w.writerow([key.upper(), a, s, s - a, b[ci][0], b[ci][1]])
        for key in ("threshold", "tp", "fn", "fp", "tn"):
            w.writerow([key, res["v1"]["validation"][key], res["S2"]["validation"][key], "", "", ""])
        w.writerow(["calibration EER", res["v1"]["calibration"]["eer"], res["S2"]["calibration"]["eer"],
                    res["S2"]["calibration"]["eer"] - res["v1"]["calibration"]["eer"], "", ""])
    with (out_dir / "PER_SPEAKER_VALIDATION.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "speaker", "n_genuine", "frr", "n_impostor_vs_template", "far_against_template",
                    "far_as_impostor"])
        for m in ("v1", "S2"):
            for r in res[m]["per_speaker"]:
                w.writerow([m, *r.values()])


def main(argv: list[str] | None = None) -> int:
    from voice_auth.training.common import default_workers

    p = argparse.ArgumentParser(description="Speaker-separated calibration/validation of v1 and S2 (experimental)")
    p.add_argument("--asvspoof-root", required=True)
    p.add_argument("--s2-package", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="NEW folder (must not exist)")
    p.add_argument("--calibration", default="dev")
    p.add_argument("--validation", default="train")
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args(argv)
    try:
        out = run(a.asvspoof_root, a.s2_package, a.out_dir, a.calibration, a.validation, a.draws, n_boot=a.bootstrap,
                  workers=a.workers)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}")
        return 2
    for m in ("v1", "S2"):
        c, v = out["results"][m]["calibration"], out["results"][m]["validation"]
        print(f"{m}: threshold {c['threshold']:.4f} (cal FAR {c['far']:.4f} FRR {c['frr']:.4f} EER {c['eer']:.4f}) -> "
              f"validation FAR {v['far']:.4f} FRR {v['frr']:.4f} EER {v['eer']:.4f}")
    print(f"Written to {a.out_dir} ({out['info']['seconds']} s). Nothing registered or activated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
