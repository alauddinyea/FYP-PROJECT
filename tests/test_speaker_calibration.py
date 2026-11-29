"""Speaker-separated calibration / validation methodology (synthetic data and temporary folders only)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from tests.test_speaker_s2 import make_background
from voice_auth.config.settings import Settings
from voice_auth.models.speaker_verification import l2_normalize
from voice_auth.training import speaker_calibration as sc


def test_rates_at_uses_score_ge_threshold_and_counts():
    labels = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.5, 0.2, 0.6, 0.5, 0.1, 0.0])
    r = sc.rates_at(labels, scores, 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 1, 2, 2)
    assert r["far"] == pytest.approx(2 / 4) and r["frr"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        sc.rates_at(np.ones(3, int), np.ones(3), 0.5)


def test_balanced_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    labels = np.r_[np.ones(300, int), np.zeros(2000, int)]
    scores = np.r_[rng.normal(1.0, 1.0, 300), rng.normal(-0.5, 1.0, 2000)]
    best = sc.balanced_threshold(labels, scores)
    brute = min(((abs(r["far"] - r["frr"]), r["far"] + r["frr"], t) for t in np.unique(scores)
                 for r in [sc.rates_at(labels, scores, t)]))
    assert best["threshold"] == brute[2] and best["abs_far_minus_frr"] == pytest.approx(brute[0])
    eer, _ = sc.eer(labels, scores)
    assert abs((best["far"] + best["frr"]) / 2 - eer) < 0.01  # the balanced point is the EER point


def test_make_draw_excludes_enrollment_from_tests_and_is_seeded():
    by = {"a": np.arange(10.0).reshape(5, 2), "b": np.arange(10.0, 20.0).reshape(5, 2), "c": np.zeros((3, 2))}
    spk, members, tests, test_spk = sc.make_draw(by, 3, seed=7)
    assert spk == ["a", "b"]  # "c" has too few utterances
    for s, m in zip(spk, members):
        own_tests = tests[test_spk == s]
        assert len(m) == 3 and len(own_tests) == 2
        assert not {tuple(r) for r in m} & {tuple(r) for r in own_tests}
    again = sc.make_draw(by, 3, seed=7)
    assert np.array_equal(again[2], tests)
    with pytest.raises(ValueError):
        sc.make_draw({"a": by["a"]}, 3, seed=0)


def test_score_draw_is_cosine_to_the_mean_template():
    rng = np.random.default_rng(2)
    by = {s: np.stack([l2_normalize(v) for v in rng.normal(size=(6, 4))]) for s in "abc"}
    draw = sc.make_draw(by, 3, seed=0)
    ts = sc.score_draw(draw, lambda r: r)
    spk, members, tests, test_spk = draw
    t0 = l2_normalize(np.mean(members[0], axis=0))
    expected = [float(np.dot(t0, x) / np.linalg.norm(x)) for x in tests]
    assert np.allclose(ts.scores[: len(tests)], expected)
    assert ts.labels.sum() == len(tests)  # each test is genuine for exactly one template
    assert np.array_equal(ts.labels, (ts.claimed == ts.tested).astype(int))


def test_bootstrap_intervals_and_paired_difference():
    rng = np.random.default_rng(3)
    by = {s: rng.normal(i, 1.0, size=(8, 5)) for i, s in enumerate("abcdef")}
    ts = sc.concat([sc.score_draw(sc.make_draw(by, 3, seed=d), lambda r: r) for d in range(2)])
    t = sc.balanced_threshold(ts.labels, ts.scores)["threshold"]
    b = sc.speaker_bootstrap(ts, t, n=200, other=ts, other_threshold=t)
    r = sc.rates_at(ts.labels, ts.scores, t)
    assert b["far"][0] <= r["far"] <= b["far"][1] and b["frr"][0] <= r["frr"] <= b["frr"][1]
    assert b["d_eer"] == [0.0, 0.0] and b["speakers"] == 6 and b["replicates"] > 150
    rows = sc.per_speaker(ts, t)
    assert {x["speaker"] for x in rows} == set("abcdef") and all(0 <= x["frr"] <= 1 for x in rows)


def test_run_refuses_eval_or_same_partitions_without_creating_anything(tmp_path):
    for cal, val in (("dev", "eval"), ("eval", "train"), ("dev", "dev")):
        with pytest.raises(ValueError):
            sc.run("unused", tmp_path / "pkg", tmp_path / "out", cal, val)
    assert not (tmp_path / "out").exists()


def _synthetic_partitions(settings, monkeypatch, overlap=False):
    rng = np.random.default_rng(5)

    def speaker(center):
        return np.stack([l2_normalize(center + rng.normal(0, 0.05, 38)) for _ in range(8)])

    centers = {s: rng.normal(0, 1, 38) for s in "CDEFGHIJ"}
    parts = {"dev": {s: speaker(centers[s]) for s in "CDEF"},
             "train": {s: speaker(centers[s]) for s in ("CHIJ" if overlap else "GHIJ")}}
    monkeypatch.setattr(sc, "embed_partition", lambda root, part, st, w: (parts[part], 40, 8))


def test_run_end_to_end_freezes_the_calibration_threshold(tmp_path, monkeypatch):
    settings = Settings()
    bg = make_background(tmp_path / "art", settings)  # fitted on synthetic speakers C, D, E
    _synthetic_partitions(settings, monkeypatch)
    out = sc.run("unused", tmp_path / "art" / "speaker_s2" / bg.version, tmp_path / "out", draws=2, n_boot=100,
                 settings=settings)
    for m in ("v1", "S2"):
        r = out["results"][m]
        assert r["validation"]["threshold"] == r["calibration"]["threshold"]  # frozen, not re-tuned
        assert r["validation"]["n_genuine"] > 0 and r["validation"]["n_impostor"] > 0
    assert all(out["info"]["checks"].values())
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"results.json", "CALIBRATION_RESULTS.csv", "VALIDATION_RESULTS.csv", "V1_VS_S2_COMPARISON.csv",
            "PER_SPEAKER_VALIDATION.csv"} <= names
    rows = list(csv.DictReader((tmp_path / "out" / "VALIDATION_RESULTS.csv").open()))
    assert {r["method"] for r in rows} == {"v1", "S2"}
    json.loads((tmp_path / "out" / "results.json").read_text())
    with pytest.raises(FileExistsError):  # never overwrites
        sc.run("unused", tmp_path / "art" / "speaker_s2" / bg.version, tmp_path / "out", settings=settings)


def test_run_refuses_overlapping_speakers(tmp_path, monkeypatch):
    settings = Settings()
    bg = make_background(tmp_path / "art", settings)
    _synthetic_partitions(settings, monkeypatch, overlap=True)  # speaker C in both partitions
    with pytest.raises(ValueError, match="separation"):
        sc.run("unused", tmp_path / "art" / "speaker_s2" / bg.version, tmp_path / "out", draws=1, n_boot=10,
               settings=settings)


def test_cli_reports_errors(tmp_path, capsys):
    assert sc.main(["--asvspoof-root", "x", "--s2-package", str(tmp_path), "--out-dir", str(tmp_path / "o"),
                    "--validation", "eval"]) == 2
    assert "Error" in capsys.readouterr().out
