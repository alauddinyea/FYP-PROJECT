"""Tests for EER / FAR / FRR / classification metrics."""

from __future__ import annotations

import numpy as np
import pytest

from voice_auth.utils.metrics import classification_report, compute_eer, far_frr


def test_eer_perfect_separation():
    eer, threshold = compute_eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert eer == 0.0
    assert 0.2 < threshold <= 0.8


def test_eer_known_example():
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.3, 0.6, 0.2, 0.1, 0.05]
    eer, threshold = compute_eer(labels, scores)
    assert eer == pytest.approx(0.25)
    assert threshold == pytest.approx(0.6)
    assert far_frr(labels, scores, threshold) == (pytest.approx(0.25), pytest.approx(0.25))


def test_eer_random_scores_near_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 20000)
    eer, _ = compute_eer(labels, rng.random(20000))
    assert abs(eer - 0.5) < 0.02


def test_eer_requires_both_classes():
    with pytest.raises(ValueError):
        compute_eer([1, 1], [0.2, 0.3])


@pytest.mark.parametrize("labels, scores", [([0, 1], [0.1]), ([0, 2], [0.1, 0.2]), ([0, 1], [0.1, np.nan])])
def test_invalid_inputs(labels, scores):
    with pytest.raises(ValueError):
        far_frr(labels, scores, 0.5)


def test_classification_report_values():
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.6, 0.4, 0.7, 0.2, 0.1]
    r = classification_report(labels, scores, 0.5)
    # predicted: 1, 1, 0, 1, 0, 0
    assert r["confusion_matrix"] == [[2, 1], [1, 2]]
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["far"] == pytest.approx(1 / 3) and r["frr"] == pytest.approx(1 / 3)
    assert r["per_class"]["0"]["support"] == 3
    assert "eer" in r and 0.0 <= r["roc_auc"] <= 1.0


def test_classification_report_single_class_has_no_eer():
    r = classification_report([1, 1, 1], [0.9, 0.2, 0.7], 0.5)
    assert "eer" not in r
    assert r["frr"] == pytest.approx(1 / 3)
    assert np.isnan(r["far"])
