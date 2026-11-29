"""Evaluation metrics for anti-spoofing and speaker verification.

Score conventions used throughout the project:

* Anti-spoofing: score = P(bona fide); label 1 = bona fide, 0 = spoof.
  "Positive" class for precision/recall/F1 is **bona fide** (the class that
  is granted access). Per-class figures are also reported.
* Speaker verification: score = cosine similarity; label 1 = target
  (same speaker), 0 = non-target (impostor).

In both cases higher scores mean "accept", and a sample is accepted when
``score >= threshold``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve


def _as_arrays(labels: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=int).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"labels and scores differ in length ({y.size} vs {s.size}).")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("labels must be 0/1.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN/Inf.")
    return y, s


def compute_eer(labels: Any, scores: Any) -> tuple[float, float]:
    """Equal Error Rate and the threshold at which it occurs.

    Uses the ROC curve: FAR = false-positive rate (negatives accepted),
    FRR = 1 - TPR (positives rejected). The EER is the mean of FAR and FRR at
    the operating point where they are closest. Requires both classes.
    """
    y, s = _as_arrays(labels, scores)
    if y.min() == y.max():
        raise ValueError("EER needs both positive and negative samples.")
    far, tpr, thresholds = roc_curve(y, s, pos_label=1, drop_intermediate=False)
    frr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(frr - far)))
    eer = float((far[idx] + frr[idx]) / 2.0)
    threshold = float(thresholds[idx])
    if not np.isfinite(threshold):  # roc_curve's first threshold is +inf
        threshold = float(s.max())
    return eer, threshold


def far_frr(labels: Any, scores: Any, threshold: float) -> tuple[float, float]:
    """False Acceptance Rate and False Rejection Rate at ``threshold``."""
    y, s = _as_arrays(labels, scores)
    accepted = s >= threshold
    negatives, positives = y == 0, y == 1
    far = float(accepted[negatives].mean()) if negatives.any() else float("nan")
    frr = float((~accepted[positives]).mean()) if positives.any() else float("nan")
    return far, frr


def classification_report(labels: Any, scores: Any, threshold: float) -> dict[str, Any]:
    """Accuracy, precision, recall, F1, confusion matrix, FAR/FRR at a threshold.

    ``confusion_matrix`` rows are true classes and columns predicted classes,
    in the order [0 (spoof / non-target), 1 (bona fide / target)].
    """
    y, s = _as_arrays(labels, scores)
    pred = (s >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    far, frr = far_frr(y, s, threshold)
    report: dict[str, Any] = {
        "threshold": float(threshold),
        "n": int(y.size),
        "accuracy": float(np.mean(pred == y)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "per_class": {
            str(c): {"precision": float(precision[c]), "recall": float(recall[c]),
                     "f1": float(f1[c]), "support": int(support[c])}
            for c in (0, 1)
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "far": far,
        "frr": frr,
    }
    if y.min() != y.max():
        eer, eer_threshold = compute_eer(y, s)
        report.update({"eer": eer, "eer_threshold": eer_threshold, "roc_auc": float(roc_auc_score(y, s))})
    return report
