"""Matplotlib figures for training and evaluation reports (saved as PNG)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; the GUI embeds figures separately
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_history(history_csv: Path, out_file: Path) -> Path:
    history = pd.read_csv(history_csv)
    metrics = [m for m in ("loss", "auc", "accuracy") if m in history]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 3.5))
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        ax.plot(history["epoch"] + 1, history[metric], marker="o", label="train")
        if f"val_{metric}" in history:
            ax.plot(history["epoch"] + 1, history[f"val_{metric}"], marker="o", label="validation (dev)")
        ax.set_xlabel("epoch")
        ax.set_title(metric)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
    return out_file


def plot_confusion_matrix(matrix: Sequence[Sequence[int]], class_names: Sequence[str], title: str,
                          out_file: Path) -> Path:
    cm = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value}", ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
    return out_file


def plot_score_distribution(labels: np.ndarray, scores: np.ndarray, threshold: float,
                            class_names: tuple[str, str], title: str, out_file: Path) -> Path:
    labels, scores = np.asarray(labels), np.asarray(scores)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(scores.min(), scores.max(), 50) if scores.max() > scores.min() else 10
    for value, name in ((0, class_names[0]), (1, class_names[1])):
        ax.hist(scores[labels == value], bins=bins, alpha=0.6, density=True, label=name)
    ax.axvline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.3f}")
    ax.set_xlabel("score")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)
    return out_file
