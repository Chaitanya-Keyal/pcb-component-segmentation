"""The plots the assignment asks for, with classes in the assignment palette."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.common.taxonomy import ABBREVS, COLORS_HEX


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_curves(thresholds, curves, chosen, path, title):
    """Macro P(t), R(t) and F1(t) from metrics.sweep, with the chosen threshold marked."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in (("p", "Precision"), ("r", "Recall"), ("f1", "F1")):
        ax.plot(thresholds, curves[f"{key}_macro"], label=label)
    ax.axvline(chosen, color="gray", linestyle="--", label=f"t* = {chosen:.2f}")
    ax.set(
        xlabel="confidence threshold t",
        ylabel="macro average",
        title=title,
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend()
    _save(fig, path)


def lines(x, series, chosen, path, title, xlabel="confidence threshold t"):
    """series: {label: values over x}, with the chosen x marked."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, values in series.items():
        ax.plot(x, values, label=label)
    ax.axvline(chosen, color="gray", linestyle="--", label=f"chosen: {chosen:.2f}")
    ax.set(xlabel=xlabel, title=title, xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    _save(fig, path)


def f1_by_iou(thresholds, curves, chosen, path, title, ious=(50, 60, 70, 95)):
    """Macro mask F1(t) at several IoU cutoffs (curves from metrics.sweep), t* marked."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for iou in ious:
        ax.plot(thresholds, curves[f"f1_macro_iou{iou}"], label=f"IoU >= {iou / 100:.2f}")
    ax.axvline(chosen, color="gray", linestyle="--", label=f"t* = {chosen:.2f}")
    ax.set(
        xlabel="confidence threshold t",
        ylabel="macro F1",
        title=title,
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.legend()
    _save(fig, path)


def pr_curve(recall, precision, path, title, xlabel="recall", ylabel="precision"):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=(0, 1), ylim=(0, 1.02))
    _save(fig, path)


def loss_curves(history, path, title):
    """history: {name: per-epoch values}, e.g. train_loss and val_loss."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, values in history.items():
        ax.plot(range(1, len(values) + 1), values, label=name)
    ax.set(xlabel="epoch", title=title)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    _save(fig, path)


def per_class(values, path, title):
    """values: {metric name: 25 per-class values}. One row of class-colored bars per metric."""
    fig, axes = plt.subplots(len(values), 1, figsize=(10, 2.2 * len(values)), squeeze=False)
    for ax, (name, v) in zip(axes[:, 0], values.items(), strict=True):
        ax.bar(ABBREVS, v, color=COLORS_HEX, edgecolor="black", linewidth=0.3)
        ax.set(ylabel=name, ylim=(0, 1.02))
        ax.tick_params(axis="x", labelsize=7)
    axes[0, 0].set_title(title)
    _save(fig, path)


def confusion(cm, path, title):
    """Row-normalised, so each row shows where a true class's crops ended up. Row labels
    carry each class's count, since a dark cell means little for a class with 3 crops."""
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ABBREVS)), ABBREVS, rotation=90, fontsize=7)
    ax.set_yticks(
        range(len(ABBREVS)),
        [f"{a} ({n})" for a, n in zip(ABBREVS, cm.sum(axis=1), strict=True)],
        fontsize=7,
    )
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, path)
