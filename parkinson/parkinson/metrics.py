"""Threshold metrics and per-speaker probability pooling."""
from collections import OrderedDict

import numpy as np


def confusion_counts(labels, preds) -> dict:
    labels, preds = np.asarray(labels), np.asarray(preds)
    return {
        "tp": int(((preds == 1) & (labels == 1)).sum()),
        "tn": int(((preds == 0) & (labels == 0)).sum()),
        "fp": int(((preds == 1) & (labels == 0)).sum()),
        "fn": int(((preds == 0) & (labels == 1)).sum()),
    }


def _div(a, b):
    return a / b if b > 0 else 0.0


def metrics_from_counts(tp, tn, fp, fn) -> dict:
    """Every threshold metric derivable from a confusion matrix."""
    n = tp + tn + fp + fn
    recall = _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    precision = _div(tp, tp + fp)
    return {
        "n": int(n),
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "f1": _div(2 * precision * recall, precision + recall),
        # rows = true HC/PD, cols = predicted HC/PD
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def speaker_level(labels, probs, speaker_ids) -> tuple:
    """Average P(PD) per speaker. Returns (labels, probs, speaker_ids) with
    one entry per speaker, in first-appearance order."""
    agg = OrderedDict()
    for y, p, s in zip(labels, probs, speaker_ids):
        entry = agg.setdefault(s, {"label": int(y), "probs": []})
        if entry["label"] != int(y):
            raise ValueError(f"speaker {s} has recordings with different labels")
        entry["probs"].append(float(p))
    spk = list(agg)
    return (
        np.asarray([agg[s]["label"] for s in spk]),
        np.asarray([np.mean(agg[s]["probs"]) for s in spk]),
        spk,
    )
