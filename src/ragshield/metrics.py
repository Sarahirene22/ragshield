"""Small metric helpers shared by experiments."""
from __future__ import annotations


def binary_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    """Confusion counts plus precision, recall, F1, false-positive rate, accuracy.
    A ratio with an empty denominator is reported as 0.0."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))

    def ratio(a, b):
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": ratio(2 * precision * recall, precision + recall),
        "fpr": ratio(fp, fp + tn),
        "accuracy": ratio(tp + tn, len(y_true)),
    }
