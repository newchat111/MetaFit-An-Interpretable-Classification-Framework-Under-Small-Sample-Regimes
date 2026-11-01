"""Classification metrics and readable performance summaries."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_fscore_support,
)


def evaluate(tree, data, output_col):
    """Return classification metrics, using macro precision, recall, and F1."""
    y_true = data[output_col].to_numpy()
    y_pred = tree.predict(data).astype(y_true.dtype)
    kwargs = {"average": "macro", "zero_division": 0}
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kwargs)),
        "recall": float(recall_score(y_true, y_pred, **kwargs)),
        "f1": float(f1_score(y_true, y_pred, **kwargs)),
    }
    probabilities = tree.predict_proba(data)
    try:
        if probabilities.shape[1] == 2:
            auc = roc_auc_score(y_true, probabilities[:, 1])
        else:
            auc = roc_auc_score(
                y_true, probabilities, multi_class="ovr", average="macro", labels=tree.classes_
            )
        metrics["roc_auc"] = float(auc) if np.isfinite(auc) else None
    except ValueError:
        metrics["roc_auc"] = None
    return metrics


def format_metrics(metrics):
    """Format metric values to four decimal places."""
    return ", ".join(
        f"{key}: {value:.4f}" if value is not None else f"{key}: None"
        for key, value in metrics.items()
    )


def evaluate_per_class(tree, data, output_col):
    """Report each class separately, in the tree's class order."""
    actual = data[output_col].to_numpy()
    predicted = tree.predict(data).astype(actual.dtype)
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=tree.classes_, zero_division=0,
    )
    return [
        {"class": label, "precision": float(p), "recall": float(r),
         "f1": float(f), "support": int(n)}
        for label, p, r, f, n in zip(tree.classes_, precision, recall, f1, support)
    ]


def performance_text(metrics):
    """Format nested training and validation metrics."""
    return f"train: {format_metrics(metrics['train'])} | val: {format_metrics(metrics['val'])}"
