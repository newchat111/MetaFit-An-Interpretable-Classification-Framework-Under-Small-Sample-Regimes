"""Save MetaFit experiment records and plot them without rerunning training."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Macro precision",
    "recall": "Macro recall",
    "f1": "Macro-F1",
    "roc_auc": "ROC-AUC",
}


def _json_values(value):
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_values(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, data):
    """Write readable, standard JSON, representing undefined numbers as null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_json_values(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_config(output_dir, config):
    """Save settings without API credentials, including nested client options."""
    secret_keys = {
        "api_key", "authorization", "password", "access_token", "x-api-key",
        "token", "hf_token", "secret_key",
    }

    def without_credentials(value):
        if isinstance(value, dict):
            return {
                key: without_credentials(item)
                for key, item in value.items() if str(key).lower() not in secret_keys
            }
        if isinstance(value, list):
            return [without_credentials(item) for item in value]
        return value

    save_json(Path(output_dir) / "config.json", without_credentials(config))


def candidate_record(candidate):
    """Convert a fitted Candidate into a plain dictionary for logging."""
    return {
        "update": candidate.update,
        "candidate_index": candidate.candidate_index,
        "proposal": candidate.tree.proposal_json,
        "fitted_model": candidate.tree.model_json,
        "metrics": candidate.metrics,
        "full_train_metrics": candidate.full_train_metrics,
        "bootstrap_mean": candidate.bootstrap_mean,
        "bootstrap_std": candidate.bootstrap_std,
        "bootstrap_valid_trials": candidate.bootstrap_valid_trials,
    }


def save_training_log(output_dir, history, candidates):
    """Save prompts, attempts, feedback, and every successfully fitted proposal."""
    records = []
    for entry in history:
        selected = entry["candidate"]
        records.append({
            **{key: value for key, value in entry.items() if key != "candidate"},
            "selected_candidate_index": selected.candidate_index,
            "metrics": selected.metrics,
            "full_train_metrics": selected.full_train_metrics,
            "candidates": [
                candidate_record(candidate) for candidate in candidates
                if candidate.update == entry["update"]
            ],
        })
    save_json(Path(output_dir) / "training_log.json", records)


def save_final_result(output_dir, result):
    """Write one final MetaFit record; retain the original result field names."""
    path = Path(output_dir) / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_values(result), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def tree_statistics(tree):
    """Count splits and leaves; root depth is zero."""
    features = set()

    def visit(node, depth):
        if "value" in node:
            return 0, 1, depth
        features.add(node["feature"])
        left = visit(node["left"], depth + 1)
        right = visit(node["right"], depth + 1)
        return 1 + left[0] + right[0], left[1] + right[1], max(left[2], right[2])

    splits, leaves, depth = visit(tree.model_json["tree"], 0)
    return {
        "splits": splits, "leaves": leaves, "maximum_depth": depth,
        "number_of_features": len(features), "features": sorted(features),
    }


def _save_figure(fig, output_dir, name):
    ax = fig.axes[0]
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linewidth=0.7)
    fig.tight_layout()
    for extension in ["png", "svg"]:
        fig.savefig(Path(output_dir) / f"{name}.{extension}", dpi=300)


def plot_training_progress(output_dir, metric="f1"):
    """Plot actual full-training and validation scores at each update."""
    from matplotlib.figure import Figure

    output_dir = Path(output_dir)
    history = json.loads((output_dir / "training_log.json").read_text(encoding="utf-8"))
    updates = [entry["update"] for entry in history]
    fig = Figure(figsize=(6, 3.6))
    ax = fig.subplots()
    for label, values, color in [
        ("Training", [entry["full_train_metrics"][metric] for entry in history], "#285f87"),
        ("Validation", [entry["metrics"]["val"][metric] for entry in history], "#b9783e"),
    ]:
        scores = [np.nan if value is None else value for value in values]
        ax.plot(updates, scores, marker="o", markersize=4, label=label, color=color,
                linestyle="--" if label == "Validation" else "-")
    ax.set_xlabel("Update")
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_xticks(updates)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    _save_figure(fig, output_dir, "training_progress")


def plot_test_performance(output_dir):
    """Plot the selected tree's test metrics; unavailable scores stay missing."""
    from matplotlib.figure import Figure

    output_dir = Path(output_dir)
    result = json.loads((output_dir / "results.jsonl").read_text(encoding="utf-8"))
    values = [result["llm_performance"][metric] for metric in METRIC_LABELS]
    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    positions = np.arange(len(values))
    ax.bar(positions, [np.nan if value is None else value for value in values], color="#285f87", width=0.6)
    for position, value in zip(positions, values):
        ax.text(position, 0.02 if value is None else value + 0.02,
                "N/A" if value is None else f"{value:.3f}", ha="center", va="bottom")
    ax.set_xticks(positions, list(METRIC_LABELS.values()))
    ax.set_ylabel("Test score")
    ax.set_ylim(0, 1.12)
    _save_figure(fig, output_dir, "test_performance")


def save_summary(output_dir, results=None):
    """Save dataset scores and their equally weighted mean; draw dataset macro-F1."""
    from matplotlib.figure import Figure

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if results is None:
        results = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(output_dir.glob("*/results.jsonl"))
        ]
    rows = [{"dataset_id": result["dataset_id"], **result["llm_performance"]} for result in results]
    frame = pd.DataFrame(rows)
    means = frame[list(METRIC_LABELS)].mean()
    summary = pd.concat([frame, pd.DataFrame([{"dataset_id": "Overall", **means.to_dict()}])], ignore_index=True)
    summary.to_csv(output_dir / "summary.csv", index=False)

    fig = Figure(figsize=(max(6, len(rows) * 0.8), 3.8))
    ax = fig.subplots()
    positions = np.arange(len(frame))
    ax.bar(positions, frame["f1"], color="#285f87", width=0.6)
    for position, value in zip(positions, frame["f1"]):
        ax.text(position, value + 0.02, f"{value:.3f}", ha="center", va="bottom")
    ax.set_xticks(positions, frame["dataset_id"].astype(str), rotation=30, ha="right")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, 1.12)
    _save_figure(fig, output_dir, "dataset_test_performance")
    return summary
