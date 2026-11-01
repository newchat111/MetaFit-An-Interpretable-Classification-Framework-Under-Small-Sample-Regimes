"""Response parsing, sampling, and feedback helpers for the MetaFit trainer."""

from collections import Counter
import json
from typing import Any

import numpy as np


def parse_candidates(response: str) -> list[dict[str, Any]]:
    """Read candidate objects from JSON, accepting code fences and surrounding text.

    Accept a single model, a list of models, or a {"candidates": [...]} wrapper.
    Non-object list items are skipped; a response with no model objects fails.
    """
    if not isinstance(response, str) or not response.strip():
        raise ValueError("The LLM response is empty or is not text.")

    decoder = json.JSONDecoder()
    for position, character in enumerate(response):
        if character not in "{[":
            continue
        try:
            payload, _ = decoder.raw_decode(response[position:])
            break
        except json.JSONDecodeError:
            continue
    else:
        raise ValueError("The LLM response does not contain a valid JSON object or list.")

    if isinstance(payload, dict):
        proposals = payload["candidates"] if "candidates" in payload else [payload]
    else:
        proposals = payload
    if not isinstance(proposals, list):
        raise ValueError('The "candidates" field must contain a list of model objects.')
    candidates = [proposal for proposal in proposals if isinstance(proposal, dict)]
    if not candidates:
        raise ValueError("The LLM response contains no candidate model objects.")
    return candidates


def create_bootstrap_train_batches(train_df, batch_size, update_n, random_state, output_col, stratify):
    """Sample batches with replacement, optionally balancing label counts."""
    train = train_df.reset_index(drop=True)
    rng = np.random.default_rng(random_state)
    labels = train[output_col].unique().tolist()
    rows = {label: train.index[train[output_col] == label].to_numpy() for label in labels}
    batches = []
    for update in range(update_n):
        if stratify:
            indices = []
            for position in range(batch_size):
                label = labels[(update * batch_size + position) % len(labels)]
                label_rows = rows[label]
                indices.append(label_rows[rng.integers(len(label_rows))])
        else:
            indices = rng.integers(0, len(train), size=batch_size)
        batches.append(train.iloc[indices].reset_index(drop=True))
    return batches


def get_sample_feedback(tree, data, output_col, max_samples):
    """Describe up to max_samples confident errors, including tree paths."""
    y_true = data[output_col].to_numpy()
    y_pred = tree.predict(data).astype(y_true.dtype)
    probabilities = tree.predict_proba(data)
    confidence = probabilities.max(axis=1)
    wrong = np.flatnonzero(y_true != y_pred)

    def decision_path(index):
        node, parts = tree.model_json["tree"], []
        row = data.iloc[index]
        while "value" not in node:
            feature, threshold = node["feature"], float(node["threshold"])
            value = float(row[feature])
            go_left = value <= threshold
            parts.append(f"{feature} {'<=' if go_left else '>'} {threshold:.6g} (value={value:.6g})")
            node = node["left" if go_left else "right"]
        leaf = ", ".join(
            f"P({label})={probability:.4f}"
            for label, probability in zip(tree.classes_, probabilities[index])
        )
        return " -> ".join([*parts, f"leaf {leaf}"])

    selected = sorted(wrong, key=lambda index: confidence[index], reverse=True)[:max_samples]
    if not selected:
        return ""

    lines = [
        "\nTraining set prediction feedback "
        f"(showing {len(selected)} error samples and "
        "0 high-confidence correct samples; "
        f"{len(wrong)} misclassified in training set; "
        "misclassified samples ranked by predicted-class confidence descending):"
    ]
    lines.append("Error groups from the full training set:")
    groups = Counter((str(y_true[index]), str(y_pred[index])) for index in wrong)
    lines.extend(
        f"  true={actual} predicted={predicted}: {count} cases"
        for (actual, predicted), count in groups.most_common()
    )
    lines.append("High-confidence misclassified samples to fix:")
    for index in selected:
        row = data.iloc[index]
        confidence_text = ", ".join(
            f"P({label})={probability:.4f}"
            for label, probability in zip(tree.classes_, probabilities[index])
        )
        features = ", ".join(f"{feature}={row[feature]}" for feature in tree.feature_names_in_)
        lines.append(
            f"  sample {index} (wrong): true={y_true[index]}, predicted={y_pred[index]}"
            f" | confidence: {confidence_text} | {features}\n"
            f"    decision_path: {decision_path(index)}"
        )
    return "\n".join(lines)
