"""Split data and format the prompt sections used by PromptBuilder.

Sampling feedback, evaluating candidates, and calling the LLM remain the
trainer's responsibility.
"""

import json
from typing import Any
import numpy as np
import pandas as pd
from ..tree import Candidate


def stratified_split_indices(
    labels: pd.Series,
    train_n: int,
    val_n: int,
    random_state: int = 114514,
) -> dict[str, np.ndarray]:
    """Match the original DataProcessor's stratified split, including row order.

    Return positional indices into the input table. Each nonempty split gets
    every class; remaining places are allocated proportionally. Class ordering,
    allocation tie-breaking, and random draws follow the original algorithm.
    """
    labels = labels.reset_index(drop=True)
    if train_n < 0 or val_n < 0 or train_n + val_n > len(labels):
        raise ValueError("Split sizes must be nonnegative and fit within the dataset.")

    split_sizes = {"train": train_n, "val": val_n, "test": len(labels) - train_n - val_n}
    nonempty_splits = [name for name, size in split_sizes.items() if size > 0]
    if not nonempty_splits:
        return {name: np.array([], dtype=int) for name in split_sizes}

    class_counts = labels.value_counts(dropna=False)
    classes = class_counts.index.tolist()
    for name in nonempty_splits:
        if split_sizes[name] < len(classes):
            raise ValueError(f"Cannot stratify {name}: its size is smaller than the number of classes.")
    if (class_counts < len(nonempty_splits)).any():
        raise ValueError("Each class needs enough samples to appear in every nonempty split.")

    allocation = {name: {label: 0 for label in classes} for name in split_sizes}
    remaining = {label: int(class_counts.loc[label]) for label in classes}

    # Reserve class coverage before filling the remaining split quotas.
    for name in nonempty_splits:
        for label in classes:
            allocation[name][label] = 1
            remaining[label] -= 1

    for name in nonempty_splits:
        quota = split_sizes[name] - len(classes)
        while quota > 0:
            available_total = sum(remaining.values())
            ideal = {label: quota * remaining[label] / available_total for label in classes}
            counts = {
                label: min(int(np.floor(value)), remaining[label])
                for label, value in ideal.items()
            }
            allocated = sum(counts.values())

            if allocated == 0:
                choices = [label for label in classes if remaining[label] > 0]
                choices.sort(
                    key=lambda label: (
                        ideal[label] - np.floor(ideal[label]), remaining[label]
                    ),
                    reverse=True,
                )
                counts[choices[0]] = 1
                allocated = 1

            if allocated > quota:
                choices = [label for label in classes if counts[label] > 0]
                choices.sort(
                    key=lambda label: (
                        ideal[label] - np.floor(ideal[label]), counts[label]
                    )
                )
                while allocated > quota:
                    chosen = choices[0]
                    counts[chosen] -= 1
                    allocated -= 1
                    if counts[chosen] == 0:
                        choices.pop(0)

            for label, count in counts.items():
                allocation[name][label] += count
                remaining[label] -= count
            quota -= allocated

    rng = np.random.default_rng(random_state)
    class_indices = {}
    for label in classes:
        indices = labels.index[labels == label].to_numpy(copy=True)
        rng.shuffle(indices)
        class_indices[label] = list(indices)

    split_indices = {name: [] for name in split_sizes}
    for name in split_sizes:
        for label in classes:
            count = allocation[name][label]
            if count <= 0:
                continue
            split_indices[name].extend(class_indices[label][:count])
            del class_indices[label][:count]
        rng.shuffle(split_indices[name])

    return {name: np.asarray(indices, dtype=int) for name, indices in split_indices.items()}


def _format_value(value: Any) -> str:
    """Represent a single feature or target value in a text example."""
    if isinstance(value, np.generic):
        value = value.item()
    if pd.isna(value):
        return "missing"
    return str(value)


def serialize_examples(
    examples: pd.DataFrame,
    output_col: str,
    *,
    random_state: int = 114514,
    rounding: int = 3,
) -> str:
    """Serialize labeled examples as sentences, with the target placed last.

    Missing values become zero, numbers are rounded, and rows are shuffled.
    The text matches the original ``tabllm_text`` format.
    """
    examples = examples.fillna(0).round(rounding)
    examples = examples.sample(frac=1, random_state=random_state).reset_index(drop=True)
    columns = [column for column in examples.columns if column != output_col] + [output_col]
    blocks = []
    for number, (_, row) in enumerate(examples.iterrows(), start=1):
        sentences = [
            f"The {column} is {_format_value(row[column])}."
            for column in columns
        ]
        blocks.append(f"Example {number}:\n" + " ".join(sentences))

    return "\n\n".join(blocks)


def format_feedback(
    tree: str | None,
    misclassified_samples: str = "",
) -> str:
    """Join the serialized fitted tree and already formatted sample feedback.

    The sample text includes any error groups, confidence scores, decision
    paths supplied by the trainer. It is kept unchanged.
    """
    parts = []
    if tree:
        parts.append(f"Previous fitted model:\n{tree}")
    if misclassified_samples:
        parts.append(
            "Full-training-set feedback. Use errors for local fixes and correct samples as do-no-harm constraints:\n"
            f"{misclassified_samples}"
        )
    return "\n\n".join(parts)


def serialize_fitted_tree(model_json: dict[str, Any]) -> str:
    """Serialize inference parameters, omitting rationale as in the original trainer."""
    return json.dumps(
        {"tree": model_json["tree"], "classes": model_json["classes"]}, indent=2
    )


def format_candidate_history(
    candidates: list[Candidate],
    selection_metric: str = "f1",
) -> str:
    """Describe fitted candidates in their supplied order, with ranks from one."""
    history_lines = []
    for rank, candidate in enumerate(candidates, start=1):
        location = f"update={candidate.update}, proposal={candidate.candidate_index}"
        mean = candidate.bootstrap_mean
        std = candidate.bootstrap_std
        std_text = f"{float(std):.4f}" if std is not None else "N/A"
        validation_metrics = candidate.metrics["val"]

        history_lines.append(
            f"Candidate {rank}: LLM update ({location})\n"
            f"  bootstrap {selection_metric}: mean={mean:.4f}, std={std_text}, "
            f"trials={candidate.bootstrap_valid_trials}\n"
            f"  full-training metrics: "
            f"{json.dumps(candidate.full_train_metrics, ensure_ascii=False)}\n"
            f"  validation metrics: "
            f"{json.dumps(validation_metrics, ensure_ascii=False)}\n"
            f"  exact fitted tree: {serialize_fitted_tree(candidate.tree.model_json)}"
        )
    return "\n\n".join(history_lines)


def wrap_multiple_candidates(
    base_prompt: str,
    candidate_count: int,
    deterministic: bool,
) -> str:
    """Append the original candidate roles and multi-candidate JSON wrapper."""
    if candidate_count <= 1:
        return base_prompt

    range_guidance = (
        "adjust only the exact values directly related to the feedback errors"
        if deterministic
        else "tighten or shift only the ranges directly related to the feedback errors"
    )
    styles = [
        f"Conservative local edit: keep the previous fitted model structure as much as possible and {range_guidance}.",
        "Alternative structure: propose a meaningfully different plausible model using different high-signal features, while still keeping it simple.",
        "Regularized simple model: prefer fewer active features, shallower tree branches, and stronger do-no-harm behavior for correct samples.",
        "Error-focused local repair: prioritize the grouped high-confidence misclassified samples and their decision paths, while preserving high-confidence correct samples.",
        "Robust generalization candidate: avoid perfect-fit parameters and prefer stable thresholds or coefficient signs that should generalize beyond this batch.",
    ]
    style_lines = []
    for number in range(1, candidate_count + 1):
        style = styles[(number - 1) % len(styles)]
        style_lines.append(f"- Candidate {number}: {style}")

    return (
        f"{base_prompt}\n\n"
        "Additional instruction for this multi-candidate run:\n"
        f"Return {candidate_count} diverse {'deterministic model' if deterministic else 'parameter-range'} proposals in ONE response.\n"
        "Use these diversity roles:\n"
        + "\n".join(style_lines)
        + "\n\n"
        "Output format for this multi-candidate run:\n"
        "{\n"
        '  "candidates": [\n'
        "    <candidate 1 JSON object that exactly follows the required output format>,\n"
        "    <candidate 2 JSON object that exactly follows the required output format>\n"
        "  ]\n"
        "}\n"
        "Each candidate item must be a complete valid JSON object in the required format. "
        "Do not include markdown, comments, or any text outside the JSON object."
    )


def format_retry_feedback(
    error: Exception,
    class_labels: list[Any],
    ml_model: str,
    train_method: str,
    candidate_count: int = 1,
    previous_keys: list[str] | None = None,
) -> str:
    """Format schema-repair instructions using labels and keys from the trainer.

    Pass the original sorted class labels as Python scalars. Pass ``None`` for
    previous_keys when the previous response could not be parsed as an object.
    Parsing malformed responses belongs outside this text-formatting function.
    """
    required_keys = {
        "DecisionTree": ["rationale", "tree", "classes"],
    }
    required = required_keys.get(ml_model, ["rationale", "classes"])
    keys_text = str(previous_keys) if previous_keys is not None else "unknown"

    if candidate_count > 1:
        output_instruction = (
            f'Return one JSON object with a "candidates" array containing up to '
            f"{candidate_count} complete model objects. Every candidate object "
            f"must include: {required}. Return no text outside that wrapper."
        )
    else:
        output_instruction = (
            f"Return exactly one valid JSON model object containing: {required}, "
            "and nothing else."
        )

    return (
        "\n\nIMPORTANT RETRY INSTRUCTION:\n"
        f"The previous output failed with error: {error}\n"
        f"The previous top-level JSON keys were: {keys_text}\n"
        f"For {ml_model} with {train_method}, each model must include keys: {required}.\n"
        f"For this dataset, use classes exactly as: {class_labels}.\n"
        f"{output_instruction} "
        "Do not use markdown or code fences."
    )

