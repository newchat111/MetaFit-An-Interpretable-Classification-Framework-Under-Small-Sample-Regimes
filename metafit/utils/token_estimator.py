"""Offline full-run token budgets using real prompts and hypothetical trees."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from ..prompts.template import PromptBuilder
from .process import serialize_fitted_tree
from .trainer_utils import create_bootstrap_train_batches, get_sample_feedback


class TokenEstimate(NamedTuple):
    mean_tokens: float
    std_tokens: float


def representative_tree(train, target, depth, ranged):
    """Construct a balanced placeholder with real feature and class names."""
    features = train.columns.drop(target).tolist()
    classes = sorted(train[target].unique().tolist())
    thresholds = train[features].median()

    def node(level, position):
        if level == depth:
            return {"value": [int(i == position % len(classes)) for i in range(len(classes))]}
        feature = features[position % len(features)]
        threshold = float(thresholds[feature])
        width = max(abs(threshold) * 0.1, 0.1)
        return {
            "feature": feature,
            "threshold": {"lower": threshold - width, "upper": threshold + width}
            if ranged else threshold,
            "left": node(level + 1, position * 2 + 1),
            "right": node(level + 1, position * 2 + 2),
        }

    return {"tree": node(0, 0), "classes": classes}


def representative_feedback(rows, target, fitted):
    """Format hypothetical errors using fit()'s feedback formatter."""
    classes = fitted["classes"]
    predicted = np.asarray([
        classes[(classes.index(label) + 1) % len(classes)] for label in rows[target]
    ])
    probabilities = np.asarray([
        [float(label == prediction) for label in classes] for prediction in predicted
    ])
    placeholder = SimpleNamespace(
        model_json=fitted, classes_=classes,
        feature_names_in_=rows.columns.drop(target).tolist(),
        predict=lambda data: predicted,
        predict_proba=lambda data: probabilities,
    )
    return get_sample_feedback(placeholder, rows, target, len(rows))


def estimate_tokens(trainer, tokenizer_path, tree_depth, token_counter):
    """Count complete-run text for equally weighted feedback-count scenarios."""
    if tree_depth < 1:
        raise ValueError("tree_depth must be at least one.")
    if trainer.misclassified_top_k < 0:
        raise ValueError("misclassified_top_k must be nonnegative.")
    if token_counter is None:
        path = Path(tokenizer_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {path}. Pass tokenizer_path explicitly.")
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(path))
        token_counter = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)

    train = trainer.train_df.reset_index(drop=True)
    target = trainer.data_config["output_col"]
    features = train.columns.drop(target).tolist()
    if not features or train[target].nunique() < 2:
        raise ValueError("Estimation requires predictors and at least two training classes.")
    builder = PromptBuilder(
        metadata=trainer.data_config,
        train_method=trainer.train_method,
        selection_metric=trainer.selection_metric,
        candidate_count=trainer.regularizer_candidate_count,
        random_state=trainer.data_config.get("random_state", 114514),
        rounding=trainer.data_config.get("rounding", 3),
    )
    batches = []
    for start in range(0, trainer.update_n, trainer.updates_per_epoch):
        count = min(trainer.updates_per_epoch, trainer.update_n - start)
        if trainer.batch_size == 0:
            batches.extend([train.iloc[:0]] * count)
        else:
            batches.extend(create_bootstrap_train_batches(
                train, trainer.batch_size, count,
                trainer.random_state + start // trainer.updates_per_epoch,
                target, trainer.stratify_batches,
            ))

    fitted = representative_tree(train, target, tree_depth, ranged=False)
    proposal = representative_tree(
        train, target, tree_depth, ranged=trainer.train_method == "interval_tree"
    )
    proposal["rationale"] = (
        "Use plausible feature relationships and conservative thresholds "
        "to generalize beyond the observed samples."
    )
    count = trainer.regularizer_candidate_count
    response = json.dumps(
        {"candidates": [proposal] * count} if count > 1 else proposal,
        ensure_ascii=False, indent=2,
    )
    response_tokens = token_counter(response)
    previous_tree = serialize_fitted_tree(fitted)

    selection_tokens = 0
    if trainer.return_weights == "llm_polish":
        metrics = {key: 0.7 for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        candidates = [
            SimpleNamespace(
                update=update, candidate_index=index,
                tree=SimpleNamespace(model_json=fitted),
                metrics={"val": metrics}, full_train_metrics=metrics,
                bootstrap_mean=0.7, bootstrap_std=0.05,
                bootstrap_valid_trials=trainer.bootstrap_selection_iterations,
            )
            for update in range(1, trainer.update_n + 1)
            for index in range(1, count + 1)
        ]
        selection_tokens = token_counter(builder.build_selection_prompt(candidates, features))
        selection_tokens += token_counter('{"selected_candidate_rank": 1}')

    rows = train.sample(frac=1, random_state=trainer.random_state).reset_index(drop=True)
    totals = []
    for feedback_count in range(min(trainer.misclassified_top_k, len(train)) + 1):
        feedback = representative_feedback(rows.iloc[:feedback_count], target, fitted) if feedback_count else ""
        total = selection_tokens
        for update, batch in enumerate(batches):
            prompt = builder.build_update_prompt(
                batch, previous_tree if update else None, feedback if update else ""
            )
            total += token_counter(prompt) + response_tokens
        totals.append(total)
    return TokenEstimate(float(np.mean(totals)), float(np.std(totals, ddof=0)))
