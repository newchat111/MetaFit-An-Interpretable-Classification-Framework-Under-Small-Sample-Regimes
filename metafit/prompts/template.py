"""Prompt templates and the prompt builder used during a MetaFit run."""

from typing import Any

import pandas as pd
from ..tree import Candidate

from ..utils.process import (
    format_candidate_history,
    format_feedback,
    serialize_examples,
    wrap_multiple_candidates,
)


def task_instructions(
    output_col: str,
    feature_names: list[str],
    *,
    task: str = "classification",
    train_method: str = "exact_tree",
    selection_metric: str = "f1",
    hide_context: bool = False,
) -> str:
    """Describe the decision-tree task and misclassified-sample feedback."""
    ml_model = "DecisionTree"
    predictor_columns = feature_names
    if hide_context:
        metadata_guidance = f"""
        NO-METADATA MODE IS ACTIVE.
        The task context has intentionally been hidden. Do not try to infer, guess, recover, or name which real-world dataset this batch may come from.
        Do not use external dataset memory, benchmark familiarity, domain priors, medical knowledge, UCI/OpenML knowledge, or any assumption about the source of these rows.
        Even if feature names, class labels, feature ranges, or value patterns look familiar, treat them only as anonymous columns from an unknown tabular prediction task.
        Fit the {ml_model} only from the provided labeled batch, the previous fitted model if present, and the explicit feedback signal. Use empirical relationships in these rows and feedback, not metadata.
        If you recognize a possible dataset identity, ignore that recognition and continue as if the dataset identity is unknown."""
    else:
        metadata_guidance = "Think very carefully about what the predictors mean. Use your internal knowledge to estimate plausible model parameters or parameter ranges."

    if train_method == "interval_tree":
        proposal_description = "decision-tree structures whose thresholds are lower/upper ranges"
        optimizer_guidance = f"""A numeric optimizer will choose exact thresholds within your ranges using a separate validation split and will target the selected metric: {selection_metric}. You do not see those validation rows. Propose ranges that should generalize to that metric rather than trying to reconstruct unseen validation cases."""
    elif train_method == "exact_tree":
        proposal_description = "decision-tree structures with exact numeric thresholds"
        optimizer_guidance = f"""No numeric optimizer will alter your thresholds. Each exact tree will be evaluated directly on a separate validation split using the selected metric: {selection_metric}. You do not see those validation rows. Propose exact thresholds that should generalize to that metric rather than trying to reconstruct unseen validation cases."""
    else:
        raise ValueError(
            f"Unsupported train_method={train_method!r}. "
            "Choose 'exact_tree' or 'interval_tree'."
        )

    tabllm_example_note = """
        The current batch below acts as few-shot labeled examples for this update.
        The examples are serialized as natural-language feature-value statements.
        Use them to understand the feature meanings and class-label patterns, but do not directly classify rows.
        Return only the required JSON model."""
    return f"""You are going to output {proposal_description} for a {ml_model} that predicts {output_col} from {predictor_columns}. It is a {task} problem.
        {metadata_guidance}
        {optimizer_guidance}
        When feedback is provided, it contains the previous fitted model, grouped full-training-set error types, a scheduled number of high-confidence misclassified samples to fix, and the remaining feedback budget as high-confidence correct samples to preserve. For DecisionTree feedback, samples may also include the decision path taken through the fitted tree.
        Use the previous fitted model as your starting point and adjust it conservatively. Prefer local corrections around its fitted thresholds over a completely new model. Change only the problematic subtree or thresholds suggested by the error groups and decision paths.
        Treat high-confidence correct samples as do-no-harm constraints. Do not change branches or threshold regions that explain those correct predictions unless the grouped errors strongly justify it.
        Use grouped error patterns to make structural corrections instead of overreacting to one row. Preserve useful thresholds; change them only when the error groups, misclassified-sample confidence, and decision paths suggest a specific correction.
        Avoid overfitting to one misclassified sample, and do not infer broad changes from low-confidence errors alone.
        Your output will be directly parsed by machine learning code, therefore make sure you output it correctly.
        The current batch I am going to provide acts as few-shot examples for this update.
        {tabllm_example_note}
        You should not construct the tree entirely from the samples I provide to you.
        You should follow very strictly to the output format that I am going to provide to you. 
        Do not output anything else other than my given output format. Do not wrap the output in markdown, start with a bracket not '.
        IMPORTANT: Output valid JSON only. Use lowercase true/false for boolean values, not Python-style True/False. Use double quotes for all strings and keys."""


def base_prompt(
    role_description: str,
    task_description: str,
    few_shot_examples: str,
    *,
    context_description: str = "",
    feedback: str = "",
    output_schema: str = "",
) -> str:
    """Assemble an update prompt; feedback already includes its heading."""
    parts = [f"{role_description}\n", f"{task_description}\n"]
    if context_description:
        parts.append(f"Here is the context of the task. {context_description}\n")
    if few_shot_examples:
        parts.append(f"Here are some data from the task:\n{few_shot_examples}\n")
    if feedback:
        parts.append(feedback)
    if output_schema:
        parts.append(f"Here is the output format:{output_schema}\n")
    return "\n".join(parts)


def feedback_prompt(tree: str | None, misclassified_samples: str = "") -> str:
    """Build the previous-attempt feedback section, or omit it when empty."""
    feedback = format_feedback(tree, misclassified_samples)
    if not feedback:
        return ""
    return f"""Here is the feedback from your previous attempt.

                                Think critically on how you can improve the model based on the feedback, {feedback}\n"""


def output_format(
    task: str = "classification",
    ml_model: str = "DecisionTree",
    train_method: str = "exact_tree",
) -> str:
    """Return the decision-tree JSON output instructions for the strategy.

    ``exact_tree`` requests exact parameters. ``interval_tree`` requests
    parameter intervals. Template whitespace is preserved for compatibility.
    """
    formats = {
        "classification": {
            "DecisionTree": {
                "format": """{
                            "rationale": "<Brief model rationale: explain the feature-target relationships and causality used in the model. Use the error samples only to test this rationale; do not rely on them heavily.>",
                            "tree": {
                                "feature": "<feature_name>",
                                "threshold": <threshold_value>,
                                "left": {
                                    "feature": "<feature_name>",
                                    "threshold": <threshold_value>,
                                    "left": {
                                        "value": [<class_1>, <class_2>, ...]
                                    },
                                    "right": {
                                        "value": [<class_1>, <class_2>, ...]
                                    }
                                },
                                "right": {
                                    "value": [<class_1>, <class_2>, ...]
                                }
                            },
                            "classes": [<class_label_1>, <class_label_2>, ...]
                        }

                        *note: 
                        - Internal (split) nodes MUST have "feature" and "threshold".
                        - Leaf nodes MUST have "value": [<class_1>, <class_2>, ...] and NO "feature" or "threshold".
                        - You can nest "left" and "right" as deeply as needed to fit the data.
                        - For each leaf, set the predicted class to 1 and all others to 0.
                        """,
                "regularizer_format": """{
                            "rationale": "<Brief model rationale: explain the feature-target relationships and causality used in the model. Use the error samples only to test this rationale; do not rely on them heavily.>",
                            "tree": {
                                "feature": "<feature_name>",
                                "threshold": {"lower": <lower_bound>, "upper": <upper_bound>},
                                "left": {
                                    "feature": "<feature_name>",
                                    "threshold": {"lower": <lower_bound>, "upper": <upper_bound>},
                                    "left": {
                                        "value": [<class_1>, <class_2>, ...]
                                    },
                                    "right": {
                                        "value": [<class_1>, <class_2>, ...]
                                    }
                                },
                                "right": {
                                    "value": [<class_1>, <class_2>, ...]
                                }
                            },
                            "classes": [<class_label_1>, <class_label_2>, ...]
                        }

                        *note: 
                        - Internal (split) nodes MUST have "feature" and "threshold". The "threshold" must be an object with "lower" and "upper" bounds.
                        - Leaf nodes MUST have "value": [<class_1>, <class_2>, ...] and NO "feature" or "threshold".
                        - "classes" field must have names that exactly match the labels. Do not use descriptive name inside "classes" otherwise there would be an error.
                        - You can nest "left" and "right" as deeply as needed to fit the data.
                        - For each leaf, set the predicted class to 1 and all others to 0.
                        - The "lower" and "upper" bounds define the acceptable range for the split threshold. The actual threshold will be aggressively optimized on the validation set. Make sure it will generalize well. If you see a perfect score, adjust the ranges to be narrower or prune the tree to prevent overfitting.
                        """,
            },
        },
    }
    if train_method == "exact_tree":
        format_name = "format"
    elif train_method == "interval_tree":
        format_name = "regularizer_format"
    else:
        raise ValueError(
            f"Unsupported train_method={train_method!r}. "
            "Choose 'exact_tree' or 'interval_tree'."
        )
    return formats[task][ml_model][format_name]

def candidate_selection_prompt(
    context: str,
    history: str,
    selection_metric: str = "f1",
    feature_names: list[str] | None = None,
) -> str:
    """Ask the LLM to select one existing fitted candidate by displayed rank."""
    feature_schema = ", ".join(feature_names) if feature_names else "Not available"
    return f"""Select one final model from all exact fitted candidates below.
    A Base ML reference candidate may also be included. Each candidate was evaluated on repeated bootstrap samples from the validation set; its bootstrap mean and standard deviation are reported for the selection metric ({selection_metric}), and full-training performance is included as additional fit context.
    The candidate list can include both LLM-generated fitted models and a CV-tuned base ML model. Treat them fairly: do not assume an LLM candidate is better merely because it was generated by an LLM. Prefer candidates with high bootstrap mean and stable performance (low standard deviation), while using the dataset context only to resolve meaningful model-structure choices.

    Dataset context:
    {context if context else "Not available"}

    Available feature names:
    {feature_schema}

    Selection procedure:
    1. Treat train performance and validation performance as the primary evidence. High validation performance doesn't necessarily mean a good model, it could be overfitted on the validation set when train performance is significantly lower then validation performance. Reject models with big gap between train performance and val performance unless there is no any other choice.
    2. Prefer a high bootstrap mean with a low bootstrap standard deviation.
    3. Use full-training performance to identify unstable train-validation behavior.
    4. When candidates have similar statistical evidence, prefer the simpler and more clinically plausible model.
    5. Use dataset knowledge only as a tie-breaker. Do not ignore substantially better validation evidence merely because another model appears more plausible.

    A perfect training or validation score may indicate overfitting, but it is not sufficient evidence by itself. Consider model complexity, train-validation agreement, bootstrap variability, and feature plausibility together.

    Your only job is to choose exactly one existing candidate. Do not create, refine, merge, or modify a model. The selected candidate's stored fitted model will be returned unchanged. If models have similar train and validation performance, prefer models with training performance higher than the validation performance, and the gap between these performances should be small. Overall, your job is to select a model that generalizes the best.
    Here are all exact fitted LLM candidates and the optional Base ML reference. Each listed tree is ready for inference and will be returned unchanged; no batch-training performance is shown: {history}.

    Output only this JSON object, without markdown or explanation:
    {{"selected_candidate_rank": <integer from 1 through the number of listed candidates>}}"""


class PromptBuilder:
    """Build DecisionTree prompts from fixed settings and per-call data.

    Metadata requires ``output_col`` and ``role_description``. Optional keys
    are ``task`` (default ``classification``), ``context_description``, and
    ``hide_context``. Examples and feedback are never stored on the builder.
    """

    def __init__(
        self,
        metadata: dict[str, Any],
        *,
        train_method: str = "exact_tree",
        selection_metric: str = "f1",
        candidate_count: int = 5,
        random_state: int = 114514,
        rounding: int = 3,
    ) -> None:
        if candidate_count < 1:
            raise ValueError("candidate_count must be positive.")
        self.metadata = metadata.copy()
        self.train_method = train_method
        self.selection_metric = selection_metric
        self.candidate_count = candidate_count
        self.random_state = random_state
        self.rounding = rounding

    def build_update_prompt(
        self,
        examples: pd.DataFrame,
        previous_tree: str | None = None,
        sample_feedback: str = "",
    ) -> str:
        """Build a complete update prompt; an empty batch gives zero-shot input."""
        output_col = self.metadata["output_col"]
        task = self.metadata.get("task", "classification")
        feature_names = [column for column in examples.columns if column != output_col]
        examples_text = serialize_examples(
            examples,
            output_col,
            random_state=self.random_state,
            rounding=self.rounding,
        )
        instructions = task_instructions(
            output_col,
            feature_names,
            task=task,
            train_method=self.train_method,
            selection_metric=self.selection_metric,
            hide_context=bool(self.metadata.get("hide_context", False)),
        )
        prompt = base_prompt(
            role_description=self.metadata["role_description"],
            task_description=instructions,
            few_shot_examples=examples_text,
            context_description=self.metadata.get("context_description", ""),
            feedback=feedback_prompt(previous_tree, sample_feedback),
            output_schema=output_format(task=task, train_method=self.train_method),
        )
        return wrap_multiple_candidates(
            prompt,
            self.candidate_count,
            deterministic=self.train_method == "exact_tree",
        )

    def build_selection_prompt(
        self,
        candidates: list[Candidate],
        feature_names: list[str],
    ) -> str:
        """Describe candidates in their supplied display order and request a rank."""
        history = format_candidate_history(candidates, self.selection_metric)
        return candidate_selection_prompt(
            context=self.metadata.get("context_description", ""),
            history=history,
            selection_metric=self.selection_metric,
            feature_names=feature_names,
        )

    @staticmethod
    def build_retry_prompt(original_prompt: str, retry_feedback: str) -> str:
        """Append formatting-error instructions to the original complete prompt."""
        return original_prompt + retry_feedback
