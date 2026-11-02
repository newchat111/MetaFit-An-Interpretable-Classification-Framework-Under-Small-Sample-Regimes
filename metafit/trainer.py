"""MetaFit training configuration and orchestration."""

import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from .prompts.template import PromptBuilder
from .tree import Candidate, LLMDecisionTree
from .agents import Agent
from .logger import TrainerLogger
from .utils.process import format_retry_feedback, serialize_fitted_tree
from .utils.trainer_utils import (
    create_bootstrap_train_batches,
    get_sample_feedback,
    parse_candidates,
)


class Trainer:
    def __init__(
        self,
        agent: Agent,
        update_n: int = 9,
        output_dir: str = "tmp",
        selection_metric: str = "f1",
        data_config: dict[str, Any] | None = None,
        train_df: pd.DataFrame | None = None,
        val_df: pd.DataFrame | None = None,
        train_method: Literal["exact_tree", "interval_tree"] = "interval_tree",
        enable_thinking: bool = False,
        max_retries: int = 3,
        return_weights: Literal["best", "llm_polish"] = "llm_polish",
        max_new_token: int = 200000,
        batch_size: int = 15,
        regularizer_candidate_count: int = 5,
        stratify_batches: bool = True,
        misclassified_top_k: int = 10,
        bootstrap_selection_sample_size: Optional[int] = None,
        bootstrap_selection_iterations: int = 100,
        random_state: int = 114514,
        de_config: Optional[Dict[str, Any]] = None,
        loss_history_steps: int = 1,
        include_thinking_in_loss: bool = False,
        updates_per_epoch: int = 3,
        resume: bool = True,
        logger: TrainerLogger | None = None,
    ) -> None:
        if train_method == "interval_tree" and de_config is None:
            raise ValueError("de_config is required for train_method='interval_tree'.")
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative.")
        if update_n <= 0 or updates_per_epoch <= 0:
            raise ValueError("update_n and updates_per_epoch must be positive.")
        if bootstrap_selection_iterations < 0:
            raise ValueError("bootstrap_selection_iterations must be nonnegative.")
        if bootstrap_selection_sample_size is not None and bootstrap_selection_sample_size <= 0:
            raise ValueError("bootstrap_selection_sample_size must be positive.")
        if return_weights == "llm_polish" and bootstrap_selection_iterations <= 0:
            raise ValueError("llm_polish requires positive bootstrap_selection_iterations.")
        self.agent = agent
        self.resume = resume
        self.logger = logger or TrainerLogger(output_dir, resume)
        self.output_dir = output_dir
        self.selection_metric = selection_metric
        self.data_config = data_config
        self.train_df = train_df
        self.val_df = val_df
        self.train_method = train_method
        self.enable_thinking = enable_thinking
        self.max_retries = max_retries
        self.return_weights = return_weights
        self.max_new_token = max_new_token
        self.batch_size = batch_size
        self.update_n = update_n
        self.updates_per_epoch = updates_per_epoch
        self.regularizer_candidate_count = regularizer_candidate_count
        self.stratify_batches = stratify_batches
        self.misclassified_top_k = misclassified_top_k
        self.bootstrap_selection_sample_size = bootstrap_selection_sample_size
        self.bootstrap_selection_iterations = bootstrap_selection_iterations
        self.random_state = random_state
        self.de_config = de_config
        self.loss_history_steps = loss_history_steps
        self.include_thinking_in_loss = include_thinking_in_loss


    def fit_candidate(
        self,
        proposal: dict[str, Any],
        batch_df: pd.DataFrame,
        update: int,
        index: int,
    ) -> Candidate:
        """Build, optionally optimize, and evaluate one proposed tree."""
        output_col = self.data_config["output_col"]
        class_labels = sorted(self.train_df[output_col].drop_duplicates().tolist())
        proposal = proposal.copy()
        proposal.setdefault("classes", class_labels)
        if len(proposal["classes"]) != len(class_labels) or set(proposal["classes"]) != set(class_labels):
            raise ValueError(f"Tree classes must match the training labels: {class_labels}.")

        feature_names = [column for column in self.train_df.columns if column != output_col]
        tree = LLMDecisionTree(proposal, feature_names=feature_names)
        if self.train_method == "interval_tree":
            tree.optimize(
                self.val_df, {**self.de_config, "output_col": output_col},
                metric=self.selection_metric,
            )
        return Candidate(
            tree=tree,
            update=update,
            index=index,
            data={
                "train": self.train_df if self.batch_size == 0 else batch_df,
                "val": self.val_df,
                "full_train": self.train_df,
            },
            output_col=output_col,
        )

    def generate_candidates(
        self,
        prompt: str,
        batch_df: pd.DataFrame,
        update: int,
    ) -> list[Candidate]:
        """Keep usable proposals; retry only when no candidate can be fitted.

        ``generation_attempts_`` records responses and individual failures for
        the current update. API transport retries remain the agent's concern.
        """
        self.generation_attempts_ = []
        current_prompt = prompt
        class_labels = sorted(self.train_df[self.data_config["output_col"]].drop_duplicates().tolist())
        for attempt in range(self.max_retries + 1):
            response = self.agent.generate(current_prompt)
            record = {"attempt": attempt + 1, "prompt": current_prompt, "response": response, "errors": []}
            self.generation_attempts_.append(record)
            proposals = []
            try:
                proposals = parse_candidates(response)
            except ValueError as error:
                record["errors"].append({"error": str(error)})
                last_error = error
            else:
                candidates = []
                for index, proposal in enumerate(proposals[:self.regularizer_candidate_count], start=1):
                    try:
                        candidate = self.fit_candidate(proposal, batch_df, update, index)
                        candidates.append(candidate)
                    except (KeyError, ValueError, TypeError, IndexError) as error:
                        record["errors"].append({"candidate_index": index, "error": str(error)})
                if candidates:
                    return candidates
                details = "; ".join(item["error"] for item in record["errors"])
                last_error = ValueError(f"No candidate could be fitted: {details}")

            if attempt < self.max_retries:
                feedback = format_retry_feedback(
                    last_error,
                    class_labels,
                    ml_model="DecisionTree",
                    train_method=self.train_method,
                    candidate_count=self.regularizer_candidate_count,
                    previous_keys=list(proposals[0]) if proposals else None,
                )
                current_prompt = PromptBuilder.build_retry_prompt(prompt, feedback)

        raise RuntimeError(
            f"No valid tree after {self.max_retries + 1} generation attempts "
            f"at update {update}. Last error: {last_error}"
        ) from last_error

    def estimate_tokens(
        self,
        *,
        tokenizer_path: str = "tmp/deepseek_v4_tokenizer/tokenizer.json",
        tree_depth: int = 3,
        token_counter=None,
    ):
        """Estimate fresh full-fit input + output tokens without API calls.
        """
        from .utils.token_estimator import estimate_tokens

        return estimate_tokens(self, tokenizer_path, tree_depth, token_counter)

    def fit(self) -> LLMDecisionTree:
        """Run updates and return the bootstrap-best or LLM-selected tree.

        ``update_n`` is the total number of updates. Batches are sampled in
        epochs of ``updates_per_epoch`` updates, using random_state + epoch.
        A zero batch size hides examples but retains training-set evaluation.
        Each update sees its predecessor's fitted tree and up to
        ``misclassified_top_k`` misclassified training samples.
        ``best`` maximizes bootstrap validation mean, breaking ties by the
        original validation score and then the earliest update. Setting
        ``bootstrap_selection_iterations=0`` uses validation score alone.
        ``llm_polish`` asks the LLM to select an unchanged fitted tree from
        all candidates, using bootstrap validation and full-training metrics.
        """
        prompt_builder = PromptBuilder(
            metadata=self.data_config,
            train_method=self.train_method,
            selection_metric=self.selection_metric,
            candidate_count=self.regularizer_candidate_count,
            random_state=self.data_config.get("random_state", 114514),
            rounding=self.data_config.get("rounding", 3),
        )

        output_col = self.data_config["output_col"]
        train = self.train_df.reset_index(drop=True)
        val = self.val_df.reset_index(drop=True)
        feature_names = [column for column in train.columns if column != output_col]
        zero_shot = self.batch_size == 0
        if zero_shot:
            batches = [train.iloc[:0]] * self.update_n
        else:
            batches = []
            for start in range(0, self.update_n, self.updates_per_epoch):
                epoch = start // self.updates_per_epoch
                count = min(self.updates_per_epoch, self.update_n - start)
                batches.extend(create_bootstrap_train_batches(
                    train, self.batch_size, count, self.random_state + epoch,
                    output_col, self.stratify_batches,
                ))

        def score(candidate: Candidate) -> float:
            value = candidate.metrics["val"][self.selection_metric]
            return value if value is not None else -float("inf")

        self.history_, self.candidates_ = self.logger.restore(self, batches)
        previous_tree, sample_feedback = None, ""
        if self.history_:
            previous_tree = serialize_fitted_tree(self.history_[-1]["candidate"].tree.model_json)
            sample_feedback = self.history_[-1]["sample_feedback"]
        completed = len(self.history_)
        with tqdm(
            total=self.update_n, initial=completed, unit="update",
            desc=f"MetaFit [{Path(self.output_dir).name}]", dynamic_ncols=True,
        ) as progress:
            for update, batch_df in enumerate(batches[completed:], start=completed + 1):
                prompt = prompt_builder.build_update_prompt(batch_df, previous_tree, sample_feedback)
                update_candidates = self.generate_candidates(prompt, batch_df, update)
                self.candidates_.extend(update_candidates)
                self.current_candidate_ = max(update_candidates, key=score)
                current_tree = self.current_candidate_.tree
                previous_tree = serialize_fitted_tree(current_tree.model_json)
                sample_feedback = get_sample_feedback(
                    current_tree, train, output_col, self.misclassified_top_k
                )
                self.logger.log_update(self, update, prompt, sample_feedback)
                progress.set_postfix(
                    train=self.current_candidate_.full_train_metrics[self.selection_metric],
                    val=self.current_candidate_.metrics["val"][self.selection_metric],
                    refresh=False,
                )
                progress.update(1)

        self.best_candidate_ = max(self.candidates_, key=score)
        if self.bootstrap_selection_iterations > 0:
            rng = np.random.default_rng(self.random_state)
            sample_size = self.bootstrap_selection_sample_size or len(val)
            bootstrap_indices = [
                rng.integers(0, len(val), size=sample_size)
                for _ in range(self.bootstrap_selection_iterations)
            ]
            for candidate in self.candidates_:
                candidate.evaluate_bootstrap(
                    val, output_col, bootstrap_indices, self.selection_metric
                )
            self.best_candidate_ = max(
                self.candidates_,
                key=lambda candidate: (
                    candidate.bootstrap_mean,
                    score(candidate),
                    -candidate.update,
                ),
            )
        self.logger.save_training()

        self.selected_candidate_ = self.best_candidate_
        if self.return_weights == "llm_polish":
            self.selection_prompt_ = prompt_builder.build_selection_prompt(
                self.candidates_, feature_names
            )
            self.selection_response_ = (
                self.logger.selection_response(self.selection_prompt_, self.update_n)
                or self.agent.generate(self.selection_prompt_)
            )
            rank = json.loads(self.selection_response_)["selected_candidate_rank"]
            if type(rank) is not int or not 1 <= rank <= len(self.candidates_):
                raise ValueError("selected_candidate_rank must identify an existing candidate.")
            self.selected_candidate_ = self.candidates_[rank - 1]

        self.selection_ = self.logger.save_selection(self)
        return self.selected_candidate_.tree
