"""Training records, resume state, and analysis output in one place."""

import hashlib
import json
from pathlib import Path

from .tree import Candidate, LLMDecisionTree
from .utils.analysis import (
    save_config, save_json, save_training_log, save_final_result,
    plot_training_progress, plot_test_performance,
)


class TrainerLogger:
    def __init__(self, output_dir, resume=True):
        self.output_dir = Path(output_dir)
        self.resume = resume
        self.history = []
        self.candidates = []
        self.cached_selection = None
        self.agent_settings = {}
        self.config = None

    def save_inputs(self, config, split_indices):
        """Record experiment configuration, seeds, and original row indices."""
        self.agent_settings = {key: config[key] for key in [
            "backend", "model_name", "temperature", "generation_kwargs",
            "model_kwargs", "tokenizer_kwargs", "chat_template_kwargs",
        ]}
        self.config = config
        self.split_indices = split_indices

    def restore(self, trainer, batches):
        """Check the saved footprint and rebuild completed trees, never refitting."""
        self.history, self.candidates = [], []
        self.cached_selection = None
        settings = {key: getattr(trainer, key) for key in [
            "random_state", "updates_per_epoch", "batch_size", "train_method",
            "selection_metric", "regularizer_candidate_count", "stratify_batches",
            "misclassified_top_k", "de_config", "data_config",
        ]}
        agent_settings = self.agent_settings or {
            key: getattr(trainer.agent, key, None)
            for key in ["model_name", "temperature", "generation_kwargs", "chat_template_kwargs"]
        }
        settings["agent_fingerprint"] = hashlib.sha256(
            json.dumps(agent_settings, sort_keys=True, default=str).encode()
        ).hexdigest()
        for name, frame in [("train", trainer.train_df), ("val", trainer.val_df)]:
            settings[name + "_fingerprint"] = hashlib.sha256(
                frame.reset_index(drop=True).to_json(orient="table", double_precision=15).encode()
            ).hexdigest()
        settings = json.loads(json.dumps(settings))
        path = self.output_dir / "training_state.json"
        if self.resume and path.exists() and json.loads(path.read_text()) != settings:
            raise ValueError("Training data or settings changed. Use a new output folder.")
        save_json(path, settings)
        if self.config is not None:
            save_config(self.output_dir, self.config)
            save_json(self.output_dir / "split.json", self.split_indices)
        log_path = self.output_dir / "training_log.json"
        if not self.resume or not log_path.exists():
            return self.history, self.candidates

        features = [c for c in trainer.train_df.columns if c != trainer.data_config["output_col"]]
        for entry in json.loads(log_path.read_text(encoding="utf-8")):
            restored = []
            for record in entry["candidates"]:
                tree = LLMDecisionTree(record["fitted_model"], feature_names=features)
                tree.proposal_json = record["proposal"]
                candidate = Candidate(
                    tree, record["update"], record["candidate_index"],
                    {"train": trainer.train_df if trainer.batch_size == 0 else batches[record["update"] - 1],
                     "val": trainer.val_df, "full_train": trainer.train_df},
                    trainer.data_config["output_col"],
                )
                for key in ["bootstrap_mean", "bootstrap_std", "bootstrap_valid_trials"]:
                    setattr(candidate, key, record[key])
                restored.append(candidate)
            entry["candidate"] = next(c for c in restored if c.candidate_index == entry["selected_candidate_index"])
            self.history.append(entry)
            self.candidates.extend(restored)
        selection = self.output_dir / "final_model_selection.json"
        if selection.exists():
            self.cached_selection = json.loads(selection.read_text(encoding="utf-8"))
        return self.history, self.candidates

    def log_update(self, trainer, update, prompt, feedback):
        self.history.append({
            "epoch": (update - 1) // trainer.updates_per_epoch + 1,
            "batch": (update - 1) % trainer.updates_per_epoch + 1,
            "update": update, "prompt": prompt,
            "response": trainer.generation_attempts_[-1]["response"],
            "attempts": trainer.generation_attempts_,
            "candidate": trainer.current_candidate_, "sample_feedback": feedback,
        })
        self.save_training()

    def save_training(self):
        save_training_log(self.output_dir, self.history, self.candidates)

    def selection_response(self, prompt, total_updates):
        """Return a reusable reply, or None when the LLM must select again."""
        cached = self.cached_selection
        if cached and len(self.history) == total_updates and cached.get("prompt") == prompt:
            return cached["response"]
        return None

    def save_selection(self, trainer):
        selected = trainer.selected_candidate_
        record = {
            "method": trainer.return_weights, "metric": trainer.selection_metric,
            "bootstrap_iterations": trainer.bootstrap_selection_iterations,
            "bootstrap_sample_size": (trainer.bootstrap_selection_sample_size or len(trainer.val_df))
            if trainer.bootstrap_selection_iterations > 0 else None,
            "selected_candidate_rank": self.candidates.index(selected) + 1,
            "selected_update": selected.update, "selected_candidate_index": selected.candidate_index,
            "selected_bootstrap_mean": selected.bootstrap_mean,
            "selected_bootstrap_std": selected.bootstrap_std,
            "candidates": [
                {"rank": rank, "update": c.update, "candidate_index": c.candidate_index,
                 "validation_score": c.metrics["val"][trainer.selection_metric],
                 "bootstrap_mean": c.bootstrap_mean, "bootstrap_std": c.bootstrap_std,
                 "bootstrap_valid_trials": c.bootstrap_valid_trials}
                for rank, c in enumerate(self.candidates, start=1)
            ],
        }
        if trainer.return_weights == "llm_polish":
            record.update(prompt=trainer.selection_prompt_, response=trainer.selection_response_)
        save_json(self.output_dir / "final_model_selection.json", record)
        return record

    def save_result(self, result, metric="f1"):
        save_final_result(self.output_dir, result)
        plot_training_progress(self.output_dir, metric)
        plot_test_performance(self.output_dir)
