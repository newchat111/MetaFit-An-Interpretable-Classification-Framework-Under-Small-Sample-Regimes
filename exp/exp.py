"""
The main entry to run dataset experiments in parallel and save each dataset's results.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal

import draccus
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.data_registry import UCIRegistry
from metafit.agents import Agent, APIAgent, LocalAgent
from metafit.trainer import Trainer
from metafit.logger import TrainerLogger
from metafit.utils.analysis import (
    save_summary,
    tree_statistics,
)
from metafit.utils.process import stratified_split_indices
from metafit.utils.eval import evaluate, evaluate_per_class


@dataclass
class ExpConfig:
    dataset_id: str = "37"
    parallel_processes: int = 4
    data_path: str = "data/uci"
    output_dir: str = "exp/runs/seed0"
    train_n: int = 36
    val_n: int = 24
    data_split_seed: int = 0
    model_seed: int = 0

    backend: Literal["api", "local"] = "api"
    model_name: str = "deepseek-v4-pro"
    temperature: float | None = 1.0
    api_key_env_var: str = "OPENAI_API_KEY"
    base_url: str | None = "https://api.deepseek.com"
    device: str | None = None
    client_kwargs: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    train_method: Literal["exact_tree", "interval_tree"] = "exact_tree"
    update_n: int = 1
    """Total updates across all epochs."""
    updates_per_epoch: int = 3
    batch_size: int = 15
    regularizer_candidate_count: int = 1
    selection_metric: str = "f1"
    stratify_batches: bool = True
    misclassified_top_k: int = 10
    de_config: dict[str, Any] | None = None
    return_weights: Literal["best", "llm_polish"] = "llm_polish"
    bootstrap_selection_sample_size: int | None = None
    bootstrap_selection_iterations: int = 100
    hide_context: bool = False
    hide_feature_name: bool = False
    resume: bool = True


def run_experiment(args: ExpConfig, agent: Agent | None = None):
    # 1. Load, prepare, and split one dataset.
    registry = UCIRegistry(ROOT / args.data_path).get_registry()
    dataset_id = args.dataset_id
    metadata = dict(registry[dataset_id])
    if args.hide_context:
        metadata["context_description"] = ""
        metadata["hide_context"] = True
    output_col = metadata["output_col"]
    data = pd.read_csv(metadata["csv_path"])
    categorical = data.drop(columns=output_col).select_dtypes(include=["object", "category"]).columns
    data[categorical] = data[categorical].fillna("__MISSING__")
    data = pd.get_dummies(data, columns=categorical, dtype=int).fillna(0).round(3)
    if args.hide_feature_name:
        feature_names = [column for column in data.columns if column != output_col]
        mapping = {column: f"C{index}" for index, column in enumerate(feature_names, start=1)}
        data = data.rename(columns=mapping)
        metadata["hide_feature_name"] = True
        metadata["feature_name_mapping"] = mapping

    split_indices = stratified_split_indices(
        data[output_col],
        train_n=args.train_n,
        val_n=args.val_n,
        random_state=args.data_split_seed,
    )
    train_indices = split_indices["train"]
    val_indices = split_indices["val"]
    test_indices = split_indices["test"]
    train = data.iloc[train_indices].reset_index(drop=True)
    val = data.iloc[val_indices].reset_index(drop=True)
    test = data.iloc[test_indices].reset_index(drop=True)

    output_dir = ROOT / args.output_dir
    logger = TrainerLogger(output_dir, args.resume)
    logger.save_inputs({
        **asdict(args), "data_config": metadata,
        "feature_names": [column for column in train.columns if column != output_col],
    }, split_indices)

    # 2. Initialize the configured agent outside the trainer.
    if agent is None and args.backend == "api":
        agent = APIAgent(
            api_key=os.environ[args.api_key_env_var],
            model_name=args.model_name,
            temperature=args.temperature,
            base_url=args.base_url,
            client_kwargs=args.client_kwargs,
            generation_kwargs=args.generation_kwargs,
        )
    elif agent is None:
        import torch

        torch.manual_seed(args.model_seed)
        agent = LocalAgent(
            model_name=args.model_name,
            temperature=args.temperature,
            device=args.device,
            model_kwargs=args.model_kwargs,
            tokenizer_kwargs=args.tokenizer_kwargs,
            generation_kwargs=args.generation_kwargs,
            chat_template_kwargs=args.chat_template_kwargs,
        )

    # 3. Fit using training and validation data only.
    trainer = Trainer(
        agent=agent,
        output_dir=str(output_dir),
        resume=args.resume,
        logger=logger,
        train_df=train,
        val_df=val,
        data_config=metadata,
        random_state=args.model_seed,
        train_method=args.train_method,
        update_n=args.update_n,
        updates_per_epoch=args.updates_per_epoch,
        batch_size=args.batch_size,
        regularizer_candidate_count=args.regularizer_candidate_count,
        selection_metric=args.selection_metric,
        stratify_batches=args.stratify_batches,
        misclassified_top_k=args.misclassified_top_k,
        de_config=args.de_config,
        return_weights=args.return_weights,
        bootstrap_selection_sample_size=args.bootstrap_selection_sample_size,
        bootstrap_selection_iterations=args.bootstrap_selection_iterations,
    )
    tree = trainer.fit()

    # 4. Evaluate only the final selected tree on the held-out test set.
    splits = {"train": train, "val": val, "test": test}
    metrics = {name: evaluate(tree, frame, output_col) for name, frame in splits.items()}
    result = {
        "dataset_id": dataset_id,
        "csv_path": metadata["csv_path"],
        "model_seed": args.model_seed,
        "data_split_seed": args.data_split_seed,
        "feature_names": tree.feature_names_in_.tolist(),
        "sample_counts": {name: len(frame) for name, frame in splits.items()},
        "train_performance": metrics["train"],
        "validation_performance": metrics["val"],
        "llm_performance": metrics["test"],
        "per_class": {
            name: evaluate_per_class(tree, frame, output_col)
            for name, frame in splits.items()
        },
        "final_weights": tree.show(),
        "rationale": tree.rationale,
        "tree_complexity": tree_statistics(tree),
        "selection": {
            "method": args.return_weights,
            "update": trainer.selected_candidate_.update,
            "candidate_index": trainer.selected_candidate_.candidate_index,
        },
    }

    # 5. Save MetaFit-only results and plots that can be regenerated from disk.
    logger.save_result(result, args.selection_metric)
    return result


@draccus.wrap()
def main(args: ExpConfig):
    registry = UCIRegistry(ROOT / args.data_path).get_registry()
    dataset_ids = (
        list(registry) if args.dataset_id == "all"
        else [dataset_id.strip() for dataset_id in args.dataset_id.split(",")]
    )
    tasks = [
        replace(args, dataset_id=dataset_id, output_dir=str(Path(args.output_dir) / dataset_id))
        for dataset_id in dataset_ids
    ]

    results = []
    with ProcessPoolExecutor(
        max_workers=min(args.parallel_processes, len(tasks)),
        mp_context=get_context("spawn"),
    ) as pool:
        for result in pool.map(run_experiment, tasks):
            print(json.dumps({
                "dataset_id": result["dataset_id"],
                "test_metrics": result["llm_performance"],
            }))
            results.append(result)
    save_summary(ROOT / args.output_dir, results)
    return results


if __name__ == "__main__":
    main()
