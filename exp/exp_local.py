"""Run MetaFit sequentially across datasets with one shared local model."""

import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import draccus

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.data_registry import UCIRegistry
from exp.exp import run_experiment
from metafit.agents import LocalAgent
from metafit.utils.analysis import save_summary


@dataclass
class LocalExpConfig:
    backend: str = field(default="local", init=False)
    dataset_id: str = "37"
    data_path: str = "data/uci"
    output_dir: str = "exp/runs/local/seed0"
    train_n: int = 36
    val_n: int = 24
    data_split_seed: int = 0
    model_seed: int = 0

    model_name: str = "/data/public_models/Qwen3-8B-text"
    temperature: float = 1.0
    device: str | None = None
    max_new_tokens: int = 8192
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)
    generation_kwargs: dict[str, Any] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    train_method: Literal["exact_tree", "interval_tree"] = "exact_tree"
    update_n: int = 1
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


@draccus.wrap()
def main(args: LocalExpConfig):
    import torch

    registry = UCIRegistry(ROOT / args.data_path).get_registry()
    dataset_ids = (
        list(registry) if args.dataset_id == "all"
        else [dataset_id.strip() for dataset_id in args.dataset_id.split(",")]
    )
    for dataset_id in dataset_ids:
        if dataset_id not in registry:
            raise ValueError(f"Unknown dataset ID: {dataset_id}")

    torch.manual_seed(args.model_seed)
    agent = LocalAgent(
        model_name=args.model_name,
        temperature=args.temperature,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        model_kwargs=args.model_kwargs,
        tokenizer_kwargs=args.tokenizer_kwargs,
        generation_kwargs=args.generation_kwargs,
        chat_template_kwargs=args.chat_template_kwargs,
    )

    results = []
    for dataset_id in dataset_ids:
        torch.manual_seed(args.model_seed)
        task = replace(args, dataset_id=dataset_id,
                       output_dir=str(Path(args.output_dir) / dataset_id),
                       generation_kwargs={"max_new_tokens": args.max_new_tokens,
                                          **args.generation_kwargs})
        result = run_experiment(task, agent=agent)
        print(json.dumps({"dataset_id": dataset_id, "test_metrics": result["llm_performance"]}))
        results.append(result)
    save_summary(ROOT / args.output_dir, results)
    return results


if __name__ == "__main__":
    main()
