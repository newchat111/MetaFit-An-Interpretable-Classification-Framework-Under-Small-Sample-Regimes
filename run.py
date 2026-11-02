"""Define metadata.py, then run: python run.py --csv_path your_dataset.csv."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import draccus
import pandas as pd

from metadata import METADATA
from metafit.agents import APIAgent
from metafit.trainer import Trainer
from metafit.utils.eval import evaluate, evaluate_per_class
from metafit.utils.process import stratified_split_indices

@dataclass
class RunConfig:
    csv_path: str # path to your dataset
    output_dir: str = "outputs/my_dataset" # output folder path
    train_n: int = 60 #number of samples in the training set
    val_n: int = 40  #number of samples in the validation set, remaining data will be used as the test set
    data_split_seed: int = 114514 #controls 
    model_seed: int = 0
    model_name: str = "deepseek-v4-pro"
    base_url: str = "https://api.deepseek.com"
    api_key_env_var: str = "my_OPENAI_API_KEY"
    temperature: float = 1.0
    max_tokens: int = 200000
    train_method: Literal["exact_tree", "interval_tree"] = "interval_tree"
    update_n: int = 9
    batch_size: int = 15
    misclassified_top_k: int = 10
    return_weights: Literal["best", "llm_polish"] = "llm_polish"
    resume: bool = True


@draccus.wrap()
def main(cfg: RunConfig):
    # 2. Load a CSV with numeric, nonmissing predictors and observed labels.
    # Remove patient IDs and leakage columns before running this script.
    # If preprocessing is needed, fit encoders/imputers on training rows only.
    data = pd.read_csv(cfg.csv_path)
    output_col = METADATA["output_col"]
    indices = stratified_split_indices(
        data[output_col], train_n=cfg.train_n, val_n=cfg.val_n,
        random_state=cfg.data_split_seed,
    )
    train_df = data.iloc[indices["train"]].reset_index(drop=True)
    val_df = data.iloc[indices["val"]].reset_index(drop=True)
    test_df = data.iloc[indices["test"]].reset_index(drop=True)

    # 3. Export your key before running: export my_OPENAI_API_KEY="your-key"
    # Change the model name and base URL for another compatible API provider.
    agent = APIAgent(
        api_key=os.environ[cfg.api_key_env_var],
        base_url=cfg.base_url,
        model_name=cfg.model_name,
        temperature=cfg.temperature,
        generation_kwargs={"max_tokens": cfg.max_tokens, "top_p": 1.0, "seed": cfg.model_seed},
    )

    # 4. Train using training and validation rows only. API calls incur costs.
    # For exact LLM thresholds, use train_method="exact_tree", de_config=None.
    trainer = Trainer(
        agent=agent,
        data_config=METADATA,
        train_df=train_df,
        val_df=val_df,
        train_method=cfg.train_method,
        update_n=cfg.update_n,
        batch_size=cfg.batch_size,
        misclassified_top_k=cfg.misclassified_top_k,
        return_weights=cfg.return_weights,
        random_state=cfg.model_seed,
        de_config=({"maxiter": 3000, "tol": 1e-4, "seed": cfg.model_seed}
                   if cfg.train_method == "interval_tree" else None),
        output_dir=cfg.output_dir,
        resume=cfg.resume,  # Use a new folder for a new experiment.
    )
    tree = trainer.fit()
    print(tree.show())
    print(tree.explain())

    # 5. Evaluate the test rows after the final tree has been selected.
    performance = evaluate(tree, test_df, output_col)
    print("Test performance:", performance)
    print(pd.DataFrame(evaluate_per_class(tree, test_df, output_col)))
    trainer.logger.save_result({
        "dataset_id": Path(cfg.csv_path).stem,
        "train_performance": evaluate(tree, train_df, output_col),
        "validation_performance": evaluate(tree, val_df, output_col),
        "llm_performance": performance,
        "final_weights": tree.show(),
        "rationale": tree.explain(),
    })
    print(f"Results and training history saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()
