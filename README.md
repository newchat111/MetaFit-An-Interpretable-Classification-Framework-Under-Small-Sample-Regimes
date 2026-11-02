# MetaFit

LLM-guided interpretable decision-tree learning. For a worked example, see
[the example notebook](example/example.ipynb). To replicate our experiments, see [README](exp/README.md)  

## Installation


## Quick start: use your own dataset

Run the following blocks in order. Replace the CSV paths, target column,
dataset descriptions, and model name with your own values. The CSVs should
contain numeric features with missing values handled in advance, and use the
same columns and label encoding. Keep the test set separate from training and
validation.

### 1. Load and split the data

```python
import pandas as pd
from metafit.utils.process import stratified_split_indices

output_col = "target"  # Your label column.
development_df = pd.read_csv("development.csv")
test_df = pd.read_csv("test.csv")

# Sample 48 training rows and 32 validation rows, preserving class proportions.
indices = stratified_split_indices(
    development_df[output_col], train_n=48, val_n=32, random_state=0
)
train_df = development_df.iloc[indices["train"]].reset_index(drop=True)
val_df = development_df.iloc[indices["val"]].reset_index(drop=True)
```

Adjust the sample counts to fit your dataset. Each class must have enough rows
for every nonempty split. Any remaining development rows are unused here.

### 2. Describe the task

These descriptions give the LLM context about your data.

```python
metadata = {
    "task": "classification",
    "output_col": output_col,
    "role_description": "You are an expert in the domain of this classification task.",
    "context_description": (
        "<Explain what each row represents and what each target label means.>\n"
        "<Describe each feature, including its units or encoded values.>"
    ),
}
```

### 3. Connect a model and configure training

Set the API key, endpoint URL, and model explicitly below. The key is read from
your environment. For another OpenAI-compatible provider, replace `base_url`
and use that provider's API key and model name.

```python
import os
from metafit.agents import APIAgent
from metafit.trainer import Trainer


agent = APIAgent(
    api_key="<your-api-key>", #Replace with your api key
    base_url="<provider's API URL>",  # Replace with your provider's API URL.
    model_name="<model-name>", #Replace with the model name (we used deepseek-v4-pro in our experiments)
)

trainer = Trainer(
    agent=agent,
    data_config=metadata,
    train_df=train_df,
    val_df=val_df,
    train_method="exact_tree",  # Use the numeric thresholds proposed by the LLM.
    update_n=3,                 # Number of model updates.
    batch_size=15,              # Labeled examples shown per update.
    return_weights="best",     # Return the highest-scoring candidate.
    output_dir="runs/quickstart",
)
```

This example uses exact thresholds. The `interval_tree` method instead optimizes
threshold ranges and requires a `de_config`. By default, candidate selection uses
100 bootstrap validation resamples per candidate. Use a new `output_dir` when
changing the data or training settings, since training resumes by default.

### 4. Train, inspect, and evaluate

```python
from metafit.utils.eval import evaluate

# This makes model API calls and may take a few minutes.
tree = trainer.fit()
print(tree.show())
print(tree.rationale)

print(evaluate(tree, test_df, output_col))
```

Optionally save a tree diagram:

```python
fig = tree.show_fig("runs/quickstart/tree")
```

This saves `tree.png`, `tree.svg`, and `tree_editable.svg` in `runs/quickstart/`.


