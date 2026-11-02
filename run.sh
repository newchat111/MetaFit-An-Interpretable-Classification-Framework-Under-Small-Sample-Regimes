#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")"

# Edit metadata.py and the CSV path below before running: bash run.sh
# Set your API key in the terminal: export my_OPENAI_API_KEY="your-key"
exec python run.py \
    --csv_path "<your_dataset.csv>" \
    --output_dir "outputs/my_dataset" \
    --train_n 60 \
    --val_n 40 \
    --model_name "deepseek-v4-pro" \
    --base_url "https://api.deepseek.com" \
    --api_key_env_var "my_OPENAI_API_KEY" \
    --train_method interval_tree \
    --update_n 9 \
    --batch_size 15 \
    --misclassified_top_k 10 \
    --return_weights llm_polish \
    --data_split_seed 114514 \
    --model_seed 0 \
    --resume true \
    "$@"
