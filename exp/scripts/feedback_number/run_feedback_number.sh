#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

DATA_SPLIT_SEED=114514
MODEL_SEEDS=(0 1 2)
FEEDBACK_NUMBERS=(0 2 4 6 8 10 15 30)
STATUS=0

# total_n train_n val_n
# Every train_n:val_n pair uses the requested 3:2 development-set ratio.
CONFIGS=(
    "60 36 24"
    "80 48 32"
    "100 60 40"
)

for config in "${CONFIGS[@]}"; do
    read -r total_n train_n val_n <<< "${config}"
    train_method=exact_tree
    if [[ "${total_n}" == "100" ]]; then
        train_method=interval_tree
    fi
    for feedback_number in "${FEEDBACK_NUMBERS[@]}"; do
        for model_seed in "${MODEL_SEEDS[@]}"; do
            python exp/exp.py \
                --dataset_id "${DATASET_IDS:-all}" \
                --data_path "${DATA_PATH:-data/uci}" \
                --parallel_processes "${PARALLEL_PROCESSES:-12}" \
                --base_url "${BASE_URL:-https://api.deepseek.com}" \
                --train_n "${train_n}" \
                --val_n "${val_n}" \
                --model_name deepseek-v4-pro \
                --generation_kwargs "{\"max_tokens\":200000,\"top_p\":1.0,\"seed\":${model_seed}}" \
                --api_key_env_var "${API_KEY_ENV_VAR:-my_OPENAI_API_KEY}" \
                --train_method "${train_method}" \
                --de_config "{\"maxiter\":3000,\"tol\":0.0001,\"polish\":true,\"popsize\":15,\"seed\":${model_seed}}" \
                --batch_size 15 \
                --update_n 9 \
                --stratify_batches true \
                --misclassified_top_k "${feedback_number}" \
                --bootstrap_selection_sample_size "${val_n}" \
                --bootstrap_selection_iterations 100 \
                --return_weights llm_polish \
                --regularizer_candidate_count 5 \
                --output_dir "exp/runs/official_v2/feedback_number/n_${total_n}/feedback_${feedback_number}/model_seed${model_seed}" \
                --data_split_seed "${DATA_SPLIT_SEED}" \
                --model_seed "${model_seed}" || STATUS=1
        done
    done
done

exit "${STATUS}"
