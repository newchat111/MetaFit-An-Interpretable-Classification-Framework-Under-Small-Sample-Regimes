#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

bash "${SCRIPT_DIR}/no_feedback/no_feedback.sh"
bash "${SCRIPT_DIR}/no_meta/no_meta.sh"
bash "${SCRIPT_DIR}/no_meta_feedback/no_meta_feedback.sh"
bash "${SCRIPT_DIR}/num_shots/run_num_shots.sh"
bash "${SCRIPT_DIR}/scalability/run_scalability.sh"
bash "${SCRIPT_DIR}/feedback_number/run_feedback_number.sh"
