#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# GPT-2 KV-cache benchmark: CPU laptop smoke test
#
# Purpose:
#   - verify the GPT-2 adapter
#   - exercise real cache eviction (block_size > W)
#   - run one small batch before moving to HPC
# ============================================================

PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT:-qdeim_kv_cache_comparison_gpt2.py}"
MODEL_NAME="${MODEL_NAME:-openai-community/gpt2}"
TEXT_FILE="${1:-novel.txt}"

W="${W:-64}"
M="${M:-5}"
BLOCK_SIZE="${BLOCK_SIZE:-96}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-1}"

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"

SAVE_DIR="results_gpt2_cpu_smoke/W${W}_M${M}"

mkdir -p "${SAVE_DIR}"

"${PYTHON}" "${SCRIPT}" \
  --model_name "${MODEL_NAME}" \
  --text_file "${TEXT_FILE}" \
  --max_tokens "${MAX_TOKENS}" \
  --block_size "${BLOCK_SIZE}" \
  --batch_size 1 \
  --methods "${METHODS}" \
  --local_window "${W}" \
  --historical_budget "${M}" \
  --adaptive_rom_eps 0.01 \
  --adaptive_min_rank 1 \
  --eval_max_batches "${EVAL_MAX_BATCHES}" \
  --report_length "${BLOCK_SIZE}" \
  --seed 12 \
  --save_dir "${SAVE_DIR}" \
  --compare \
  --skip_generation \
  --no_plot \
  --cpu \
  2>&1 | tee "${SAVE_DIR}/run.log"

echo
echo "CPU smoke test finished."
echo "Check:"
echo "  ${SAVE_DIR}/kv_cache_comparison.csv"
echo
echo "The 'full' row should have KL and logit MSE very close to zero."
