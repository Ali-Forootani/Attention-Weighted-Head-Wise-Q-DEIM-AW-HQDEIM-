#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Frozen pretrained GPT-2 / tight-budget KV-cache benchmark
#
# Model:    openai-community/gpt2 (fixed pretrained weights)
# Seeds:    12, 122, 1254
#           NOTE: seeds do NOT retrain GPT-2. They mainly give
#           repeated random-reservoir realizations.
# Datasets: novel, scientific, wikipedia, news, code
# W:        64
# M:        5, 6, 7, 8
# T:        384
#
# Adaptive AW-HQDEIM:
# epsilon = 0.01
# min rank = 1
# M_max = historical_budget
# ============================================================

PYTHON="${PYTHON:-python}"
SCRIPT="${SCRIPT:-qdeim_kv_cache_comparison_gpt2.py}"
MODEL_NAME="${MODEL_NAME:-openai-community/gpt2}"

ROOT_DIR="${ROOT_DIR:-results_gpt2_W64_adaptive_study}"

SEEDS=(12 122 1254)
DATASETS=(novel scientific wikipedia news code)
MS=(5 6 7 8)

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"

W="${W:-64}"
BLOCK_SIZE="${BLOCK_SIZE:-384}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-8}"  # set 0 to evaluate all validation blocks
MAX_TOKENS="${MAX_TOKENS:-0}"              # set >0 to cap each tokenized corpus
ADAPTIVE_EPS="${ADAPTIVE_EPS:-0.01}"
ADAPTIVE_MIN_RANK="${ADAPTIVE_MIN_RANK:-1}"
DTYPE="${DTYPE:-auto}"                      # auto / float32 / float16 / bfloat16

# If the cluster has no internet but GPT-2 is already cached, run:
#   LOCAL_ONLY_FLAG="--local_files_only" bash run_gpt2_hpc.sh
LOCAL_ONLY_FLAG="${LOCAL_ONLY_FLAG:-}"

mkdir -p "${ROOT_DIR}"

for SEED in "${SEEDS[@]}"
do
  echo "============================================================"
  echo "GPT-2 fixed pretrained model"
  echo "SEED: ${SEED}"
  echo "MODEL: ${MODEL_NAME}"
  echo "============================================================"

  for DATASET in "${DATASETS[@]}"
  do
    TEXT_FILE="${DATASET}.txt"

    if [[ ! -f "${TEXT_FILE}" ]]; then
      echo "ERROR: dataset not found: ${TEXT_FILE}"
      exit 1
    fi

    for M in "${MS[@]}"
    do
      SAVE_DIR="${ROOT_DIR}/seed_${SEED}/${DATASET}/M${M}"
      mkdir -p "${SAVE_DIR}"

      echo
      echo "------------------------------------------------------------"
      echo "dataset = ${DATASET}"
      echo "seed    = ${SEED}"
      echo "W       = ${W}"
      echo "M       = ${M}"
      echo "T       = ${BLOCK_SIZE}"
      echo "output  = ${SAVE_DIR}"
      echo "------------------------------------------------------------"

      CMD=(
        "${PYTHON}" "${SCRIPT}"
        --model_name "${MODEL_NAME}"
        --text_file "${TEXT_FILE}"
        --max_tokens "${MAX_TOKENS}"
        --block_size "${BLOCK_SIZE}"
        --batch_size "${BATCH_SIZE}"
        --methods "${METHODS}"
        --local_window "${W}"
        --historical_budget "${M}"
        --adaptive_rom_eps "${ADAPTIVE_EPS}"
        --adaptive_min_rank "${ADAPTIVE_MIN_RANK}"
        --eval_max_batches "${EVAL_MAX_BATCHES}"
        --report_length "${BLOCK_SIZE}"
        --dtype "${DTYPE}"
        --seed "${SEED}"
        --save_dir "${SAVE_DIR}"
        --compare
        --skip_generation
        --no_plot
      )

      if [[ -n "${LOCAL_ONLY_FLAG}" ]]; then
        CMD+=("${LOCAL_ONLY_FLAG}")
      fi

      "${CMD[@]}" 2>&1 | tee "${SAVE_DIR}/run.log"
    done
  done
done

echo
echo "============================================================"
echo "ALL GPT-2 EXPERIMENTS FINISHED"
echo "Results saved under:"
echo "  ${ROOT_DIR}/"
echo "============================================================"
