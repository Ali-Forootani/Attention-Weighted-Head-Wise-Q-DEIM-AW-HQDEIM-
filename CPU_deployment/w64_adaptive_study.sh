#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Fixed-W / tight-budget KV-cache benchmark
#
# Seeds:    12, 122, 1254
# Datasets: novel, scientific, wikipedia, news, code
# W:        64
# M:        5, 6, 7, 8
#
# Adaptive AW-HQDEIM:
#   epsilon = 0.01
#   min rank = 1
#   M_max = historical_budget
# ============================================================

PYTHON="${PYTHON:-python}"
SCRIPT="qdeim_kv_cache_comparison_adaptive_aw_hqdeim.py"

ROOT_DIR="results_W64_adaptive_study"

SEEDS=(12 122 1254)

DATASETS=(
    novel
    scientific
    wikipedia
    news
    code
)

MS=(5 6 7 8)

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"

W=64
ADAPTIVE_EPS=0.01
ADAPTIVE_MIN_RANK=1

mkdir -p "${ROOT_DIR}"

for SEED in "${SEEDS[@]}"
do
    CHECKPOINT="./results_qdeim_seed${SEED}_T384/reference_best.pt"

    echo "============================================================"
    echo "SEED: ${SEED}"
    echo "CHECKPOINT: ${CHECKPOINT}"
    echo "============================================================"

    # Safety check
    if [[ ! -f "${CHECKPOINT}" ]]; then
        echo "ERROR: checkpoint not found:"
        echo "  ${CHECKPOINT}"
        exit 1
    fi

    for DATASET in "${DATASETS[@]}"
    do
        TEXT_FILE="${DATASET}.txt"

        if [[ ! -f "${TEXT_FILE}" ]]; then
            echo "ERROR: dataset not found:"
            echo "  ${TEXT_FILE}"
            exit 1
        fi

        echo
        echo "------------------------------------------------------------"
        echo "DATASET: ${DATASET}"
        echo "SEED:    ${SEED}"
        echo "------------------------------------------------------------"

        for M in "${MS[@]}"
        do
            SAVE_DIR="${ROOT_DIR}/seed_${SEED}/${DATASET}/M${M}"

            mkdir -p "${SAVE_DIR}"

            echo
            echo "Running:"
            echo "  seed    = ${SEED}"
            echo "  dataset = ${DATASET}"
            echo "  W       = ${W}"
            echo "  M       = ${M}"
            echo "  output  = ${SAVE_DIR}"
            echo

            ${PYTHON} "${SCRIPT}" \
                --text_file "${TEXT_FILE}" \
                --checkpoint "${CHECKPOINT}" \
                --methods "${METHODS}" \
                --local_window "${W}" \
                --historical_budget "${M}" \
                --adaptive_rom_eps "${ADAPTIVE_EPS}" \
                --adaptive_min_rank "${ADAPTIVE_MIN_RANK}" \
                --seed "${SEED}" \
                --save_dir "${SAVE_DIR}" \
                --compare \
                --skip_generation \
                2>&1 | tee "${SAVE_DIR}/run.log"

        done
    done
done

echo
echo "============================================================"
echo "ALL REQUESTED EXPERIMENTS FINISHED"
echo "Results saved under:"
echo "  ${ROOT_DIR}/"
echo "============================================================"
