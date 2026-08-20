#!/bin/bash

# ============================================================
# Pythia-1B KV-cache benchmark
#
# 5 datasets x 3 seeds x 3 historical budgets = 45 runs
#
# Datasets:
#   novel.txt
#   scientific.txt
#   wikipedia.txt
#   news.txt
#   code.txt
#
# Seeds:
#   12, 122, 1254
#
# Historical budgets:
#   M = 8, 16, 32
#
# Model:
#   EleutherAI/pythia-1b
# ============================================================

set -e

MODEL="EleutherAI/pythia-1b"

SCRIPT="qdeim_kv_cache_comparison_pythia1b.py"

DATASETS=(
    "novel"
    "scientific"
    "wikipedia"
    "news"
    "code"
)

SEEDS=(
    12
    122
    1254
)

M_VALUES=(
    8
    16
    32
)

# ------------------------------------------------------------
# Main evaluation settings
# ------------------------------------------------------------

MAX_TOKENS=4096
BLOCK_SIZE=192
BATCH_SIZE=1
LOCAL_WINDOW=64
EVAL_MAX_BATCHES=2
REPORT_LENGTH=192

ADAPTIVE_ROM_EPS=0.01
ADAPTIVE_MIN_RANK=1

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"

# ------------------------------------------------------------
# Output root
# ------------------------------------------------------------

OUTPUT_ROOT="results_pythia1b_complete"

mkdir -p "${OUTPUT_ROOT}"

echo "============================================================"
echo " Pythia-1B KV-cache benchmark"
echo "============================================================"
echo "Model              : ${MODEL}"
echo "Datasets           : ${DATASETS[*]}"
echo "Seeds              : ${SEEDS[*]}"
echo "M values           : ${M_VALUES[*]}"
echo "Block size         : ${BLOCK_SIZE}"
echo "Local window W     : ${LOCAL_WINDOW}"
echo "Max tokens         : ${MAX_TOKENS}"
echo "Eval max batches   : ${EVAL_MAX_BATCHES}"
echo "Methods            : ${METHODS}"
echo "Output root        : ${OUTPUT_ROOT}"
echo "============================================================"
echo


RUN_ID=0
TOTAL_RUNS=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#M_VALUES[@]}))


for DATASET in "${DATASETS[@]}"
do
    TEXT_FILE="${DATASET}.txt"

    # --------------------------------------------------------
    # Check that dataset exists
    # --------------------------------------------------------

    if [ ! -f "${TEXT_FILE}" ]; then
        echo
        echo "ERROR: Dataset file not found:"
        echo "       ${TEXT_FILE}"
        echo
        exit 1
    fi


    for SEED in "${SEEDS[@]}"
    do
        for M in "${M_VALUES[@]}"
        do
            RUN_ID=$((RUN_ID + 1))

            SAVE_DIR="${OUTPUT_ROOT}/${DATASET}/seed${SEED}/M${M}"

            mkdir -p "${SAVE_DIR}"

            LOG_FILE="${SAVE_DIR}/run.log"

            echo
            echo "============================================================"
            echo "[RUN ${RUN_ID}/${TOTAL_RUNS}]"
            echo "Dataset : ${DATASET}"
            echo "Seed    : ${SEED}"
            echo "W       : ${LOCAL_WINDOW}"
            echo "M       : ${M}"
            echo "Output  : ${SAVE_DIR}"
            echo "============================================================"
            echo


            python "${SCRIPT}" \
                --model_name "${MODEL}" \
                --text_file "${TEXT_FILE}" \
                --max_tokens "${MAX_TOKENS}" \
                --methods "${METHODS}" \
                --block_size "${BLOCK_SIZE}" \
                --batch_size "${BATCH_SIZE}" \
                --local_window "${LOCAL_WINDOW}" \
                --historical_budget "${M}" \
                --adaptive_rom_eps "${ADAPTIVE_ROM_EPS}" \
                --adaptive_min_rank "${ADAPTIVE_MIN_RANK}" \
                --eval_max_batches "${EVAL_MAX_BATCHES}" \
                --report_length "${REPORT_LENGTH}" \
                --seed "${SEED}" \
                --cpu \
                --compare \
                --skip_generation \
                --no_plot \
                --save_dir "${SAVE_DIR}" \
                2>&1 | tee "${LOG_FILE}"


            STATUS=${PIPESTATUS[0]}

            if [ ${STATUS} -ne 0 ]; then
                echo
                echo "============================================================"
                echo "ERROR: Run failed"
                echo "Dataset : ${DATASET}"
                echo "Seed    : ${SEED}"
                echo "M       : ${M}"
                echo "Log     : ${LOG_FILE}"
                echo "============================================================"
                exit ${STATUS}
            fi


            echo
            echo "------------------------------------------------------------"
            echo "Completed:"
            echo "  dataset = ${DATASET}"
            echo "  seed    = ${SEED}"
            echo "  M       = ${M}"
            echo "------------------------------------------------------------"

        done
    done
done


echo
echo "============================================================"
echo " ALL PYTHIA-1B EXPERIMENTS COMPLETED SUCCESSFULLY"
echo "============================================================"
echo "Total runs : ${TOTAL_RUNS}"
echo "Results    : ${OUTPUT_ROOT}"
echo "============================================================"
