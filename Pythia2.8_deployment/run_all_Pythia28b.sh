#!/bin/bash

# ============================================================
# Pythia-2.8B KV-cache benchmark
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
#   EleutherAI/pythia-2.8b
#
# Scientific comparison:
#   All evaluation settings are kept identical to Pythia-1B.
#   Only the pretrained model size is changed.
# ============================================================

set -e

# ------------------------------------------------------------
# Model and Python script
# ------------------------------------------------------------

MODEL="EleutherAI/pythia-2.8b"

SCRIPT="qdeim_kv_cache_comparison_pythia28b.py"


# ------------------------------------------------------------
# Datasets
# ------------------------------------------------------------

DATASETS=(
    "novel"
    "scientific"
    "wikipedia"
    "news"
    "code"
)


# ------------------------------------------------------------
# Random seeds
# ------------------------------------------------------------

SEEDS=(
    12
    122
    1254
)


# ------------------------------------------------------------
# Historical KV budgets
# ------------------------------------------------------------

M_VALUES=(
    8
    16
    32
)


# ------------------------------------------------------------
# Main evaluation settings
#
# IMPORTANT:
# These are intentionally identical to the Pythia-1B benchmark
# so that model size is the only experimental factor changed.
# ------------------------------------------------------------

MAX_TOKENS=4096
BLOCK_SIZE=192
BATCH_SIZE=1
LOCAL_WINDOW=64
EVAL_MAX_BATCHES=2
REPORT_LENGTH=192


# ------------------------------------------------------------
# Adaptive AW-HQDEIM settings
# ------------------------------------------------------------

ADAPTIVE_ROM_EPS=0.01
ADAPTIVE_MIN_RANK=1


# ------------------------------------------------------------
# KV-cache methods
# ------------------------------------------------------------

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"


# ------------------------------------------------------------
# Output root
# ------------------------------------------------------------

OUTPUT_ROOT="results_pythia28b_complete"

mkdir -p "${OUTPUT_ROOT}"


# ------------------------------------------------------------
# Check that Python benchmark script exists
# ------------------------------------------------------------

if [ ! -f "${SCRIPT}" ]; then
    echo
    echo "ERROR: Python benchmark script not found:"
    echo "       ${SCRIPT}"
    echo
    exit 1
fi


# ------------------------------------------------------------
# Check all datasets before starting 45 experiments
# ------------------------------------------------------------

for DATASET in "${DATASETS[@]}"
do
    TEXT_FILE="${DATASET}.txt"

    if [ ! -f "${TEXT_FILE}" ]; then
        echo
        echo "ERROR: Dataset file not found:"
        echo "       ${TEXT_FILE}"
        echo
        exit 1
    fi
done


# ------------------------------------------------------------
# Total number of experiments
#
# IMPORTANT:
# $(( ... )) is Bash arithmetic expansion.
# ------------------------------------------------------------

RUN_ID=0

TOTAL_RUNS=$((
    ${#DATASETS[@]} *
    ${#SEEDS[@]} *
    ${#M_VALUES[@]}
))


# ------------------------------------------------------------
# Benchmark information
# ------------------------------------------------------------

echo "============================================================"
echo " Pythia-2.8B KV-cache benchmark"
echo "============================================================"
echo "Model              : ${MODEL}"
echo "Script             : ${SCRIPT}"
echo "Datasets           : ${DATASETS[*]}"
echo "Seeds              : ${SEEDS[*]}"
echo "M values           : ${M_VALUES[*]}"
echo "Block size         : ${BLOCK_SIZE}"
echo "Batch size         : ${BATCH_SIZE}"
echo "Local window W     : ${LOCAL_WINDOW}"
echo "Max tokens         : ${MAX_TOKENS}"
echo "Eval max batches   : ${EVAL_MAX_BATCHES}"
echo "Report length      : ${REPORT_LENGTH}"
echo "Adaptive ROM eps   : ${ADAPTIVE_ROM_EPS}"
echo "Adaptive min rank  : ${ADAPTIVE_MIN_RANK}"
echo "Methods            : ${METHODS}"
echo "Output root        : ${OUTPUT_ROOT}"
echo "Device             : CPU"
echo "Total runs         : ${TOTAL_RUNS}"
echo "============================================================"
echo


# ============================================================
# Main benchmark loop
# ============================================================

for DATASET in "${DATASETS[@]}"
do

    TEXT_FILE="${DATASET}.txt"

    for SEED in "${SEEDS[@]}"
    do

        for M in "${M_VALUES[@]}"
        do

            RUN_ID=$((RUN_ID + 1))


            # ------------------------------------------------
            # Output directory
            # ------------------------------------------------

            SAVE_DIR="${OUTPUT_ROOT}/${DATASET}/seed${SEED}/M${M}"

            mkdir -p "${SAVE_DIR}"


            # ------------------------------------------------
            # Log file
            # ------------------------------------------------

            LOG_FILE="${SAVE_DIR}/run.log"


            echo
            echo "============================================================"
            echo "[RUN ${RUN_ID}/${TOTAL_RUNS}]"
            echo "Model   : ${MODEL}"
            echo "Dataset : ${DATASET}"
            echo "Seed    : ${SEED}"
            echo "W       : ${LOCAL_WINDOW}"
            echo "M       : ${M}"
            echo "Output  : ${SAVE_DIR}"
            echo "============================================================"
            echo


            # =================================================
            # Run Pythia-2.8B benchmark
            # =================================================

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


            # ------------------------------------------------
            # Get Python exit status, not tee exit status
            # ------------------------------------------------

            STATUS=${PIPESTATUS[0]}


            if [ ${STATUS} -ne 0 ]; then

                echo
                echo "============================================================"
                echo "ERROR: Pythia-2.8B run failed"
                echo "============================================================"
                echo "Run     : ${RUN_ID}/${TOTAL_RUNS}"
                echo "Dataset : ${DATASET}"
                echo "Seed    : ${SEED}"
                echo "W       : ${LOCAL_WINDOW}"
                echo "M       : ${M}"
                echo "Log     : ${LOG_FILE}"
                echo "============================================================"

                exit ${STATUS}

            fi


            echo
            echo "------------------------------------------------------------"
            echo "Completed:"
            echo "  run     = ${RUN_ID}/${TOTAL_RUNS}"
            echo "  model   = Pythia-2.8B"
            echo "  dataset = ${DATASET}"
            echo "  seed    = ${SEED}"
            echo "  W       = ${LOCAL_WINDOW}"
            echo "  M       = ${M}"
            echo "------------------------------------------------------------"
            echo

        done

    done

done


# ============================================================
# Completed
# ============================================================

echo
echo "============================================================"
echo " ALL PYTHIA-2.8B EXPERIMENTS COMPLETED SUCCESSFULLY"
echo "============================================================"
echo "Model      : ${MODEL}"
echo "Total runs : ${TOTAL_RUNS}"
echo "Results    : ${OUTPUT_ROOT}"
echo "============================================================"
