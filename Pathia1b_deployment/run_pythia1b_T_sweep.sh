#!/bin/bash

set -e

MODEL="EleutherAI/pythia-1b"
SCRIPT="qdeim_kv_cache_comparison_pythia1b.py"

DATASETS=("novel" "scientific" "wikipedia" "news" "code")
SEEDS=(12 122 1254)
T_VALUES=(384 768 1024)

LOCAL_WINDOW=64
HISTORICAL_BUDGET=32

MAX_TOKENS=32768
BATCH_SIZE=1
EVAL_MAX_BATCHES=1

ADAPTIVE_ROM_EPS=0.01
ADAPTIVE_MIN_RANK=1

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"

PYTHIA_MAX_SEQ_LEN=2048

OUTPUT_ROOT="results_pythia1b_T_sweep"
mkdir -p "${OUTPUT_ROOT}"

echo "============================================================"
echo " Pythia-1B KV-cache sequence-length sweep"
echo "============================================================"
echo "Model              : ${MODEL}"
echo "Datasets           : ${DATASETS[*]}"
echo "Seeds              : ${SEEDS[*]}"
echo "T values           : ${T_VALUES[*]}"
echo "Local window W     : ${LOCAL_WINDOW}"
echo "Historical budget M: ${HISTORICAL_BUDGET}"
echo "Max tokens         : ${MAX_TOKENS}"
echo "Eval max batches   : ${EVAL_MAX_BATCHES}"
echo "Methods            : ${METHODS}"
echo "Output root        : ${OUTPUT_ROOT}"
echo "============================================================"
echo

RUN_ID=0
TOTAL_RUNS=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#T_VALUES[@]}))

for T in "${T_VALUES[@]}"
do
    if [ "${T}" -gt "${PYTHIA_MAX_SEQ_LEN}" ]; then
        echo "ERROR: T=${T} exceeds Pythia-1B maximum context length ${PYTHIA_MAX_SEQ_LEN}"
        exit 1
    fi

    if [ "${T}" -le "${LOCAL_WINDOW}" ]; then
        echo "ERROR: T=${T} must be larger than W=${LOCAL_WINDOW}"
        exit 1
    fi

    for DATASET in "${DATASETS[@]}"
    do
        TEXT_FILE="${DATASET}.txt"

        if [ ! -f "${TEXT_FILE}" ]; then
            echo "ERROR: Dataset file not found: ${TEXT_FILE}"
            exit 1
        fi

        for SEED in "${SEEDS[@]}"
        do
            RUN_ID=$((RUN_ID + 1))

            SAVE_DIR="${OUTPUT_ROOT}/T${T}/${DATASET}/seed${SEED}/M${HISTORICAL_BUDGET}"
            mkdir -p "${SAVE_DIR}"
            LOG_FILE="${SAVE_DIR}/run.log"

            echo
            echo "============================================================"
            echo "[RUN ${RUN_ID}/${TOTAL_RUNS}]"
            echo "Dataset : ${DATASET}"
            echo "Seed    : ${SEED}"
            echo "T       : ${T}"
            echo "W       : ${LOCAL_WINDOW}"
            echo "M       : ${HISTORICAL_BUDGET}"
            echo "Output  : ${SAVE_DIR}"
            echo "============================================================"
            echo

            python "${SCRIPT}" \
                --model_name "${MODEL}" \
                --text_file "${TEXT_FILE}" \
                --max_tokens "${MAX_TOKENS}" \
                --methods "${METHODS}" \
                --block_size "${T}" \
                --batch_size "${BATCH_SIZE}" \
                --local_window "${LOCAL_WINDOW}" \
                --historical_budget "${HISTORICAL_BUDGET}" \
                --adaptive_rom_eps "${ADAPTIVE_ROM_EPS}" \
                --adaptive_min_rank "${ADAPTIVE_MIN_RANK}" \
                --eval_max_batches "${EVAL_MAX_BATCHES}" \
                --report_length "${T}" \
                --seed "${SEED}" \
                --cpu \
                --compare \
                --skip_generation \
                --no_plot \
                --save_dir "${SAVE_DIR}" \
                2>&1 | tee "${LOG_FILE}"

            STATUS=${PIPESTATUS[0]}

            if [ ${STATUS} -ne 0 ]; then
                echo "ERROR: Run failed for dataset=${DATASET}, seed=${SEED}, T=${T}"
                echo "Log: ${LOG_FILE}"
                exit ${STATUS}
            fi
        done
    done
done

echo
echo "============================================================"
echo " ALL PYTHIA-1B T-SWEEP EXPERIMENTS COMPLETED SUCCESSFULLY"
echo "============================================================"
echo "Total runs : ${TOTAL_RUNS}"
echo "Results    : ${OUTPUT_ROOT}"
echo "============================================================"
