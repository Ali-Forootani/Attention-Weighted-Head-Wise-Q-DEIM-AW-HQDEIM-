#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Full KV-cache benchmark from scratch
#
# Protocol:
#   Stage 1: train THREE reference GPTs on the novel corpus
#            (seeds 12, 122, 1254).
#   Stage 2: reuse those exact frozen GPT checkpoints on ALL
#            five text domains.
#   Stage 3: for each dataset/seed, calibrate W* from attention
#            and compare all 13 KV-cache methods.
#
# This preserves the "same GPT, different evaluation text"
# cross-domain robustness experiment.
# ============================================================

PYTHON="${PYTHON:-python}"
SCRIPT="qdeim_kv_cache_comparison_headwise_attention_weighted.py"

# The corpus used to train the reference GPTs.
TRAIN_FILE="novel.txt"

FILES=(
    "novel.txt"
    "scientific.txt"
    "wikipedia.txt"
    "news.txt"
    "code.txt"
)

SEEDS=(12 122 1254)

METHODS="full,sliding,random,uniform,streamingllm,h2o,snapkv,qdeim_k,qdeim_kv,acl_qdeim_kv,global_qdeim_kv,qdeim_kv_headwise,aw_qdeim_kv_headwise"

# Main cross-domain benchmark.
TAUS=(0.9)

# If later you want the full tau sweep, replace the previous line by:
# TAUS=(0.70 0.80 0.85 0.90 0.95)

M_VALUES="8,16,32,64"

# Reference GPT architecture/training settings.
D_MODEL=128
NUM_HEADS=4
NUM_LAYERS=4
BLOCK_SIZE=384
MAX_SEQ_LEN=1024
EPOCHS=10
BATCH_SIZE=16
LR="3e-4"

# Set FORCE=1 when launching the script if you want to rerun
# experiments whose output CSV already exists:
#   FORCE=1 bash main_comp_all_from_scratch.sh
FORCE="${FORCE:-0}"

# ------------------------------------------------------------
# Sanity checks
# ------------------------------------------------------------
if [[ ! -f "$SCRIPT" ]]; then
    echo "ERROR: Cannot find Python script: $SCRIPT"
    exit 1
fi

for FILE in "${FILES[@]}"; do
    if [[ ! -f "$FILE" ]]; then
        echo "ERROR: Cannot find dataset: $FILE"
        exit 1
    fi
done

echo "============================================================"
echo "KV-cache benchmark from scratch"
echo "Training corpus : $TRAIN_FILE"
echo "Seeds           : ${SEEDS[*]}"
echo "Datasets        : ${FILES[*]}"
echo "Tau values      : ${TAUS[*]}"
echo "M values        : $M_VALUES"
echo "============================================================"

# ============================================================
# STAGE 1 — Train the three reference GPTs from scratch
# ============================================================
for SEED in "${SEEDS[@]}"; do

    MODEL_DIR="results_qdeim_seed${SEED}_T384"
    CKPT="${MODEL_DIR}/reference_best.pt"

    if [[ -f "$CKPT" && "$FORCE" != "1" ]]; then
        echo "============================================================"
        echo "[TRAIN] Seed=${SEED}: checkpoint already exists -> SKIP"
        echo "        $CKPT"
        echo "============================================================"
        continue
    fi

    echo "============================================================"
    echo "[TRAIN] Reference GPT seed=${SEED}"
    echo "        corpus=${TRAIN_FILE}"
    echo "============================================================"

    mkdir -p "$MODEL_DIR"

    "$PYTHON" "$SCRIPT" \
        --text_file "$TRAIN_FILE" \
        --d_model "$D_MODEL" \
        --num_heads "$NUM_HEADS" \
        --num_layers "$NUM_LAYERS" \
        --block_size "$BLOCK_SIZE" \
        --max_seq_len "$MAX_SEQ_LEN" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --seed "$SEED" \
        --save_dir "$MODEL_DIR" \
        --skip_generation \
        2>&1 | tee "${MODEL_DIR}/training.log"

    if [[ ! -f "$CKPT" ]]; then
        echo "ERROR: Training finished but checkpoint was not created:"
        echo "       $CKPT"
        exit 1
    fi
done

# ============================================================
# STAGE 2 — Cross-domain all-13-method evaluation
# ============================================================
for TAU in "${TAUS[@]}"; do

    # Use 070, 080, ... in directory names.
    TAU_TAG=$(printf "%.2f" "$TAU" | tr -d '.')

    for FILE in "${FILES[@]}"; do

        NAME=$(basename "$FILE" .txt)

        for SEED in "${SEEDS[@]}"; do

            CKPT="results_qdeim_seed${SEED}_T384/reference_best.pt"
            OUTDIR="results_all13_${NAME}_seed${SEED}_tau${TAU_TAG}"
            CSV="${OUTDIR}/kv_cache_comparison.csv"

            if [[ ! -f "$CKPT" ]]; then
                echo "ERROR: Missing checkpoint: $CKPT"
                exit 1
            fi

            if [[ -f "$CSV" && "$FORCE" != "1" ]]; then
                echo "============================================================"
                echo "[EVAL] Dataset=${NAME} | Seed=${SEED} | tau=${TAU}"
                echo "       result already exists -> SKIP"
                echo "       $CSV"
                echo "============================================================"
                continue
            fi

            echo "============================================================"
            echo "[EVAL] Dataset=${NAME} | Seed=${SEED} | tau=${TAU}"
            echo "       checkpoint=${CKPT}"
            echo "============================================================"

            mkdir -p "$OUTDIR"

            "$PYTHON" "$SCRIPT" \
                --text_file "$FILE" \
                --checkpoint "$CKPT" \
                --block_size "$BLOCK_SIZE" \
                --batch_size "$BATCH_SIZE" \
                --seed "$SEED" \
                --save_dir "$OUTDIR" \
                --auto_select_window \
                --window_target_mass "$TAU" \
                --report_length "$BLOCK_SIZE" \
                --methods "$METHODS" \
                --sweep_m "$M_VALUES" \
                --compare \
                --skip_generation \
                2>&1 | tee "${OUTDIR}/evaluation.log"

        done
    done
done

echo
echo "============================================================"
echo "ALL REQUESTED EXPERIMENTS FINISHED"
echo "============================================================"
echo "Reference checkpoints:"
for SEED in "${SEEDS[@]}"; do
    echo "  results_qdeim_seed${SEED}_T384/reference_best.pt"
done
echo
echo "Evaluation folders follow:"
echo "  results_all13_<dataset>_seed<seed>_tau<tau>/"
echo "============================================================"
