#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Frozen GPT-2 Medium KV-cache benchmark — CPU laptop version
# ============================================================
#
# PURPOSE
# -------
# Run the complete local CPU study sequentially (safe for a laptop):
#
#   Datasets:
#       novel, scientific, wikipedia, news, code
#
#   Seeds:
#       12, 122, 1254
#
#   Main fixed-budget sweep:
#       M = {5, 8, 16, 32}
#
#   Methods:
#       full
#       random
#       streamingllm
#       h2o
#       snapkv
#       qdeim_kv_headwise
#       aw_qdeim_kv_headwise
#       adaptive_aw_hqdeim
#
#   Adaptive epsilon sweep at M_max=32:
#       eps = {0.05, 0.02, 0.01, 0.005, 0.0025, 0.001}
#
#       methods = full, aw_qdeim_kv_headwise, adaptive_aw_hqdeim
#
# DEFAULT LAPTOP SETTINGS
# -----------------------
#       GPT-2 Medium   = openai-community/gpt2-medium
#       block size T   = 192
#       local window W = 64
#       batch size     = 1
#       eval batches   = 1
#       max tokens     = 8192
#       dtype          = float32
#
# The script is RESUMABLE. Existing kv_cache_comparison.csv files
# are skipped unless FORCE=1 is supplied.
#
# Examples:
#
#   Normal full run:
#       bash run_gpt2_medium_laptop_all_experiments.sh
#
#   Main M-sweep only:
#       RUN_EPS_SWEEP=0 bash run_gpt2_medium_laptop_all_experiments.sh
#
#   Epsilon sweep only:
#       RUN_MAIN_GRID=0 bash run_gpt2_medium_laptop_all_experiments.sh
#
#   Stronger evaluation (2 blocks instead of 1):
#       EVAL_MAX_BATCHES=2 bash run_gpt2_medium_laptop_all_experiments.sh
#
#   Rerun everything:
#       FORCE=1 bash run_gpt2_medium_laptop_all_experiments.sh
#
#   If GPT-2 Medium is already cached locally:
#       LOCAL_ONLY=1 bash run_gpt2_medium_laptop_all_experiments.sh
#
# ============================================================


# ============================================================
# 0. Paths and executable
# ============================================================

WORKDIR="${WORKDIR:-$(pwd)}"
PYTHON="${PYTHON:-python}"
PYTHON_FILE="${PYTHON_FILE:-${WORKDIR}/qdeim_kv_cache_comparison_gpt2_medium.py}"
MODEL_NAME="${MODEL_NAME:-openai-community/gpt2-medium}"

ROOT_DIR="${ROOT_DIR:-${WORKDIR}/results_gpt2_medium_laptop_complete}"
MAIN_ROOT="${ROOT_DIR}/main_M_sweep"
EPS_ROOT="${ROOT_DIR}/epsilon_sweep_M32"
LOG_ROOT="${ROOT_DIR}/logs"

mkdir -p "${MAIN_ROOT}" "${EPS_ROOT}" "${LOG_ROOT}"


# ============================================================
# 1. CPU/thread settings
# ============================================================

# Default to at most 8 CPU threads so the laptop remains usable.
# Override, for example:
#   THREADS=12 bash run_gpt2_medium_laptop_all_experiments.sh
if command -v nproc >/dev/null 2>&1; then
    AVAILABLE_CPUS=$(nproc)
else
    AVAILABLE_CPUS=8
fi

if (( AVAILABLE_CPUS < 8 )); then
    DEFAULT_THREADS=${AVAILABLE_CPUS}
else
    DEFAULT_THREADS=8
fi

THREADS="${THREADS:-${DEFAULT_THREADS}}"

export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export NUMEXPR_NUM_THREADS="${THREADS}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1

# Optional custom HF cache directory:
#   HF_HOME=/path/to/cache bash run_gpt2_medium_laptop_all_experiments.sh
if [[ -n "${HF_HOME:-}" ]]; then
    export HF_HOME
fi


# ============================================================
# 2. Experiment grid
# ============================================================

SEEDS=(
    12
    122
    1254
)

DATASETS=(
    novel
    scientific
    wikipedia
    news
    code
)

# Main comparison budget sweep.
M_VALUES="${M_VALUES:-5,8,16,32}"
BASE_M="${M_VALUES%%,*}"

# Epsilon sweep for adaptive AW-HQDEIM.
EPS_VALUES=(
    0.05
    0.02
    0.01
    0.005
    0.0025
    0.001
)

EPS_M="${EPS_M:-32}"


# ============================================================
# 3. Benchmark settings
# ============================================================

W="${W:-64}"
BLOCK_SIZE="${BLOCK_SIZE:-192}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-1}"
DTYPE="${DTYPE:-float32}"

ADAPTIVE_EPS="${ADAPTIVE_EPS:-0.01}"
ADAPTIVE_MIN_RANK="${ADAPTIVE_MIN_RANK:-1}"

METHODS_MAIN="${METHODS_MAIN:-full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim}"
METHODS_EPS="${METHODS_EPS:-full,aw_qdeim_kv_headwise,adaptive_aw_hqdeim}"

RUN_MAIN_GRID="${RUN_MAIN_GRID:-1}"
RUN_EPS_SWEEP="${RUN_EPS_SWEEP:-1}"
LOCAL_ONLY="${LOCAL_ONLY:-0}"
FORCE="${FORCE:-0}"


# ============================================================
# 4. Sanity checks
# ============================================================

if [[ ! -f "${PYTHON_FILE}" ]]; then
    echo "ERROR: Python benchmark not found:" >&2
    echo "       ${PYTHON_FILE}" >&2
    exit 1
fi

if (( BLOCK_SIZE <= W )); then
    echo "ERROR: BLOCK_SIZE must be larger than W." >&2
    echo "       BLOCK_SIZE=${BLOCK_SIZE}, W=${W}" >&2
    exit 1
fi

if (( THREADS < 1 )); then
    echo "ERROR: THREADS must be >= 1" >&2
    exit 1
fi

# Check datasets. Missing datasets are skipped instead of aborting the whole run.
FOUND_DATASET=0
for DATASET in "${DATASETS[@]}"; do
    FILE="${WORKDIR}/${DATASET}.txt"
    if [[ -f "${FILE}" ]]; then
        FOUND_DATASET=1
    else
        echo "WARNING: dataset missing; it will be skipped: ${FILE}" >&2
    fi
done

if [[ "${FOUND_DATASET}" != "1" ]]; then
    echo "ERROR: none of the requested datasets were found in ${WORKDIR}" >&2
    exit 1
fi

# Python/package sanity check.
"${PYTHON}" - <<'PY'
import sys
import torch
import transformers

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available (not used here):", torch.cuda.is_available())
PY


# ============================================================
# 5. Optionally cache GPT-2 Medium once before the long loop
# ============================================================

if [[ "${LOCAL_ONLY}" != "1" ]]; then
    echo
    echo "============================================================"
    echo "Caching/checking Hugging Face model once"
    echo "============================================================"

    MODEL_NAME_ENV="${MODEL_NAME}" "${PYTHON}" - <<'PY'
import os
from transformers import AutoTokenizer, AutoModelForCausalLM

name = os.environ["MODEL_NAME_ENV"]
print("model:", name)
AutoTokenizer.from_pretrained(name)
AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager")
print("Hugging Face model/tokenizer are available.")
PY
fi


# ============================================================
# 6. Information
# ============================================================

echo
echo "============================================================"
echo "GPT-2 Medium CPU laptop complete experiment"
echo "============================================================"
echo "Workdir             = ${WORKDIR}"
echo "Python file         = ${PYTHON_FILE}"
echo "HF model            = ${MODEL_NAME}"
echo "CPU threads         = ${THREADS}"
echo "T / block size      = ${BLOCK_SIZE}"
echo "W                    = ${W}"
echo "M sweep              = ${M_VALUES}"
echo "epsilon sweep M_max  = ${EPS_M}"
echo "eval max batches     = ${EVAL_MAX_BATCHES}"
echo "max corpus tokens    = ${MAX_TOKENS}"
echo "dtype                = ${DTYPE}"
echo "RUN_MAIN_GRID        = ${RUN_MAIN_GRID}"
echo "RUN_EPS_SWEEP        = ${RUN_EPS_SWEEP}"
echo "LOCAL_ONLY           = ${LOCAL_ONLY}"
echo "FORCE                = ${FORCE}"
echo "Results root         = ${ROOT_DIR}"
echo "============================================================"
echo


# ============================================================
# 7. Helper: build common flags
# ============================================================

COMMON_FLAGS=(
    --model_name "${MODEL_NAME}"
    --max_tokens "${MAX_TOKENS}"
    --block_size "${BLOCK_SIZE}"
    --batch_size "${BATCH_SIZE}"
    --local_window "${W}"
    --adaptive_min_rank "${ADAPTIVE_MIN_RANK}"
    --eval_max_batches "${EVAL_MAX_BATCHES}"
    --report_length "${BLOCK_SIZE}"
    --dtype "${DTYPE}"
    --cpu
    --compare
    --skip_generation
    --no_plot
)

if [[ "${LOCAL_ONLY}" == "1" ]]; then
    COMMON_FLAGS+=(--local_files_only)
fi


# ============================================================
# 8. MAIN STUDY
#
# 5 datasets x 3 seeds
# Each invocation uses --sweep_m 5,8,16,32, so GPT-2 Medium is loaded
# only once for each seed x dataset pair.
# ============================================================

if [[ "${RUN_MAIN_GRID}" == "1" ]]; then

    echo
    echo "############################################################"
    echo "# MAIN M-SWEEP"
    echo "############################################################"

    for SEED in "${SEEDS[@]}"; do
        for DATASET in "${DATASETS[@]}"; do

            TEXT_FILE="${WORKDIR}/${DATASET}.txt"

            if [[ ! -f "${TEXT_FILE}" ]]; then
                echo "[skip] missing dataset: ${TEXT_FILE}"
                continue
            fi

            OUTDIR="${MAIN_ROOT}/seed_${SEED}/${DATASET}"
            CSV="${OUTDIR}/kv_cache_comparison.csv"
            LOG="${LOG_ROOT}/main_seed${SEED}_${DATASET}.log"

            mkdir -p "${OUTDIR}"

            if [[ -f "${CSV}" && "${FORCE}" != "1" ]]; then
                echo "[skip] main grid already complete: seed=${SEED}, dataset=${DATASET}"
                continue
            fi

            echo
            echo "============================================================"
            echo "MAIN M-SWEEP"
            echo "seed       = ${SEED}"
            echo "dataset    = ${DATASET}"
            echo "M          = ${M_VALUES}"
            echo "T/W        = ${BLOCK_SIZE}/${W}"
            echo "output     = ${OUTDIR}"
            echo "============================================================"

            "${PYTHON}" "${PYTHON_FILE}" \
                --text_file "${TEXT_FILE}" \
                --methods "${METHODS_MAIN}" \
                --historical_budget "${BASE_M}" \
                --sweep_m "${M_VALUES}" \
                --adaptive_rom_eps "${ADAPTIVE_EPS}" \
                --seed "${SEED}" \
                --save_dir "${OUTDIR}" \
                "${COMMON_FLAGS[@]}" \
                2>&1 | tee "${LOG}"

            if [[ ! -f "${CSV}" ]]; then
                echo "ERROR: expected result not created: ${CSV}" >&2
                exit 1
            fi

        done
    done
fi


# ============================================================
# 9. ADAPTIVE EPSILON STUDY
#
# At fixed M_max=32, sweep:
#   eps = 0.05, 0.02, 0.01, 0.005, 0.0025, 0.001
#
# Run on every requested seed and dataset.
# ============================================================

if [[ "${RUN_EPS_SWEEP}" == "1" ]]; then

    echo
    echo "############################################################"
    echo "# ADAPTIVE EPSILON SWEEP"
    echo "############################################################"

    for SEED in "${SEEDS[@]}"; do
        for DATASET in "${DATASETS[@]}"; do

            TEXT_FILE="${WORKDIR}/${DATASET}.txt"

            if [[ ! -f "${TEXT_FILE}" ]]; then
                echo "[skip] missing dataset: ${TEXT_FILE}"
                continue
            fi

            for EPS in "${EPS_VALUES[@]}"; do

                EPS_TAG=$(printf '%s' "${EPS}" | tr '.' 'p')

                OUTDIR="${EPS_ROOT}/seed_${SEED}/${DATASET}/eps_${EPS_TAG}"
                CSV="${OUTDIR}/kv_cache_comparison.csv"
                LOG="${LOG_ROOT}/eps_seed${SEED}_${DATASET}_eps${EPS_TAG}.log"

                mkdir -p "${OUTDIR}"

                if [[ -f "${CSV}" && "${FORCE}" != "1" ]]; then
                    echo "[skip] epsilon run already complete: seed=${SEED}, dataset=${DATASET}, eps=${EPS}"
                    continue
                fi

                echo
                echo "============================================================"
                echo "EPSILON SWEEP"
                echo "seed       = ${SEED}"
                echo "dataset    = ${DATASET}"
                echo "M_max      = ${EPS_M}"
                echo "epsilon    = ${EPS}"
                echo "T/W        = ${BLOCK_SIZE}/${W}"
                echo "output     = ${OUTDIR}"
                echo "============================================================"

                "${PYTHON}" "${PYTHON_FILE}" \
                    --text_file "${TEXT_FILE}" \
                    --methods "${METHODS_EPS}" \
                    --historical_budget "${EPS_M}" \
                    --adaptive_rom_eps "${EPS}" \
                    --seed "${SEED}" \
                    --save_dir "${OUTDIR}" \
                    "${COMMON_FLAGS[@]}" \
                    2>&1 | tee "${LOG}"

                if [[ ! -f "${CSV}" ]]; then
                    echo "ERROR: expected result not created: ${CSV}" >&2
                    exit 1
                fi

            done
        done
    done
fi


# ============================================================
# 10. Merge all result CSVs into one convenience file
# ============================================================

MERGED_CSV="${ROOT_DIR}/all_results_merged.csv"

ROOT_DIR_ENV="${ROOT_DIR}" MERGED_CSV_ENV="${MERGED_CSV}" "${PYTHON}" - <<'PY'
import csv
import os
from pathlib import Path

root = Path(os.environ["ROOT_DIR_ENV"])
out = Path(os.environ["MERGED_CSV_ENV"])

csv_files = [p for p in root.rglob("kv_cache_comparison.csv") if p != out]

rows = []
fields = ["experiment_type", "seed_dir", "dataset_dir", "epsilon_dir", "source_csv"]

for path in sorted(csv_files):
    rel = path.relative_to(root)
    parts = rel.parts

    experiment_type = parts[0] if len(parts) > 0 else ""
    seed_dir = next((x for x in parts if x.startswith("seed_")), "")

    dataset_dir = ""
    epsilon_dir = ""
    if seed_dir in parts:
        i = parts.index(seed_dir)
        if i + 1 < len(parts):
            dataset_dir = parts[i + 1]
        if i + 2 < len(parts) and parts[i + 2].startswith("eps_"):
            epsilon_dir = parts[i + 2]

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            enriched = {
                "experiment_type": experiment_type,
                "seed_dir": seed_dir,
                "dataset_dir": dataset_dir,
                "epsilon_dir": epsilon_dir,
                "source_csv": str(rel),
            }
            enriched.update(row)
            rows.append(enriched)
            for key in enriched:
                if key not in fields:
                    fields.append(key)

if rows:
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Merged {len(csv_files)} CSV files -> {out}")
else:
    print("No result CSV files found to merge.")
PY


# ============================================================
# 11. Finished
# ============================================================

echo
echo "============================================================"
echo "ALL REQUESTED LAPTOP EXPERIMENTS FINISHED"
echo "============================================================"
echo "Results root:"
echo "  ${ROOT_DIR}"
echo
echo "Main M-sweep:"
echo "  ${MAIN_ROOT}"
echo
echo "Adaptive epsilon sweep:"
echo "  ${EPS_ROOT}"
echo
echo "Merged CSV:"
echo "  ${MERGED_CSV}"
echo "============================================================"