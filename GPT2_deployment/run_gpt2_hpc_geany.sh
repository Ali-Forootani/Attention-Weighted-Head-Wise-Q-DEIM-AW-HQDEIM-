#!/bin/bash -l
#SBATCH -J gpt2_kv_W64
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-2%3

#SBATCH -D /u/alfo/DeepKoopNet_kv/
#SBATCH -o /u/alfo/DeepKoopNet_kv/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/DeepKoopNet_kv/logs/%x-%A_%a.err

set -euo pipefail

# ============================================================
# Frozen pretrained GPT-2 / tight-budget KV-cache benchmark
# SLURM version for the Geany L40S GPU partition.
#
# IMPORTANT:
#   GPT-2 is PRETRAINED and FROZEN. There is NO Stage-1 training
#   and NO reference_best.pt checkpoint.
#
#   Each SLURM array task handles one random seed:
#       task 0 -> seed 12
#       task 1 -> seed 122
#       task 2 -> seed 1254
#
#   The seed mainly affects stochastic cache policies such as
#   random. Deterministic methods should reproduce across seeds.
#
#   For every seed, evaluate the SAME frozen GPT-2 on:
#       novel, scientific, wikipedia, news, code
#
#   Fixed recent window:
#       W = 64
#
#   Tight historical budgets, evaluated in ONE Python invocation
#   per dataset using --sweep_m:
#       M = {5, 6, 7, 8}
#
#   Sequence length:
#       T = 384 GPT-2 BPE tokens
#
#   Adaptive AW-HQDEIM:
#       epsilon  = 0.01
#       min rank = 1
#       M_max    = current M from sweep
# ============================================================


# ============================================================
# Environment
# ============================================================

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true

source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TOKENIZERS_PARALLELISM=false

# Hugging Face cache. Override at submission if desired, e.g.
#   sbatch --export=ALL,HF_HOME=/some/shared/cache run_gpt2_hpc.sh
export HF_HOME="${HF_HOME:-/u/alfo/.cache/huggingface}"

# Optional: export HF_TOKEN in your shell before sbatch if you want
# authenticated Hugging Face Hub downloads. Do NOT hard-code it here.


# ============================================================
# Main paths
# ============================================================

# Best default: submit this job from the GPT2_deployment directory:
#
#   cd /path/to/GPT2_deployment
#   sbatch run_gpt2_hpc.sh
#
# SLURM_SUBMIT_DIR then points to the directory containing the Python
# file and the five *.txt corpora. You can override WORKDIR with:
#   sbatch --export=ALL,WORKDIR=/u/alfo/.../GPT2_deployment run_gpt2_hpc.sh
WORKDIR="${WORKDIR:-${SLURM_SUBMIT_DIR:-/u/alfo/DeepKoopNet_kv/GPT2_deployment}}"

PYTHON_FILE="${PYTHON_FILE:-${WORKDIR}/qdeim_kv_cache_comparison_gpt2.py}"
MODEL_NAME="${MODEL_NAME:-openai-community/gpt2}"

FILES=(
    "${WORKDIR}/novel.txt"
    "${WORKDIR}/scientific.txt"
    "${WORKDIR}/wikipedia.txt"
    "${WORKDIR}/news.txt"
    "${WORKDIR}/code.txt"
)

ROOT_DIR="${ROOT_DIR:-${WORKDIR}/results_gpt2_W64_adaptive_study}"

# The #SBATCH log directory must already exist before sbatch starts.
# This mkdir is still useful for experiment-local files.
mkdir -p "${WORKDIR}/logs" "${ROOT_DIR}"


# ============================================================
# Sanity checks
# ============================================================

if [[ ! -f "${PYTHON_FILE}" ]]; then
    echo "ERROR: Python file not found:" >&2
    echo "       ${PYTHON_FILE}" >&2
    exit 1
fi

for FILE in "${FILES[@]}"; do
    if [[ ! -f "${FILE}" ]]; then
        echo "ERROR: Dataset not found:" >&2
        echo "       ${FILE}" >&2
        exit 1
    fi
done


# ============================================================
# Experiment grid: one seed per SLURM array task
# ============================================================

SEEDS=(
    12
    122
    1254
)

NUM_SEEDS=${#SEEDS[@]}
IDX=${SLURM_ARRAY_TASK_ID}

if (( IDX < 0 || IDX >= NUM_SEEDS )); then
    echo "ERROR: Invalid SLURM_ARRAY_TASK_ID=${IDX}" >&2
    exit 1
fi

SEED=${SEEDS[$IDX]}


# ============================================================
# KV-cache methods
# ============================================================

METHODS="full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"


# ============================================================
# Benchmark settings
# ============================================================

W="${W:-64}"
M_VALUES="${M_VALUES:-5,6,7,8}"
BLOCK_SIZE="${BLOCK_SIZE:-384}"
BATCH_SIZE="${BATCH_SIZE:-1}"

# 0 = use the entire tokenized corpus. This controls tokenization only;
# evaluation length is controlled separately by EVAL_MAX_BATCHES.
MAX_TOKENS="${MAX_TOKENS:-0}"

# For a first L40S study, 8 blocks/dataset is a reasonable default.
# Override without editing the script, for example:
#   sbatch --export=ALL,EVAL_MAX_BATCHES=16 run_gpt2_hpc.sh
# Set 0 to evaluate every available validation block.
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-8}"

ADAPTIVE_EPS="${ADAPTIVE_EPS:-0.01}"
ADAPTIVE_MIN_RANK="${ADAPTIVE_MIN_RANK:-1}"

# float32 is the conservative reproducibility default. On L40S you can
# test DTYPE=float16 or bfloat16 later if desired. The Q-DEIM SVD code
# internally promotes its snapshot matrices to float32.
DTYPE="${DTYPE:-float32}"

# If GPT-2 has already been cached on the cluster and compute nodes do
# not have internet access, submit with LOCAL_ONLY=1.
LOCAL_ONLY="${LOCAL_ONLY:-0}"


# ============================================================
# FORCE behavior
#
# Default: finished dataset/seed CSVs are skipped.
# To rerun everything:
#   sbatch --export=ALL,FORCE=1 run_gpt2_hpc.sh
# ============================================================

FORCE="${FORCE:-0}"


# ============================================================
# Information
# ============================================================

echo
echo "============================================================"
echo "Frozen GPT-2 KV-cache benchmark"
echo "============================================================"
echo
echo "SLURM Job ID       = ${SLURM_JOB_ID}"
echo "SLURM Array Job ID = ${SLURM_ARRAY_JOB_ID}"
echo "Array Task ID      = ${SLURM_ARRAY_TASK_ID}"
echo
echo "Node               = ${SLURM_NODELIST}"
echo "GPU                = ${CUDA_VISIBLE_DEVICES:-unset}"
echo
echo "Workdir            = ${WORKDIR}"
echo "Python file        = ${PYTHON_FILE}"
echo "HF model           = ${MODEL_NAME}"
echo "HF cache           = ${HF_HOME}"
echo "Seed               = ${SEED}"
echo
echo "Datasets:"
for FILE in "${FILES[@]}"; do
    echo "    ${FILE}"
done
echo
echo "W                  = ${W}"
echo "M sweep            = ${M_VALUES}"
echo "Block size         = ${BLOCK_SIZE}"
echo "Batch size         = ${BATCH_SIZE}"
echo "Eval max batches   = ${EVAL_MAX_BATCHES}"
echo "Max corpus tokens  = ${MAX_TOKENS}"
echo "Adaptive epsilon   = ${ADAPTIVE_EPS}"
echo "Adaptive min rank  = ${ADAPTIVE_MIN_RANK}"
echo "dtype              = ${DTYPE}"
echo "Local HF only      = ${LOCAL_ONLY}"
echo "FORCE              = ${FORCE}"
echo
echo "Methods:"
echo "    ${METHODS}"
echo
echo "Output root:"
echo "    ${ROOT_DIR}"
echo "============================================================"

nvidia-smi || true

# Make sure PyTorch sees the allocated GPU before launching the long runs.
python - <<'PY'
import torch
print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    raise SystemExit("ERROR: PyTorch does not see a CUDA GPU")
PY


# ============================================================
# Cross-domain evaluation
#
# One Python process per dataset. --sweep_m evaluates M=5,6,7,8
# without reloading GPT-2 four separate times.
# ============================================================

for FILE in "${FILES[@]}"; do

    NAME=$(basename "${FILE}" .txt)

    OUTDIR="${ROOT_DIR}/seed_${SEED}/${NAME}"
    CSV="${OUTDIR}/kv_cache_comparison.csv"

    # --------------------------------------------------------
    # Skip completed dataset/seed result unless FORCE=1
    # --------------------------------------------------------
    if [[ -f "${CSV}" && "${FORCE}" != "1" ]]; then
        echo
        echo "============================================================"
        echo "[GPT-2 EVALUATION]"
        echo "Dataset = ${NAME}"
        echo "Seed    = ${SEED}"
        echo "Result already exists -> SKIP"
        echo "${CSV}"
        echo "============================================================"
        continue
    fi

    mkdir -p "${OUTDIR}"

    echo
    echo "============================================================"
    echo "[GPT-2 EVALUATION]"
    echo "Dataset    = ${NAME}"
    echo "Text file  = ${FILE}"
    echo "Seed       = ${SEED}"
    echo "Model      = ${MODEL_NAME}"
    echo "W          = ${W}"
    echo "M sweep    = ${M_VALUES}"
    echo "T          = ${BLOCK_SIZE}"
    echo "Output     = ${OUTDIR}"
    echo "============================================================"

    CMD=(
        srun python "${PYTHON_FILE}"
        --model_name "${MODEL_NAME}"
        --text_file "${FILE}"
        --max_tokens "${MAX_TOKENS}"
        --block_size "${BLOCK_SIZE}"
        --batch_size "${BATCH_SIZE}"
        --methods "${METHODS}"
        --local_window "${W}"
        --historical_budget 5
        --sweep_m "${M_VALUES}"
        --adaptive_rom_eps "${ADAPTIVE_EPS}"
        --adaptive_min_rank "${ADAPTIVE_MIN_RANK}"
        --eval_max_batches "${EVAL_MAX_BATCHES}"
        --report_length "${BLOCK_SIZE}"
        --dtype "${DTYPE}"
        --seed "${SEED}"
        --save_dir "${OUTDIR}"
        --compare
        --skip_generation
        --no_plot
    )

    if [[ "${LOCAL_ONLY}" == "1" ]]; then
        CMD+=(--local_files_only)
    fi

    "${CMD[@]}" 2>&1 | tee "${OUTDIR}/evaluation.log"

    # --------------------------------------------------------
    # Make sure expected CSV was produced
    # --------------------------------------------------------
    if [[ ! -f "${CSV}" ]]; then
        echo
        echo "ERROR: Evaluation completed but expected CSV was not found:" >&2
        echo "       ${CSV}" >&2
        exit 1
    fi

    echo
    echo "------------------------------------------------------------"
    echo "Evaluation completed successfully"
    echo "Dataset = ${NAME}"
    echo "Seed    = ${SEED}"
    echo "CSV     = ${CSV}"
    echo "------------------------------------------------------------"

done


# ============================================================
# Finished this seed
# ============================================================

echo
echo "============================================================"
echo "SLURM ARRAY TASK FINISHED"
echo "============================================================"
echo
echo "Array task = ${SLURM_ARRAY_TASK_ID}"
echo "Seed       = ${SEED}"
echo
echo "Results:"
echo "    ${ROOT_DIR}/seed_${SEED}/novel/"
echo "    ${ROOT_DIR}/seed_${SEED}/scientific/"
echo "    ${ROOT_DIR}/seed_${SEED}/wikipedia/"
echo "    ${ROOT_DIR}/seed_${SEED}/news/"
echo "    ${ROOT_DIR}/seed_${SEED}/code/"
echo
echo "============================================================"
