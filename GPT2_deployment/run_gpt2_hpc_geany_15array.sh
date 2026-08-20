#!/bin/bash -l
#SBATCH -J gpt2_kv_W64
#SBATCH -p s.geany.gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=168:00:00
#SBATCH --array=0-14%15

#SBATCH -D /u/alfo/DeepKoopNet_KV/GPT2_deployment
#SBATCH -o /u/alfo/DeepKoopNet_KV/GPT2_deployment/logs/%x-%A_%a.out
#SBATCH -e /u/alfo/DeepKoopNet_KV/GPT2_deployment/logs/%x-%A_%a.err

set -euo pipefail

# ============================================================
# Frozen pretrained GPT-2 / tight-budget KV-cache benchmark
# Geany L40S GPU cluster
#
# Parallelization:
#   3 seeds x 5 datasets = 15 independent SLURM array tasks.
#
#   task  0 -> seed 12   / novel
#   task  1 -> seed 12   / scientific
#   task  2 -> seed 12   / wikipedia
#   task  3 -> seed 12   / news
#   task  4 -> seed 12   / code
#
#   task  5 -> seed 122  / novel
#   ...
#   task  9 -> seed 122  / code
#
#   task 10 -> seed 1254 / novel
#   ...
#   task 14 -> seed 1254 / code
#
# Each task gets ONE L40S GPU and evaluates:
#
#   frozen GPT-2
#   T = 384
#   W = 64
#   M = {5,6,7,8}
#
# Methods:
#   full
#   random
#   streamingllm
#   h2o
#   snapkv
#   qdeim_kv_headwise
#   aw_qdeim_kv_headwise
#   adaptive_aw_hqdeim
#
# Adaptive AW-HQDEIM:
#   adaptive_rom_eps  = 0.01
#   adaptive_min_rank = 1
#   M_max             = current M from --sweep_m
#
# IMPORTANT:
#   GPT-2 is pretrained and frozen.
#   There is NO model training and NO reference_best.pt.
# ============================================================


# ============================================================
# 1. Environment
# ============================================================

module purge
module load cuda/12.2 || module load cuda || true
module load gcc/14 || true

source /u/alfo/dnn_env/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Shared Hugging Face cache for all array tasks.
export HF_HOME="${HF_HOME:-/u/alfo/.cache/huggingface}"
export HF_HUB_DISABLE_TELEMETRY=1

# Do NOT hard-code HF_TOKEN in this file.
# If needed, export HF_TOKEN in your shell before sbatch.


# ============================================================
# 2. Main paths
# ============================================================

WORKDIR="${WORKDIR:-/u/alfo/DeepKoopNet_KV/GPT2_deployment}"
PYTHON_FILE="${PYTHON_FILE:-${WORKDIR}/qdeim_kv_cache_comparison_gpt2.py}"
MODEL_NAME="${MODEL_NAME:-openai-community/gpt2}"

ROOT_DIR="${ROOT_DIR:-${WORKDIR}/results_gpt2_W64_adaptive_study}"

# NOTE:
# The directory used by #SBATCH -o/-e must exist BEFORE sbatch is run.
# Run once from the login node:
#
#   mkdir -p /u/alfo/DeepKoopNet_KV/GPT2_deployment/logs
#
mkdir -p "${ROOT_DIR}"


# ============================================================
# 3. Experiment grid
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

NUM_SEEDS=${#SEEDS[@]}
NUM_DATASETS=${#DATASETS[@]}
TOTAL_TASKS=$(( NUM_SEEDS * NUM_DATASETS ))

TASK_ID=${SLURM_ARRAY_TASK_ID}

if (( TASK_ID < 0 || TASK_ID >= TOTAL_TASKS )); then
    echo "ERROR: invalid SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
    echo "Expected 0..$((TOTAL_TASKS - 1))" >&2
    exit 1
fi

# Row-major mapping:
#   first five tasks -> seed 12
#   next five        -> seed 122
#   last five        -> seed 1254
SEED_INDEX=$(( TASK_ID / NUM_DATASETS ))
DATASET_INDEX=$(( TASK_ID % NUM_DATASETS ))

SEED=${SEEDS[$SEED_INDEX]}
DATASET=${DATASETS[$DATASET_INDEX]}
TEXT_FILE="${WORKDIR}/${DATASET}.txt"


# ============================================================
# 4. KV-cache methods
# ============================================================

METHODS="${METHODS:-full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim}"


# ============================================================
# 5. Benchmark settings
# ============================================================

W="${W:-64}"
M_VALUES="${M_VALUES:-5,6,7,8}"

# Base M is required by the parser; --sweep_m supplies the actual grid.
BASE_M="${M_VALUES%%,*}"

BLOCK_SIZE="${BLOCK_SIZE:-384}"
BATCH_SIZE="${BATCH_SIZE:-1}"

# 0 = tokenize the entire corpus.
MAX_TOKENS="${MAX_TOKENS:-0}"

# Number of validation blocks evaluated per method.
# 8 is suitable for the first cluster study.
# Use 16/32 for a stronger final study, or 0 for all validation blocks.
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-8}"

ADAPTIVE_EPS="${ADAPTIVE_EPS:-0.01}"
ADAPTIVE_MIN_RANK="${ADAPTIVE_MIN_RANK:-1}"

# Conservative numerical baseline.
DTYPE="${DTYPE:-float32}"

# If the model is already cached, use LOCAL_ONLY=1 to avoid 15 jobs
# contacting the Hugging Face Hub at the same time.
LOCAL_ONLY="${LOCAL_ONLY:-0}"

# Skip a completed seed/dataset result unless FORCE=1.
FORCE="${FORCE:-0}"


# ============================================================
# 6. Sanity checks
# ============================================================

if [[ ! -f "${PYTHON_FILE}" ]]; then
    echo "ERROR: Python benchmark not found:" >&2
    echo "       ${PYTHON_FILE}" >&2
    exit 1
fi

if [[ ! -f "${TEXT_FILE}" ]]; then
    echo "ERROR: dataset not found:" >&2
    echo "       ${TEXT_FILE}" >&2
    exit 1
fi

if (( BLOCK_SIZE <= W )); then
    echo "ERROR: BLOCK_SIZE must be larger than W." >&2
    echo "       BLOCK_SIZE=${BLOCK_SIZE}, W=${W}" >&2
    exit 1
fi


# ============================================================
# 7. Output directory for THIS seed x dataset task
# ============================================================

OUTDIR="${ROOT_DIR}/seed_${SEED}/${DATASET}"
CSV="${OUTDIR}/kv_cache_comparison.csv"

mkdir -p "${OUTDIR}"


# ============================================================
# 8. Skip completed task unless FORCE=1
# ============================================================

if [[ -f "${CSV}" && "${FORCE}" != "1" ]]; then
    echo
    echo "============================================================"
    echo "RESULT ALREADY EXISTS -> SKIP"
    echo "============================================================"
    echo "Array task = ${TASK_ID}"
    echo "Seed       = ${SEED}"
    echo "Dataset    = ${DATASET}"
    echo "CSV        = ${CSV}"
    echo "============================================================"
    exit 0
fi


# ============================================================
# 9. Job information
# ============================================================

echo
echo "============================================================"
echo "Frozen GPT-2 KV-cache benchmark"
echo "============================================================"
echo
echo "SLURM Job ID       = ${SLURM_JOB_ID}"
echo "SLURM Array Job ID = ${SLURM_ARRAY_JOB_ID:-unset}"
echo "Array Task ID      = ${TASK_ID} / $((TOTAL_TASKS - 1))"
echo
echo "Node               = ${SLURM_NODELIST}"
echo "CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES:-unset}"
echo
echo "Task mapping:"
echo "    seed index      = ${SEED_INDEX}"
echo "    dataset index   = ${DATASET_INDEX}"
echo "    seed            = ${SEED}"
echo "    dataset         = ${DATASET}"
echo
echo "Workdir            = ${WORKDIR}"
echo "Python file        = ${PYTHON_FILE}"
echo "Text file          = ${TEXT_FILE}"
echo "HF model           = ${MODEL_NAME}"
echo "HF cache           = ${HF_HOME}"
echo
echo "W                  = ${W}"
echo "M sweep            = ${M_VALUES}"
echo "Block/report T     = ${BLOCK_SIZE}"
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
echo "Output:"
echo "    ${OUTDIR}"
echo "============================================================"

nvidia-smi || true


# ============================================================
# 10. CUDA/PyTorch sanity check
# ============================================================

python - <<'PY'
import torch

print("torch version:", torch.__version__)
print("torch CUDA version:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch does not see the allocated CUDA GPU")

print("GPU:", torch.cuda.get_device_name(0))
print("GPU count visible to task:", torch.cuda.device_count())
PY


# ============================================================
# 11. Build benchmark command
#
# One Python invocation handles ALL M values, so GPT-2 is loaded
# only once for this seed/dataset task.
# ============================================================

CMD=(
    srun python "${PYTHON_FILE}"
    --model_name "${MODEL_NAME}"
    --text_file "${TEXT_FILE}"
    --max_tokens "${MAX_TOKENS}"
    --block_size "${BLOCK_SIZE}"
    --batch_size "${BATCH_SIZE}"
    --methods "${METHODS}"
    --local_window "${W}"
    --historical_budget "${BASE_M}"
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


# ============================================================
# 12. Run benchmark
# ============================================================

echo
echo "============================================================"
echo "STARTING GPT-2 EVALUATION"
echo "============================================================"
echo "Seed       = ${SEED}"
echo "Dataset    = ${DATASET}"
echo "M sweep    = ${M_VALUES}"
echo "Output     = ${OUTDIR}"
echo "============================================================"
echo

"${CMD[@]}" 2>&1 | tee "${OUTDIR}/evaluation.log"


# ============================================================
# 13. Verify output
# ============================================================

if [[ ! -f "${CSV}" ]]; then
    echo
    echo "ERROR: benchmark finished but expected CSV was not created:" >&2
    echo "       ${CSV}" >&2
    exit 1
fi


# ============================================================
# 14. Finished
# ============================================================

echo
echo "============================================================"
echo "SLURM ARRAY TASK FINISHED SUCCESSFULLY"
echo "============================================================"
echo "Array task = ${TASK_ID}"
echo "Seed       = ${SEED}"
echo "Dataset    = ${DATASET}"
echo "CSV        = ${CSV}"
echo "Log        = ${OUTDIR}/evaluation.log"
echo "============================================================"
