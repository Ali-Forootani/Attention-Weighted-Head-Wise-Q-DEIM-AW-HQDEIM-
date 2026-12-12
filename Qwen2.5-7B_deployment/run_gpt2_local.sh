#!/usr/bin/env bash
# ============================================================
# Activate Python virtual environment
# ============================================================

VENV_DIR="$HOME/Documents/venv_dir/gnsindy"

source "$VENV_DIR/bin/activate"

echo "Virtual environment: $VIRTUAL_ENV"
echo "Python executable: $(which python)"
# Local, resumable GPT-2 Small/Medium global-vs-streaming AW-HQDEIM campaign.
# No SLURM or module commands. Requires gpt2_global_aw_hqdeim_experiment.py.
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SCRIPT="${SCRIPT:-$ROOT/gpt2_global_aw_hqdeim_experiment.py}"
DATA_DIR="${DATA_DIR:-$ROOT}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results_gpt2_local}"
PYTHON="${PYTHON:-$VENV_DIR/bin/python}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-4}"
BLOCKS="${BLOCKS:-1}"                   # Set BLOCKS=2 for disjoint evaluation blocks.
W="${W:-128}"
BUDGETS="${BUDGETS:-32,64}"
SAVE_CURVES="${SAVE_CURVES:-0}"          # Set to 1 to write per-position diagnostics.
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}" # Set to 1 for offline execution after download.
VERIFY_LENGTH="${VERIFY_LENGTH:-16}"
VERIFY_TOL="${VERIFY_TOL:-0.001}"
MODELS=(gpt2 gpt2-medium)
DOMAINS=(novel scientific wikipedia news code)
LENGTHS=(384 640 1024)
SEEDS=(12 122 1254)
METHODS="full,global_aw_hqdeim,streaming_aw_hqdeim,streaming_aw_hqdeim_g"
N_METHODS=4

# Task order: block fastest, then seed, length, domain, model.
TOTAL=$(( ${#MODELS[@]} * ${#DOMAINS[@]} * ${#LENGTHS[@]} * ${#SEEDS[@]} * BLOCKS ))

usage() {
  cat <<'HELP'
Commands:
  bash run_gpt2_local.sh plan              Show task matrix without loading models
  bash run_gpt2_local.sh smoke             Run first task (GPT-2 Small, novel, T=384, seed=12)
  bash run_gpt2_local.sh run               Run all incomplete tasks sequentially
  bash run_gpt2_local.sh run-one 17        Run just task 17
  bash run_gpt2_local.sh status            Count complete/partial/remaining tasks
  bash run_gpt2_local.sh aggregate         Validate and aggregate finished tasks (complete campaign required)

Environment overrides:
  ROOT=/path/to/project      (default: directory containing this .sh)
  DATA_DIR=/path/to/texts    (default: $ROOT/texts)
  RESULT_ROOT=/path/results  (default: $ROOT/results_gpt2_local)
  PYTHON=/path/venv/bin/python
  THREADS=4  BLOCKS=1  W=128  BUDGETS=32,64
  DEVICE=cpu SAVE_CURVES=0 LOCAL_FILES_ONLY=0 VERIFY_TOL=0.001

Data: novel.txt scientific.txt wikipedia.txt news.txt code.txt
Each task: 1 model x 1 domain x 1 T x 1 seed x 1 disjoint block,
           evaluated for M=32 and 64 across all 4 policies.
Examples:
  THREADS=4 bash run_gpt2_local.sh smoke
  THREADS=4 bash run_gpt2_local.sh run
  BLOCKS=2 THREADS=4 bash run_gpt2_local.sh run

IMPORTANT: Keep BLOCKS and other campaign parameters unchanged on resume.
Changing them requires a NEW RESULT_ROOT.
HELP
}

fail() { echo "ERROR: $*" >&2; exit 2; }
validate_config() {
  [[ "$BLOCKS" =~ ^[1-9][0-9]*$ ]] || fail "BLOCKS must be a positive integer"
  [[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || fail "THREADS must be a positive integer"
  [[ "$W" =~ ^[1-9][0-9]*$ ]] || fail "W must be a positive integer"
  [[ "$DEVICE" == cpu || "$DEVICE" == cuda ]] || fail "DEVICE must be cpu or cuda"
  [[ "$BUDGETS" == 32,64 ]] || fail "This controlled campaign expects BUDGETS=32,64; change design with a new runner"
  [[ "$W" == 128 ]] || fail "This controlled campaign expects W=128; use a separate runner for another window"
}

decode_task() {
  local id="$1" i block_i seed_i length_i domain_i model_i
  [[ "$id" =~ ^[0-9]+$ ]] || fail "Invalid task ID $id"
  (( id >= 0 && id < TOTAL )) || fail "Task ID $id outside 0..$((TOTAL-1))"
  i=$id
  block_i=$((i % BLOCKS)); i=$((i / BLOCKS))
  seed_i=$((i % ${#SEEDS[@]})); i=$((i / ${#SEEDS[@]}))
  length_i=$((i % ${#LENGTHS[@]})); i=$((i / ${#LENGTHS[@]}))
  domain_i=$((i % ${#DOMAINS[@]})); i=$((i / ${#DOMAINS[@]}))
  model_i=$i
  BLOCK=$block_i
  SEED="${SEEDS[$seed_i]}"
  T="${LENGTHS[$length_i]}"
  DOMAIN="${DOMAINS[$domain_i]}"
  MODEL="${MODELS[$model_i]}"
  OFFSET=$((BLOCK*T))
  LABEL="gpt2-small"
  [[ "$MODEL" == gpt2-medium ]] && LABEL="gpt2-medium"
  TASK_DIR="$RESULT_ROOT/task_$(printf '%03d' "$id")"
}

check_inputs() {
  [[ -f "$SCRIPT" ]] || fail "Python benchmark not found: $SCRIPT"
  [[ -s "$DATA_DIR/$DOMAIN.txt" ]] || fail "Missing/nonempty corpus: $DATA_DIR/$DOMAIN.txt"
  command -v "$PYTHON" >/dev/null 2>&1 || fail "Python not found: $PYTHON"
}

# Validate task metrics, expected rows, metadata, and finite fidelity metrics.
validate_task() {
  local path="$1" model="$2" domain="$3" t="$4" seed="$5" offset="$6"
  "$PYTHON" - "$path" "$model" "$domain" "$t" "$seed" "$offset" "$METHODS" <<'PY'
import csv, math, sys
from pathlib import Path
p=Path(sys.argv[1]); model,domain=sys.argv[2:4]
t,seed,offset=map(int,sys.argv[4:7]); methods=sys.argv[7].split(',')
if not p.is_file() or not p.stat().st_size:
    raise SystemExit(f'Missing/empty CSV: {p}')
with p.open(newline='',encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
expected={(m,b) for b in (32,64) for m in methods}
actual={(r.get('method'),int(r.get('M','-1'))) for r in rows}
if len(rows)!=len(expected) or actual!=expected:
    raise SystemExit(f'Unexpected rows or duplicated methods/budgets in {p}')
for r in rows:
    if (r['model']!=model or r['domain']!=domain or
        int(r['T'])!=t or int(r['seed'])!=seed or int(r['W'])!=128):
        raise SystemExit(f'Incorrect metadata in {p}: {r}')
    for key in ('ppl_all','ppl_sat','mean_nll_sat','kl_sat',
                'logit_mse_sat','elapsed_seconds','tokens_per_second'):
        try:
            if not math.isfinite(float(r[key])): raise ValueError('nonfinite')
        except (KeyError,ValueError,TypeError) as ex:
            raise SystemExit(f'Bad {key} in {p}: {ex}')
print(f'Validated {len(rows)} method/budget rows: {model} {domain} T={t} seed={seed} offset={offset}')
PY
}

run_one() {
  local task_id="$1" stage args=() check
  decode_task "$task_id"
  check_inputs
  mkdir -p "$RESULT_ROOT/logs"
  if [[ -f "$TASK_DIR/completed.txt" ]]; then
    [[ -s "$TASK_DIR/$LABEL/metrics.csv" ]] || fail "Completed marker without metrics: $TASK_DIR"
    echo "SKIP completed task $task_id: $MODEL/$DOMAIN T=$T seed=$SEED block=$BLOCK"
    return
  fi
  if [[ -e "$TASK_DIR" ]]; then
    fail "Existing incomplete task directory $TASK_DIR (inspect/remove manually before retry)"
  fi
  stage="${TASK_DIR}.inprogress"
  [[ ! -e "$stage" ]] || fail "Existing staging directory $stage (inspect/remove manually)"
  mkdir -p "$stage"
  printf 'task=%s model=%s domain=%s T=%s seed=%s block=%s skip_tokens=%s budgets=%s\n' \
    "$task_id" "$MODEL" "$DOMAIN" "$T" "$SEED" "$BLOCK" "$OFFSET" "$BUDGETS" | tee "$stage/task_info.txt"
  if [[ "$SAVE_CURVES" == 1 ]]; then args+=(--save_curves); fi
  if [[ "$LOCAL_FILES_ONLY" == 1 ]]; then args+=(--local_files_only); fi
  (
    export OMP_NUM_THREADS="$THREADS"
    export MKL_NUM_THREADS="$THREADS"
    export OPENBLAS_NUM_THREADS="$THREADS"
    export NUMEXPR_NUM_THREADS="$THREADS"
    export TOKENIZERS_PARALLELISM=false
    export HF_HUB_DISABLE_TELEMETRY=1
    export PYTHONUNBUFFERED=1
    export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
    mkdir -p "$HF_HOME"
    exec "$PYTHON" "$SCRIPT" \
      --models "$MODEL" --domains "$DOMAIN" --data_dir "$DATA_DIR" \
      --lengths "$T" --budgets "$BUDGETS" --window "$W" \
      --methods "$METHODS" --seed "$SEED" --max_blocks 1 \
      --skip_tokens "$OFFSET" --device "$DEVICE" \
      --verify_length "$VERIFY_LENGTH" --verify_tol "$VERIFY_TOL" \
      --out_dir "$stage" "${args[@]}"
  ) 2>&1 | tee "$stage/run.log"
  validate_task "$stage/$LABEL/metrics.csv" "$LABEL" "$DOMAIN" "$T" "$SEED" "$OFFSET" \
    | tee -a "$stage/run.log"
  date -Iseconds > "$stage/completed.txt"
  mv -- "$stage" "$TASK_DIR"
  echo "SUCCESS task=$task_id => $TASK_DIR"
}

status() {
  local complete=0 incomplete=0 absent=0 id
  for ((id=0;id<TOTAL;id++)); do
    decode_task "$id"
    if [[ -f "$TASK_DIR/completed.txt" && -s "$TASK_DIR/$LABEL/metrics.csv" ]]; then
      ((complete+=1))
    elif [[ -e "$TASK_DIR" || -e "${TASK_DIR}.inprogress" ]]; then
      ((incomplete+=1))
    else
      ((absent+=1))
    fi
  done
  echo "Tasks: $TOTAL | complete: $complete | incomplete/staged: $incomplete | remaining: $absent"
  echo "Expected CSV rows: $((TOTAL*2*N_METHODS)) | result root: $RESULT_ROOT"
}

aggregate() {
  local id
  command -v "$PYTHON" >/dev/null 2>&1 || fail "Python not found: $PYTHON"
  for ((id=0;id<TOTAL;id++)); do
    decode_task "$id"
    [[ -f "$TASK_DIR/completed.txt" && -s "$TASK_DIR/$LABEL/metrics.csv" ]] || \
      fail "Cannot aggregate until all $TOTAL tasks finish. Missing task=$id"
  done
  "$PYTHON" - "$RESULT_ROOT" "$TOTAL" "$BLOCKS" <<'PY'
import csv, math, statistics, sys
from collections import defaultdict
from pathlib import Path
root=Path(sys.argv[1]); total=int(sys.argv[2]); blocks=int(sys.argv[3])
models=['gpt2','gpt2-medium']; domains=['novel','scientific','wikipedia','news','code']
lengths=[384,640,1024]; seeds=[12,122,1254]
methods={'full','global_aw_hqdeim','streaming_aw_hqdeim','streaming_aw_hqdeim_g'}
rows=[]; cols=None
for task in range(total):
    i=task; block=i%blocks; i//=blocks
    seed=seeds[i%3]; i//=3
    length=lengths[i%3]; i//=3
    domain=domains[i%5]; i//=5
    model=models[i]; label='gpt2-small' if model=='gpt2' else 'gpt2-medium'
    p=root/f'task_{task:03d}'/label/'metrics.csv'
    with p.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); records=list(reader)
        if cols is None: cols=list(reader.fieldnames)
        if list(reader.fieldnames)!=cols: raise ValueError(f'CSV schema mismatch: {p}')
    if len(records)!=8 or {(r['method'],int(r['M'])) for r in records}!={(m,b) for m in methods for b in (32,64)}:
        raise ValueError(f'Incorrect methods/budgets: {p}')
    for r in records:
        if (r['model'],r['domain'],int(r['T']),int(r['seed']))!=(label,domain,length,seed):
            raise ValueError(f'Incorrect task metadata: {p}')
        if any(not math.isfinite(float(r[x])) for x in ('ppl_sat','mean_nll_sat','kl_sat','logit_mse_sat')):
            raise ValueError(f'Nonfinite metrics: {p}')
        rows.append({'task_id':task,'start_offset':block*length,**r,'block':block})
fields=['task_id','start_offset']+cols
with (root/'metrics_all_seeds.csv').open('w',newline='',encoding='utf-8') as f:
    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
# Do not treat three deterministic seeds as three independent accuracy samples.
# Keep accuracy from seed 12, median timing across three repetitions.
bykey=defaultdict(list)
for r in rows:
    key=(r['model'],r['domain'],r['T'],r['block'],r['M'],r['method'])
    bykey[key].append(r)
timing=('elapsed_seconds','tokens_per_second','selection_seconds',
        'svd_seconds','qr_seconds','eigh_seconds','shadow_attention_seconds',
        'compaction_seconds')
unique=[]
for key,records in sorted(bykey.items()):
    if len(records)!=3 or {int(r['seed']) for r in records}!={12,122,1254}:
        raise ValueError(f'Missing seed repetitions for {key}')
    row=next(r.copy() for r in records if int(r['seed'])==12)
    for k in timing:
        row[k]=str(statistics.median(float(r[k]) for r in records))
    unique.append(row)
with (root/'metrics_distinct_blocks.csv').open('w',newline='',encoding='utf-8') as f:
    wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(unique)
print(f'Aggregated {len(rows)} method-level rows, {len(unique)} distinct block/method/budget rows.')
print('Saved:',root/'metrics_all_seeds.csv')
print('Saved:',root/'metrics_distinct_blocks.csv')
PY
}

validate_config
case "${1:-help}" in
  plan)
    echo "Total tasks: $TOTAL; expected method-level results: $((TOTAL*2*N_METHODS))"
    echo "Models: ${MODELS[*]} | domains: ${DOMAINS[*]} | lengths: ${LENGTHS[*]} | seeds: ${SEEDS[*]}"
    echo "W=$W | M=$BUDGETS | blocks=$BLOCKS | threads=$THREADS | device=$DEVICE"
    echo "First task: $(decode_task 0; echo "$MODEL $DOMAIN T=$T seed=$SEED block=$BLOCK")"
    echo "Last task: $(decode_task "$((TOTAL-1))"; echo "$MODEL $DOMAIN T=$T seed=$SEED block=$BLOCK")"
    ;;
  smoke) run_one 0 ;;
  run-one) [[ $# == 2 ]] || fail "Usage: $0 run-one TASK_ID"; run_one "$2" ;;
  run) for ((task=0;task<TOTAL;task++)); do run_one "$task"; done; status ;;
  status) status ;;
  aggregate) aggregate ;;
  help|-h|--help) usage ;;
  *) usage; fail "Unknown subcommand: $1" ;;
esac
