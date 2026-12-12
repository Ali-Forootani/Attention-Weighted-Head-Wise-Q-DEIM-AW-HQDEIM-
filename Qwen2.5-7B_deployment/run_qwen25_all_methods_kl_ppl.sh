#!/bin/bash -l
#SBATCH --job-name=Qwen7B_All_KL_PPL
#SBATCH --partition=s.geany
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=168:00:00
#SBATCH --array=0-449%450
#SBATCH --output=/geany/fs/scratch/alfo/AWHQDEIM_review/logs/klppl-%A_%a.out
#SBATCH --error=/geany/fs/scratch/alfo/AWHQDEIM_review/logs/klppl-%A_%a.err

# Qwen2.5-7B: PPL + KL divergence + logit MSE, all distinct algorithms.
# This is a NEW independent campaign. Existing results remain untouched.
# Matched protocol: 5 domains x 3 lengths x 3 seeds x up to 10 blocks.
# Exactly 378 valid task IDs; invalid IDs exit before loading Qwen.
# Full-KV is the reference; AW-HQDEIM is SVD+CPQR and AW-HQDEIM_G is Gram.
# Every method is evaluated on the same tokens within a task.
# KL is Full-KV || candidate (fp16 disk-backed Full-KV logits).
# Heavy CPU/HPC load: 19 methods * 378 tasks, each requiring a model load.
# The FP16 reference memmap may require ~2.3 GiB per 8192-token task.
# Default concurrency reduced to 20 to reduce concurrent disk pressure.
#
# Commands:
#   bash run_qwen25_all_methods_kl_ppl.sh array-spec
#   sbatch --array="$(bash run_qwen25_all_methods_kl_ppl.sh array-spec)" run_qwen25_all_methods_kl_ppl.sh
#   bash run_qwen25_all_methods_kl_ppl.sh status
#   bash run_qwen25_all_methods_kl_ppl.sh aggregate
# Do not submit the same array twice at once.

set -euo pipefail
ROOT="${ROOT:-/geany/fs/scratch/alfo/AWHQDEIM_review/Qwen2.5-7B}"
SCRIPT="$ROOT/qwen25_awhqdeim_extended.py"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results_all_methods_KL_PPL}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
DTYPE="${DTYPE:-fp32}"
W="${W:-256}"
M="${M:-128}"
SELECTION_EVERY="${SELECTION_EVERY:-1}"
CURDKV_PROJ_DIM="${CURDKV_PROJ_DIM:-20}"
CURDKV_NUM_SINKS="${CURDKV_NUM_SINKS:-4}"
KEYDIFF_ANCHOR="${KEYDIFF_ANCHOR:-raw}"
MAX_CONCURRENT="${MAX_CONCURRENT:-20}"
PYTHON="${PYTHON:-/u/alfo/dnn_env/bin/python}"

# Exactly 19 distinct methods implemented in the uploaded Python benchmark.
# Excluded aliases: min_leverage, aw_hqdeim_cpqr, adakv_proxy, manifold_proxy.
# ORIGINAL AW-HQDEIM = SVD+CPQR; AW-HQDEIM_G = Gram spectral variant.
METHODS="full,sliding,random,streamingllm,h2o,snapkv,attention_topk,weighted_norm,qdeim_kv,qdeim_key,aw_hqdeim,aw_hqdeim_g,adaptive_aw_hqdeim,curdkv,keydiff,leverage_score,manifoldkv,adakv"

DOMAINS=(novel scientific wikipedia news code)
LENGTHS=(2048 4096 8192)
SEEDS=(12 122 1254)

valid_task() {
    local id="$1" block idx length_idx domain_idx
    (( id >= 0 && id < 450 )) || return 1
    block=$((id % 10))
    idx=$((id / 30))
    length_idx=$((idx % 3))
    domain_idx=$((idx / 3))
    if (( length_idx == 2 )); then
        if (( domain_idx == 4 )); then
            (( block < 6 )) || return 1
        else
            (( block < 5 )) || return 1
        fi
    fi
    return 0
}

# Lightweight commands avoid loading the 7B model.
case "${1:-}" in
    array-spec)
        ids=()
        for ((i=0;i<450;i++)); do
            if valid_task "$i"; then ids+=("$i"); fi
        done
        ((${#ids[@]} == 378)) || { echo 'ERROR: invalid task map' >&2; exit 2; }
        spec=""; start=${ids[0]}; prev=$start
        for ((j=1;j<=${#ids[@]};j++)); do
            if ((j<${#ids[@]})) && ((ids[j]==prev+1)); then
                prev=${ids[j]}; continue
            fi
            if ((start==prev)); then segment="$start"; else segment="$start-$prev"; fi
            if [[ -n "$spec" ]]; then spec+=","; fi
            spec+="$segment"
            if ((j<${#ids[@]})); then start=${ids[j]};prev=$start; fi
        done
        printf '%s%%%s\n' "$spec" "$MAX_CONCURRENT"
        exit 0
        ;;
    status)
        complete=0; partial=0; started=0; absent=0
        for ((i=0;i<450;i++)); do
            valid_task "$i" || continue
            d="$RESULT_ROOT/task_$(printf '%03d' "$i")"
            if [[ -f "$d/completed.txt" && -s "$d/metrics.csv" ]]; then
                ((complete+=1))
            elif [[ -s "$d/metrics.csv" ]]; then
                ((partial+=1))
            elif [[ -d "$d" ]]; then
                ((started+=1))
            else
                ((absent+=1))
            fi
        done
        printf 'Valid tasks: 378 | completed: %d | partial CSV: %d | started/no CSV: %d | not started: %d\n' \
            "$complete" "$partial" "$started" "$absent"
        printf 'Result root: %s\n' "$RESULT_ROOT"
        echo "Expected methods: $(awk -F, '{print NF}' <<<"$METHODS")"
        exit 0
        ;;
    aggregate)
        [[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
        [[ -f "$SCRIPT" ]] || { echo "Missing benchmark: $SCRIPT" >&2; exit 2; }
        "$PYTHON" - "$RESULT_ROOT" "$METHODS" <<'PY'
import csv, os, sys, statistics, math
from collections import defaultdict
from pathlib import Path
root=Path(sys.argv[1]); methods=sys.argv[2].split(',')
domains=['novel','scientific','wikipedia','news','code']
lengths=[2048,4096,8192]; seeds=[12,122,1254]
valid=[]
for task in range(450):
    block=task%10; idx=task//10
    seed=seeds[idx%3]; idx//=3
    length=lengths[idx%3]; domain=domains[idx//3]
    if length==8192 and block >= (6 if domain=='code' else 5):continue
    valid.append((task,domain,length,seed,block))
assert len(valid)==378
all_rows=[]; fields=None; missing=[]
for task,domain,length,seed,block in valid:
    d=root/f'task_{task:03d}'
    p=d/'metrics.csv'
    if not (d/'completed.txt').is_file() or not p.is_file():
        missing.append(task);continue
    with p.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames:raise ValueError(f'Missing header: {p}')
        if fields is None:fields=list(reader.fieldnames)
        if reader.fieldnames!=fields:raise ValueError(f'Inconsistent CSV schema: {p}')
        rows=list(reader)
    if len(rows)!=len(methods) or {r['method'] for r in rows}!=set(methods):
        raise ValueError(f'Incomplete or duplicate method list: {p}')
    for row in rows:
        for field in ('ppl_sat','mean_nll_sat','kl_all','kl_sat','logit_mse_all'):
            try:
                value=float(row[field])
                if not math.isfinite(value): raise ValueError('not finite')
            except (KeyError,ValueError,TypeError) as exc:
                raise ValueError(f'Missing/invalid {field} in {p}, method={row.get("method")}') from exc
        if row['domain']!=domain or int(row['length'])!=length or int(row['seed'])!=seed:
            raise ValueError(f'Task metadata mismatch: {p}')
        if 'start_offset' in row and int(row['start_offset'])!=block*length:
            raise ValueError(f'Token offset mismatch: {p}')
        row['block']=str(block) # script's --max_blocks 1 uses local block=0
        all_rows.append(row)
if missing:
    raise SystemExit(f'Cannot aggregate: {len(missing)} unfinished tasks; example IDs: {missing[:25]}')
root.mkdir(parents=True,exist_ok=True)
def write_atomic(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(data)
    os.replace(tmp,path)
write_atomic(root/'metrics_all_seeds.csv',all_rows)
# One row per (domain, length, distinct text block, method).
# Retain seed-12 accuracy values; report median wall-clock timings across seeds.
bykey=defaultdict(list)
for row in all_rows:
    key=(row['domain'],row['length'],row['block'],row.get('start_offset',''),row['method'])
    bykey[key].append(row)
unique=[]
timing_fields=('elapsed_seconds','tokens_per_second','selection_seconds','svd_seconds',
               'qr_seconds','eigh_seconds','scoring_seconds','selector_policy_seconds_inclusive',
               'compaction_seconds','allocation_seconds','diagnostics_seconds','model_and_other_seconds',
               'selection_time_fraction')
for key, rows in sorted(bykey.items()):
    if len(rows)!=3 or {int(r['seed']) for r in rows}!={12,122,1254}:
        raise ValueError(f'Unexpected seed replication for {key}')
    if len({r.get('token_ids_sha256') for r in rows})!=1:
        raise ValueError(f'Different token sequences under same block key: {key}')
    out=next(r.copy() for r in rows if int(r['seed'])==12)
    for col in timing_fields:
        if col in out:
            values=[float(r[col]) for r in rows if r.get(col) not in ('',None)]
            if values:out[col]=str(statistics.median(values))
    out['seed']='12' # representative sequence, NOT three independent samples
    unique.append(out)
write_atomic(root/'metrics_distinct_blocks.csv',unique)
print(f'Aggregated {len(valid)} valid tasks, {len(all_rows)} total rows, '
      f'{len(unique)} unique-block/method rows.')
print(f'Files: {root}/metrics_all_seeds.csv and metrics_distinct_blocks.csv')
PY
        "$PYTHON" "$SCRIPT" --analyze_only "$RESULT_ROOT/metrics_distinct_blocks.csv" \
            --analyze_baseline aw_hqdeim --save_dir "$RESULT_ROOT/analysis"
        echo "Paired analysis: $RESULT_ROOT/analysis/paired_analysis.json"
        exit 0
        ;;
    '') ;;
    *) echo "Unknown subcommand: $1 (use array-spec, status, aggregate, or sbatch)" >&2; exit 2 ;;
esac

# TASK MODE: rule out invalid blocks before model loading.
TASK_ID="${SLURM_ARRAY_TASK_ID:?Use sbatch to submit; use status/array-spec/aggregate without sbatch}"
if ! valid_task "$TASK_ID"; then
    echo "SKIPPED invalid task $TASK_ID: insufficient corpus tokens; no model loaded."
    exit 0
fi

BLOCK=$((TASK_ID % 10))
INDEX=$((TASK_ID / 10))
SEED_IDX=$((INDEX % 3)); INDEX=$((INDEX / 3))
LENGTH_IDX=$((INDEX % 3)); DOMAIN_IDX=$((INDEX / 3))
DOMAIN="${DOMAINS[$DOMAIN_IDX]}"
LENGTH="${LENGTHS[$LENGTH_IDX]}"
SEED="${SEEDS[$SEED_IDX]}"
SKIP=$((BLOCK*LENGTH))
INPUT="$ROOT/${DOMAIN}.txt"
OUT="$RESULT_ROOT/task_$(printf '%03d' "$TASK_ID")"

[[ -s "$INPUT" ]] || { echo "Missing input file: $INPUT" >&2; exit 2; }
[[ -f "$SCRIPT" ]] || { echo "Missing benchmark: $SCRIPT" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Missing executable: $PYTHON" >&2; exit 2; }
[[ "$DTYPE" == fp32 || "$DTYPE" == bf16 ]] || { echo 'Set DTYPE to fp32 or bf16' >&2; exit 2; }
[[ "$SELECTION_EVERY" == 1 ]] || { echo 'For strictly matched historical budgets, require SELECTION_EVERY=1' >&2; exit 2; }
[[ "$KEYDIFF_ANCHOR" == raw || "$KEYDIFF_ANCHOR" == normalized ]] || { echo 'KEYDIFF_ANCHOR must be raw or normalized' >&2; exit 2; }
(( CURDKV_PROJ_DIM >= 1 && CURDKV_NUM_SINKS >= 0 && CURDKV_NUM_SINKS <= M )) || { echo 'Invalid CurDKV projection/sink parameters' >&2; exit 2; }

mkdir -p "$OUT" "$ROOT/hf_cache"
if [[ -f "$OUT/completed.txt" && -s "$OUT/metrics.csv" ]]; then
    echo "Already completed task $TASK_ID: $OUT"
    exit 0
fi
if [[ -s "$OUT/metrics.csv" ]]; then
    echo "ERROR: Partial results exist at $OUT. Do not overwrite or duplicate live tasks." >&2
    exit 4
fi

module purge
module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""
export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME"

printf 'Task=%s domain=%s length=%s seed=%s block=%s offset=%s methods=%s\n' \
    "$TASK_ID" "$DOMAIN" "$LENGTH" "$SEED" "$BLOCK" "$SKIP" "$(awk -F, '{print NF}' <<<"$METHODS")"
CHECK_ARGS=()
if [[ "$TASK_ID" == 0 || "${VERIFY_ALL:-0}" == 1 ]]; then
    CHECK_ARGS+=(--verify_full --verify_selectors --verify_new_selectors)
fi
if [[ "${COMPARE_SELECTORS:-0}" == 1 ]]; then
    CHECK_ARGS+=(--compare_selectors)
fi
"$PYTHON" "$SCRIPT" \
    --model "$MODEL" --device cpu --dtype "$DTYPE" \
    --text_files "$INPUT" --lengths "$LENGTH" \
    --skip_tokens "$SKIP" --max_blocks 1 \
    --w "$W" --m "$M" --selection_every "$SELECTION_EVERY" \
    --curdkv_proj_dim "$CURDKV_PROJ_DIM" --curdkv_num_sinks "$CURDKV_NUM_SINKS" \
    --keydiff_anchor "$KEYDIFF_ANCHOR" \
    --methods "$METHODS" --compute_kl "${CHECK_ARGS[@]}" \
    --seed "$SEED" --save_dir "$OUT"

"$PYTHON" - "$OUT/metrics.csv" "$METHODS" "$DOMAIN" "$LENGTH" "$SEED" "$SKIP" <<'PY'
import csv, sys, math
from pathlib import Path
p=Path(sys.argv[1]); expected=sys.argv[2].split(',')
domain=sys.argv[3]; length=int(sys.argv[4]);seed=int(sys.argv[5]);start=int(sys.argv[6])
if not p.is_file() or p.stat().st_size==0:raise SystemExit('ERROR: missing metrics.csv')
with p.open(newline='',encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
if len(rows)!=len(expected) or {r['method'] for r in rows}!=set(expected):
    raise SystemExit(f'ERROR: expected {len(expected)} distinct methods, got {len(rows)} rows')
for r in rows:
    if (r['domain']!=domain or int(r['length'])!=length or
        int(r['seed'])!=seed or int(r['start_offset'])!=start):
        raise SystemExit('ERROR: task metadata/offset mismatch')
    if r['protocol']!='A_standardized_streaming_adaptation':
        raise SystemExit('ERROR: unexpected protocol')
    for field in ('ppl_all','ppl_sat','mean_nll_sat','kl_all','kl_sat','logit_mse_all'):
        try:
            number=float(r[field])
            if not math.isfinite(number): raise ValueError('non-finite')
        except (KeyError,ValueError,TypeError) as exc:
            raise SystemExit(f'ERROR: missing/invalid {field} for {r["method"]}') from exc
# Ensure option really enabled, rather than accepting a legacy no-KL CSV.
import json
args=json.loads(p.with_name('args.json').read_text(encoding='utf-8'))
if args.get('compute_kl') is not True:
    raise SystemExit('ERROR: --compute_kl was not enabled')
print(f'Validated PPL + KL + logit MSE for all {len(expected)} methods',flush=True)
PY

date -Iseconds > "$OUT/completed.txt"
echo "SUCCESS task=$TASK_ID output=$OUT"
