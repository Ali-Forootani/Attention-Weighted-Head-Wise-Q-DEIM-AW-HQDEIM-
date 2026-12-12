#!/bin/bash -l
#SBATCH --job-name=Qwen7B_H100_12K_fp32
#SBATCH --partition=s.geany.gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=168:00:00
#SBATCH --gres=gpu:h100:1
#SBATCH --array=0-4%5
#SBATCH --output=/geany/fs/scratch/alfo/AWHQDEIM_review/logs/h100-fp32-%A_%a.out
#SBATCH --error=/geany/fs/scratch/alfo/AWHQDEIM_review/logs/h100-fp32-%A_%a.err
# GPU partition is intentionally supplied at submission: sbatch -p <GPU_PARTITION> ...
# Confirm the partition: sinfo -N -o '%N %P %G' | grep geanyg
# 5 independent domain tasks x 1 text block x 1 seed (12) x T=12288.
# Use a separate results root; this does NOT modify prior CPU experiments.

set -euo pipefail
ROOT="${ROOT:-/geany/fs/scratch/alfo/AWHQDEIM_review/Qwen2.5-7B}"
SCRIPT="${SCRIPT:-$ROOT/qwen25_awhqdeim_extended.py}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PYTHON="${PYTHON:-/u/alfo/dnn_env/bin/python}"
DTYPE="${DTYPE:-fp32}"
LENGTH=12288
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results_GPU_${DTYPE}_${LENGTH}_5domains}"
SEED=12
W="${W:-256}"
M="${M:-128}"
SELECTION_EVERY="${SELECTION_EVERY:-1}"
CURDKV_PROJ_DIM="${CURDKV_PROJ_DIM:-20}"
CURDKV_NUM_SINKS="${CURDKV_NUM_SINKS:-4}"
KEYDIFF_ANCHOR="${KEYDIFF_ANCHOR:-raw}"
# Default preserves all 18 methods from the original campaign.
# For a smaller GPU efficiency study, override METHODS at submission.
METHODS="${METHODS:-full,sliding,random,streamingllm,h2o,snapkv,attention_topk,weighted_norm,qdeim_kv,qdeim_key,aw_hqdeim,aw_hqdeim_g,adaptive_aw_hqdeim,curdkv,keydiff,leverage_score,manifoldkv,adakv}"
DOMAINS=(novel scientific wikipedia news code)

case "${1:-}" in
  status)
    for i in 0 1 2 3 4; do
      d="$RESULT_ROOT/task_$(printf '%03d' "$i")"
      if [[ -f "$d/completed.txt" && -s "$d/metrics.csv" ]]; then state=complete
      elif [[ -s "$d/metrics.csv" ]]; then state=partial
      elif [[ -d "$d" ]]; then state=started
      else state=absent; fi
      printf '%d %-11s %s\n' "$i" "${DOMAINS[$i]}" "$state"
    done
    exit 0;;
  aggregate)
    "$PYTHON" - "$RESULT_ROOT" "$METHODS" <<'PY'
import csv,math,sys
from pathlib import Path
root=Path(sys.argv[1]); expected=set(sys.argv[2].split(','))
rows=[]; fields=None
for i,domain in enumerate(('novel','scientific','wikipedia','news','code')):
    folder=root/f'task_{i:03d}'
    p=folder/'metrics.csv'
    if not (folder/'completed.txt').is_file() or not p.is_file():
        raise SystemExit(f'Incomplete task: {folder}')
    with p.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f); current=list(reader); header=reader.fieldnames
    if fields is None: fields=header
    if fields != header: raise SystemExit(f'CSV column mismatch: {p}')
    if len(current)!=len(expected) or {r['method'] for r in current}!=expected:
        raise SystemExit(f'Method list mismatch: {p}')
    for r in current:
        if (r['domain']!=domain or int(r['length'])!=12288 or
                int(r['seed'])!=12 or int(r['start_offset'])!=0):
            raise SystemExit(f'Task metadata mismatch: {p}')
        for metric in ('ppl_all','ppl_sat','mean_nll_sat','kl_all','kl_sat','logit_mse_all'):
            if not math.isfinite(float(r[metric])):
                raise SystemExit(f'Invalid {metric} in {p}')
        rows.append(r)
root.mkdir(parents=True,exist_ok=True)
with (root/'metrics_GPU_12288_all_domains.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
print(f'Validated {len(rows)} rows across 5 independent domain blocks')
PY
    "$PYTHON" "$SCRIPT" --analyze_only "$RESULT_ROOT/metrics_GPU_12288_all_domains.csv" \
      --analyze_baseline aw_hqdeim --save_dir "$RESULT_ROOT/analysis"
    exit 0;;
  '') ;;
  *) echo 'Usage: sbatch -p <GPU_PARTITION> script.sh | bash script.sh status | bash script.sh aggregate' >&2; exit 2;;
esac

TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit using sbatch --array=0-4%2}"
if ! [[ "$TASK_ID" =~ ^[0-4]$ ]]; then echo "Invalid task ID: $TASK_ID" >&2; exit 2; fi
DOMAIN="${DOMAINS[$TASK_ID]}"
INPUT="$ROOT/$DOMAIN.txt"
OUT="$RESULT_ROOT/task_$(printf '%03d' "$TASK_ID")"
[[ -s "$INPUT" ]] || { echo "Missing dataset: $INPUT" >&2; exit 2; }
[[ -f "$SCRIPT" ]] || { echo "Missing benchmark code: $SCRIPT" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 2; }
[[ "$DTYPE" == bf16 || "$DTYPE" == fp16 || "$DTYPE" == fp32 ]] || { echo 'Invalid dtype' >&2; exit 2; }
[[ "$SELECTION_EVERY" == 1 ]] || { echo 'Strict budget requires selection_every=1' >&2; exit 2; }
mkdir -p "$OUT" "$ROOT/hf_cache"
if [[ -s "$OUT/metrics.csv" && -f "$OUT/completed.txt" ]]; then
    echo "Already completed: $OUT"; exit 0
fi
if [[ -s "$OUT/metrics.csv" ]]; then
    echo "Partial metrics exist in $OUT. Inspect before rerunning." >&2; exit 4
fi

module load gcc/14 || true
source /u/alfo/dnn_env/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$ROOT/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
# IMPORTANT: Do NOT export CUDA_VISIBLE_DEVICES=""; Slurm sets GPU visibility.
"$PYTHON" - <<'PY'
import torch,os
print('CUDA_VISIBLE_DEVICES:',os.environ.get('CUDA_VISIBLE_DEVICES'))
print('torch:',torch.__version__,'CUDA available:',torch.cuda.is_available())
if not torch.cuda.is_available():raise SystemExit('GPU allocation present, but PyTorch cannot see CUDA')
print('GPU:',torch.cuda.get_device_name(0))
PY
printf 'GPU task=%s domain=%s T=%s seed=%s methods=%s\n' \
    "$TASK_ID" "$DOMAIN" "$LENGTH" "$SEED" "$(awk -F, '{print NF}' <<< "$METHODS")"

CHECK_ARGS=()
if [[ "$TASK_ID" == 0 ]]; then
    CHECK_ARGS+=(--verify_full --verify_selectors --verify_new_selectors)
fi
if [[ "${COMPARE_SELECTORS:-0}" == 1 ]]; then CHECK_ARGS+=(--compare_selectors); fi
"$PYTHON" "$SCRIPT" \
    --model "$MODEL" --device cuda --dtype "$DTYPE" \
    --text_files "$INPUT" --lengths "$LENGTH" \
    --skip_tokens 0 --max_blocks 1 \
    --w "$W" --m "$M" --selection_every "$SELECTION_EVERY" \
    --curdkv_proj_dim "$CURDKV_PROJ_DIM" \
    --curdkv_num_sinks "$CURDKV_NUM_SINKS" \
    --keydiff_anchor "$KEYDIFF_ANCHOR" \
    --methods "$METHODS" --compute_kl "${CHECK_ARGS[@]}" \
    --seed "$SEED" --save_dir "$OUT"

"$PYTHON" - "$OUT/metrics.csv" "$OUT/args.json" "$METHODS" "$DOMAIN" <<'PY'
import csv,json,math,sys
from pathlib import Path
p=Path(sys.argv[1]); args=json.loads(Path(sys.argv[2]).read_text())
expected=set(sys.argv[3].split(','));domain=sys.argv[4]
with p.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
assert len(rows)==len(expected) and {r['method'] for r in rows}==expected, 'Missing/duplicate algorithms'
assert args.get('compute_kl') is True and args.get('device')=='cuda','Wrong device or KL setting'
for r in rows:
    assert r['domain']==domain and int(r['length'])==12288 and int(r['seed'])==12 and int(r['start_offset'])==0,'Metadata mismatch'
    for col in ('ppl_all','ppl_sat','mean_nll_sat','kl_all','kl_sat','logit_mse_all'):
        assert math.isfinite(float(r[col])),f'Invalid {col} for {r["method"]}'
print('Validated all methods, PPL, KL, and logit MSE')
PY

date -Iseconds > "$OUT/completed.txt"
echo "SUCCESS GPU task=$TASK_ID: $OUT"
