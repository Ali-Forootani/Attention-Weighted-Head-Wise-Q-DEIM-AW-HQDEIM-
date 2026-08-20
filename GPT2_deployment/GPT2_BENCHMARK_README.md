# GPT-2 KV-cache benchmark adapter

Files:
- `qdeim_kv_cache_comparison_gpt2.py`: self-contained GPT-2 adapter + your cache policies.
- `run_gpt2_cpu_smoke.sh`: laptop CPU smoke test.
- `run_gpt2_hpc.sh`: W=64, M={5,6,7,8}, five-dataset HPC sweep.

## Install

```bash
python -m pip install torch transformers safetensors numpy matplotlib
```

The first run downloads `openai-community/gpt2` from Hugging Face unless it is already cached.

## CPU smoke test

Put `qdeim_kv_cache_comparison_gpt2.py`, `run_gpt2_cpu_smoke.sh`, and e.g. `novel.txt`
in the same directory:

```bash
chmod +x run_gpt2_cpu_smoke.sh
./run_gpt2_cpu_smoke.sh novel.txt
```

The smoke test uses:
- GPT-2 pretrained weights (frozen)
- block size 96
- W=64
- M=5
- one validation batch
- CPU float32

The `full` row is an adapter correctness check. `KL(full || full-adapter)` and
`logit_mse` should be near numerical zero.

## Direct Python test

```bash
python qdeim_kv_cache_comparison_gpt2.py \
  --model_name openai-community/gpt2 \
  --text_file novel.txt \
  --block_size 96 \
  --batch_size 1 \
  --local_window 64 \
  --historical_budget 5 \
  --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
  --adaptive_rom_eps 0.01 \
  --adaptive_min_rank 1 \
  --eval_max_batches 1 \
  --compare \
  --skip_generation \
  --cpu
```

Important: use `block_size > W`; otherwise no token leaves the local window and the
historical compression methods are not exercised.

## HPC sweep

```bash
chmod +x run_gpt2_hpc.sh
bash run_gpt2_hpc.sh
```

Defaults:
- datasets: `novel.txt`, `scientific.txt`, `wikipedia.txt`, `news.txt`, `code.txt`
- W=64
- M=5,6,7,8
- block size 384
- seeds 12,122,1254
- 8 validation batches per run

Override without editing:

```bash
EVAL_MAX_BATCHES=0 BATCH_SIZE=1 DTYPE=float16 bash run_gpt2_hpc.sh
```

For a cluster node without internet, cache GPT-2 first and then run:

```bash
LOCAL_ONLY_FLAG=--local_files_only bash run_gpt2_hpc.sh
```

## Seed interpretation

GPT-2 is not trained in this benchmark. All runs use the same pretrained weights.
The seed mainly changes stochastic policies such as the `random` reservoir baseline.
Deterministic methods will normally be identical across seeds (apart from possible
hardware-level floating-point nondeterminism).

## What is preserved from the original benchmark

The cache-policy machinery, Q-DEIM pivot selection, AW-HQDEIM adaptive-order rule,
metrics, memory reports, CSV/JSON output, and streaming per-token evaluation are reused.

What changes:
- byte tokenizer -> GPT-2 BPE tokenizer
- custom trained GPT -> frozen Hugging Face GPT-2
- custom Q/K/V projections -> GPT-2 pretrained `c_attn`
- custom output projection -> GPT-2 pretrained `c_proj`
- custom MLP/layer norms/embeddings -> GPT-2 pretrained modules
