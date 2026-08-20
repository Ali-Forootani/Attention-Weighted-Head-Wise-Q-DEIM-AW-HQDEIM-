# Reduced-Order KV-Cache Compression for Autoregressive Transformers via Q-DEIM

This repository contains the experimental implementation accompanying the work

> **Reduced-Order KV-Cache Compression for Autoregressive Transformers via Q-DEIM**

The project studies **training-free KV-cache compression** for autoregressive Transformers using **Q-DEIM (QR-based Discrete Empirical Interpolation Method)**. The main proposed method, **Attention-Weighted Head-Wise Q-DEIM (AW-HQDEIM)**, combines:

- an exact recent-token window,
- a bounded set of historical KV landmarks,
- head-specific landmark selection,
- cumulative attention relevance, and
- geometric diversity in the joint key-value space.

The repository includes experiments for pretrained **GPT-2 Small**, **GPT-2 Medium**, **Pythia-1B**, and **Pythia-2.8B** models.

---

## Overview

During autoregressive generation, the KV cache grows linearly with sequence length. Full KV caching preserves all previous keys and values, but its memory requirement and memory traffic become increasingly expensive for long-context inference.

The proposed framework decomposes the active cache into

$$
\mathcal{A}_t^{(\ell,h)} = \mathcal{R}_t \cup \mathcal{S}_t^{(\ell,h)},
$$

where:

- $\mathcal{R}_t$ is an exact recent window of size at most $W$,
- $\mathcal{S}_t^{(\ell,h)}$ is a set of at most $M$ historical landmarks for layer $\ell$ and attention head $h$.

Therefore,

$$
\left|\mathcal{A}_t^{(\ell,h)}\right| \leq W + M.
$$

Once the historical budget is saturated, each Q-DEIM reselection operates only on the previously retained $M$ landmarks plus the newly evicted recent token. Hence, the candidate set contains at most

$$
M+1
$$

historical states, independently of the total generated sequence length.

---

## Main Idea: AW-HQDEIM

For attention head $h$, each historical token is represented by its joint key-value feature

$$
\mathbf{x}_i^{(h)} = \begin{bmatrix}
\mathbf{k}_i^{(h)} \\
\mathbf{v}_i^{(h)}
\end{bmatrix}.
$$

AW-HQDEIM weights this feature using the token's accumulated causal-attention relevance:

$$
\widetilde{\mathbf{x}}_i^{(h)} = \sqrt{a_i^{(h)}+\varepsilon_a}
\begin{bmatrix}
\mathbf{k}_i^{(h)} \\
\mathbf{v}_i^{(h)}
\end{bmatrix}.
$$

For each head independently:

1. Construct the attention-weighted historical KV matrix.
2. Compute its compact SVD.
3. Retain the dominant left-singular subspace.
4. Apply column-pivoted QR to the transpose of that basis.
5. Use the first $M$ Q-DEIM pivots as historical token indices.
6. Store the **original selected keys and values**.

No synthetic KV reconstruction is used. The selected original KV states are supplied directly to the standard attention mechanism.

---

## Adaptive AW-HQDEIM

The adaptive-order extension does not force every layer and head to retain exactly $M$ historical landmarks.

Instead, it determines an order

$$
r_t^{(\ell,h)} \leq M_{\max}
$$

from the singular-value spectrum of the attention-weighted historical KV matrix.

The reduced order is selected so that the retained singular-value energy satisfies the prescribed tolerance controlled by `adaptive_rom_eps`.

Thus, for Adaptive AW-HQDEIM, `historical_budget` acts as a **maximum admissible historical order** rather than a mandatory cache size.

---

## Implemented Cache Policies

The experimental code supports several KV-cache policies.

| Method | Description |
|---|---|
| `full` | Full historical KV cache |
| `sliding` | Exact sliding window only |
| `random` | Recent window + randomly retained historical states |
| `uniform` | Recent window + approximately uniform historical landmarks |
| `streamingllm` | Recent window + initial attention-sink tokens |
| `h2o` | Recent window + cumulative-attention heavy hitters |
| `snapkv` | Observation-window attention voting with local pooling |
| `qdeim_k` | Q-DEIM landmark selection using keys only |
| `qdeim_kv` | Q-DEIM landmark selection using joint $[K,V]$ features |
| `acl_qdeim_kv` | Attention-calibrated locality + Q-DEIM |
| `qdeim_kv_headwise` | Head-wise Q-DEIM on joint KV geometry |
| `aw_qdeim_kv_headwise` | **AW-HQDEIM** |
| `adaptive_aw_hqdeim` | Adaptive-order AW-HQDEIM |

The main paper comparisons focus on:

- Full
- Random
- StreamingLLM
- H2O
- SnapKV
- HQ-DEIM
- AW-HQDEIM
- Adaptive AW-HQDEIM

---

## Supported Pretrained Models

| Model | Hugging Face checkpoint | Architecture |
|---|---|---|
| GPT-2 Small | `openai-community/gpt2` | GPT-2 |
| GPT-2 Medium | `openai-community/gpt2-medium` | GPT-2 |
| Pythia-1B | `EleutherAI/pythia-1b` | GPT-NeoX |
| Pythia-2.8B | `EleutherAI/pythia-2.8b` | GPT-NeoX |

The pretrained model parameters remain frozen during cache-policy evaluation. Only the set of historical KV states available to attention is changed.

---

## Repository Structure

A typical repository layout is:

```text
.
├── GPT2_deployment/
│   └── ...
├── Pathia1b_deployment/
│   └── ...
├── Pythia2.8_deployment/
│   └── ...
├── .gitignore
└── README.md
```

`Pathia1b_deployment/` is the current repository folder name for the Pythia-1B implementation.

The following local directories are intentionally excluded from GitHub through `.gitignore`:

```text
/CPU_deployment/
/extra_files/
```

A suitable `.gitignore` entry is therefore:

```gitignore
/CPU_deployment/
/extra_files/
```

---

## Installation

Python 3.10 or newer is recommended.

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Upgrade `pip`:

```bash
python -m pip install --upgrade pip
```

Install the main dependencies:

```bash
pip install torch numpy pandas scipy matplotlib "transformers>=4.40" safetensors
```

For CPU-only experiments, install the appropriate CPU build of PyTorch for your platform if necessary.

---

## Experimental Protocol

The pretrained-model experiments follow a common frozen-model comparison protocol.

### Common settings

| Parameter | Value |
|---|---:|
| Recent window $W$ | 64 |
| Evaluation length $T$ | 192 |
| Batch size | 1 |
| Report length | 192 |
| Attention-weight stabilizer $\varepsilon_a$ | $10^{-8}$ |
| SnapKV pooling kernel | 5 |
| Adaptive ROM tolerance $\varepsilon_{\mathrm{ROM}}$ | $10^{-2}$ |
| Minimum adaptive rank | 1 |
| Arithmetic | FP32 |
| Reference parameters | Frozen |

### Seeds

The experiments use:

```text
12
122
1254
```

For pretrained GPT-2 and Pythia models, these seeds do **not** create independently trained models. The pretrained parameters remain fixed; the seeds mainly control stochastic components such as the Random cache baseline.

### Text domains

The benchmark covers five text domains:

```text
novel
scientific
wikipedia
news
code
```

Results are first averaged across the three seeds within each domain and are then summarized across the five domains.

---

## GPT-2 Experiments

The GPT-2 experiments evaluate:

- GPT-2 Small
- GPT-2 Medium

The main historical-budget sweep is

$$
M \in \{5,8,16,32\}.
$$

The paper protocol uses at most 8192 tokenized positions from each corpus and evaluates one $T=192$ block for each dataset-seed configuration.

### Example AW-HQDEIM comparison

From the GPT-2 deployment directory, a representative command is:

```bash
python qdeim_kv_cache_comparison_adaptive_aw_hqdeim.py \
  --text_file novel.txt \
  --checkpoint ./results_qdeim_seed12_T384/reference_best.pt \
  --methods full,sliding,h2o,snapkv,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
  --local_window 64 \
  --historical_budget 32 \
  --adaptive_rom_eps 0.01 \
  --adaptive_min_rank 1 \
  --compare \
  --skip_generation
```

### Historical-budget sweep

```bash
for M in 5 8 16 32
do
    python qdeim_kv_cache_comparison_adaptive_aw_hqdeim.py \
      --text_file novel.txt \
      --checkpoint ./results_qdeim_seed12_T384/reference_best.pt \
      --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
      --local_window 64 \
      --historical_budget $M \
      --seed 12 \
      --save_dir results_fixedW64_M${M}_seed12 \
      --compare \
      --skip_generation
done
```

### Adaptive-tolerance sweep

```bash
for EPS in 0.001 0.0025 0.005 0.01 0.02 0.05
do
    python qdeim_kv_cache_comparison_adaptive_aw_hqdeim.py \
      --text_file novel.txt \
      --checkpoint ./results_qdeim_seed12_T384/reference_best.pt \
      --methods full,adaptive_aw_hqdeim \
      --local_window 64 \
      --historical_budget 32 \
      --adaptive_rom_eps $EPS \
      --adaptive_min_rank 1 \
      --save_dir results_adaptive_seed12_eps_${EPS} \
      --compare \
      --skip_generation
done
```

---

## Pythia-1B Experiments

The Pythia-1B experiments use

```text
EleutherAI/pythia-1b
```

with the GPT-NeoX evaluation adapter.

A representative paper-style run is:

```bash
python qdeim_kv_cache_comparison_pythia1b.py \
  --model_name EleutherAI/pythia-1b \
  --text_file novel.txt \
  --max_tokens 4096 \
  --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
  --block_size 192 \
  --batch_size 1 \
  --local_window 64 \
  --historical_budget 32 \
  --adaptive_rom_eps 0.01 \
  --adaptive_min_rank 1 \
  --eval_max_batches 2 \
  --report_length 192 \
  --cpu \
  --compare \
  --skip_generation
```

To reproduce the main Pythia budget sweep:

```bash
for M in 8 16 32
do
    python qdeim_kv_cache_comparison_pythia1b.py \
      --model_name EleutherAI/pythia-1b \
      --text_file novel.txt \
      --max_tokens 4096 \
      --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
      --block_size 192 \
      --batch_size 1 \
      --local_window 64 \
      --historical_budget $M \
      --adaptive_rom_eps 0.01 \
      --adaptive_min_rank 1 \
      --eval_max_batches 2 \
      --report_length 192 \
      --cpu \
      --compare \
      --skip_generation \
      --no_plot \
      --save_dir results_pythia1b_M${M}
done
```

---

## Pythia-2.8B Experiments

The Pythia-2.8B experiments use

```text
EleutherAI/pythia-2.8b
```

with the same frozen-model protocol.

```bash
for M in 8 16 32
do
    python qdeim_kv_cache_comparison_pythia28b.py \
      --model_name EleutherAI/pythia-2.8b \
      --text_file novel.txt \
      --max_tokens 4096 \
      --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
      --block_size 192 \
      --batch_size 1 \
      --local_window 64 \
      --historical_budget $M \
      --adaptive_rom_eps 0.01 \
      --adaptive_min_rank 1 \
      --eval_max_batches 2 \
      --report_length 192 \
      --cpu \
      --compare \
      --skip_generation \
      --no_plot \
      --save_dir results_pythia28b_M${M}
done
```

The Pythia-2.8B implementation supports low-memory Hugging Face loading to reduce peak host-memory usage during checkpoint loading.

---

## Running All Datasets and Seeds

A complete experiment should repeat each model/budget configuration for

```bash
DATASETS=("novel" "scientific" "wikipedia" "news" "code")
SEEDS=(12 122 1254)
BUDGETS=(8 16 32)
```

For example:

```bash
for DATASET in "${DATASETS[@]}"
do
    for SEED in "${SEEDS[@]}"
    do
        for M in "${BUDGETS[@]}"
        do
            python qdeim_kv_cache_comparison_pythia28b.py \
              --model_name EleutherAI/pythia-2.8b \
              --text_file "${DATASET}.txt" \
              --max_tokens 4096 \
              --methods full,random,streamingllm,h2o,snapkv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
              --block_size 192 \
              --batch_size 1 \
              --local_window 64 \
              --historical_budget "$M" \
              --adaptive_rom_eps 0.01 \
              --adaptive_min_rank 1 \
              --eval_max_batches 2 \
              --report_length 192 \
              --seed "$SEED" \
              --cpu \
              --compare \
              --skip_generation \
              --no_plot \
              --save_dir "results_pythia28b_complete/${DATASET}/seed${SEED}/M${M}"
        done
    done
done
```

---

## Evaluation Metrics

The comparison scripts report quantities including:

- next-token cross-entropy,
- perplexity,
- relative perplexity degradation,
- $D_{\mathrm{KL}}(\text{Full}\Vert\text{Compressed})$,
- logit mean-squared error relative to Full,
- active KV-cache memory,
- KV-cache compression ratio,
- KV-memory saving percentage,
- Q-DEIM singular-value energy,
- Q-DEIM conditioning,
- adaptive historical order,
- adaptive residual spectral energy, and
- optional wall-clock throughput.

The relative perplexity degradation is

$$
\Delta \mathrm{PPL}(\%) = 100 \left(\frac{\mathrm{PPL}_{\mathrm{method}}}{\mathrm{PPL}_{\mathrm{Full}}}-1\right).
$$

---

## Publication-Table Generation

The Pythia-2.8B analysis script recursively discovers individual

```text
kv_cache_comparison.csv
```

files from a directory structure such as

```text
results_pythia28b_complete/
├── novel/
│   ├── seed12/
│   │   ├── M8/
│   │   ├── M16/
│   │   └── M32/
│   ├── seed122/
│   └── seed1254/
├── scientific/
├── wikipedia/
├── news/
└── code/
```

Run:

```bash
python analyze_pythia28b_kv_results.py \
  --results-root results_pythia28b_complete \
  --out-dir kv_cache_publication_tables_pythia28b \
  --report-m 8,32 \
  --write-latex
```

The analysis generates merged results, publication tables, Friedman rank statistics, and adaptive-budget trade-off tables.

---

## Statistical Aggregation

For each method:

1. Pair the compressed-cache result with the Full baseline from the **same model, dataset, seed, and historical-budget run**.
2. Compute the relative perplexity degradation.
3. Average the three seeds within each text domain.
4. Compute the mean and sample standard deviation across the five domains.

The five text domains are treated as the independent blocks for the Friedman rank test.

---

## Memory and Complexity

For sufficiently long sequences, fixed-order AW-HQDEIM stores at most

$$
W+M
$$

active token positions per head.

For a decoder with $L$ layers, model dimension $d$, and $b$ bytes per KV scalar, the bounded active KV memory is

$$
\mathcal{M}_{\mathrm{KV}} = 2bLd(W+M).
$$

For a sequence of length $T$, the asymptotic active-cache ratio is approximately

$$
R_{\mathrm{KV}} = \frac{W+M}{T}.
$$

The corresponding memory saving is

$$
S_{\mathrm{KV}}= 100 \left(1-\frac{W+M}{T}\right)\%.
$$

Full causal attention has cumulative attention complexity of approximately

$$
\mathcal{O}(dT^2),
$$

whereas bounded attention over the compressed cache has cumulative cost

$$
\mathcal{O}\!\left(dT(W+M)\right).
$$

After the historical budget is saturated, the Q-DEIM reselection problem contains only $M+1$ candidate rows, so the size of the compression problem does not grow with total sequence length.

---

## Main Experimental Finding

Across the evaluated pretrained GPT-2 and Pythia models, AW-HQDEIM provides strong predictive fidelity under fixed historical-memory budgets.

The experiments show that combining **attention relevance** with **head-wise KV-space geometry** is substantially more effective than geometric selection alone. The results also show that adaptive rank selection can provide additional logical memory savings, but its tolerance must be calibrated carefully because low residual spectral energy does not necessarily imply low language-model prediction error.

---

## Notes on Baseline Implementations

The repository implements common-budget research versions of several published cache policies.

In particular:

- the H2O implementation follows the heavy-hitter principle using cumulative attention mass;
- the SnapKV implementation is adapted to a bounded streaming autoregressive setting so that it can be evaluated under the same $W+M$ cache budget as the other methods;
- these implementations are intended for controlled comparative experiments and are not copies of the original authors' repositories.

---

## Reproducibility Notes

- Use the same tokenizer and evaluation text for Full and compressed methods.
- Do not fine-tune the pretrained reference model during cache-policy comparison.
- Keep $W$, $M$, sequence length, and evaluation blocks identical across competing fixed-budget methods.
- For Adaptive AW-HQDEIM, interpret $M$ as $M_{\max}$, not the realized historical order.
- Record the realized adaptive order when comparing logical memory consumption.
- Ensure `local_window < block_size`; otherwise no token leaves the recent window during evaluation and the historical compression policies are not meaningfully exercised.
- Pythia-2.8B can require substantial host memory even when evaluation is performed on CPU.

---

## Citation

If you use this repository or the proposed method in academic work, please cite the associated manuscript:

```bibtex
@article{forootani2026qdeimkv,
  title   = {Reduced-Order KV-Cache Compression for Autoregressive Transformers via Q-DEIM},
  author  = {Forootani, Ali},
  year    = {2026},
  note    = {Manuscript}
}
```

Please replace the bibliographic information above with the final journal/conference citation once the paper is published.

---

## Author

```bash
**Ali Forootani**
Senior Member, IEEE
Max Planck Institute of Geoanthropology, Jena, Germany.

**Email**: `aliforootani@ieee.org, aliforootani@gea.mpg.de, aliforootani@gmail.com`
```bash

---

## License

Please add the intended open-source license before public release, for example `MIT`, `Apache-2.0`, or another license compatible with your publication and institutional requirements.
