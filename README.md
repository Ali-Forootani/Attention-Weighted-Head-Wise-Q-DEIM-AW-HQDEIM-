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


**Ali Forootani**
Senior Member, IEEE
Max Planck Institute of Geoanthropology, Jena, Germany.

**Email**: `aliforootani@ieee.org, aliforootani@gea.mpg.de, aliforootani@gmail.com`


---

## License

Please add the intended open-source license before public release, for example `MIT`, `Apache-2.0`, or another license compatible with your publication and institutional requirements.






############



# Reduced-Order KV-Cache Compression for Autoregressive Transformers via Q-DEIM

Research implementation accompanying the manuscript **Reduced-Order KV-Cache Compression for Autoregressive Transformers via Q-DEIM**.

The project investigates training-free KV-cache compression using QR-based Discrete Empirical Interpolation (Q-DEIM). Its principal method, **Attention-Weighted Head-Wise Q-DEIM (AW-HQDEIM)**, combines cumulative attention relevance with geometric diversity in joint key–value space while retaining an exact recent-token window.

The **primary experimental platform is Qwen2.5-7B-Instruct**, a pretrained grouped-query attention (GQA) model. The revised benchmark includes long-context teacher-forced evaluation, free-running generation, CPU/GPU measurements, modern streaming cache baselines, and spectral eviction diagnostics. The earlier GPT-2 and Pythia experiments are retained below as supplementary experiments with their original protocols and command-line interfaces.

> **Research software:** This repository implements a sequential, eager, single-sequence decoder for controlled comparisons. It is not an optimized inference engine or an official implementation of the competing methods.

## Contents

- [Methodology](#methodology)
- [Supported models](#supported-models)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Primary experiments: Qwen2.5-7B](#primary-experiments-qwen25-7b)
- [Evaluation metrics and outputs](#evaluation-metrics-and-outputs)
- [Memory and complexity](#memory-and-complexity)
- [Supplementary experiments: GPT-2 and Pythia](#supplementary-experiments-gpt-2-and-pythia)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [Citation](#citation)

## Methodology

### Bounded historical cache

For layer $\ell$ and KV head $h$, the retained cache consists of the recent window and historical landmarks:

$$
\mathcal{A}_t^{(\ell,h)}=\mathcal{R}_t\cup\mathcal{S}_t^{(\ell,h)}.
$$

For fixed-order policies with strict selection (`--selection_every 1`), the post-compaction cache obeys

$$
|\mathcal{R}_t|\le W,\qquad |\mathcal{S}_t^{(\ell,h)}|\le M,\qquad
|\mathcal{A}_t^{(\ell,h)}|\le W+M.
$$

Once the historical budget is saturated, each strict fixed-order reselection operates on the $M$ previously retained historical landmarks and the newly aged-out recent token, giving $M+1$ historical candidates. The current token is appended and attention is evaluated before compaction; transient storage can therefore exceed the post-compaction bound.

### AW-HQDEIM: attention-weighted joint KV selection

Each historical candidate is represented by a row formed from the concatenated key and value:

$$
\mathbf{x}_i^{(h)}=[(\mathbf{k}_i^{(h)})^\top, (\mathbf{v}_i^{(h)})^\top].
$$

The weighted candidate matrix has rows

$$
\widetilde{\mathbf{x}}_i^{(h)}=(a_i^{(h)}+\varepsilon_a)^\gamma\mathbf{x}_i^{(h)},
$$

where $a_i^{(h)}$ is the cumulative attention received by the retained token, $\gamma$ controls the weighting strength, and $\varepsilon_a>0$ is a stabilizer. The default Qwen configuration uses $\gamma=0.5$ and $\varepsilon_a=10^{-6}$.

For each KV head:

1. Assemble the historical candidate matrix using joint key–value features.
2. Apply cumulative-attention weights to its rows.
3. Compute a compact SVD and identify the numerically admissible dominant left-singular subspace.
4. Apply column-pivoted QR (CPQR) to the transpose of that subspace.
5. Retain the selected original historical keys and values alongside the recent window.

If the numerical rank is smaller than the requested budget, the implementation fills the remaining slots using an importance-based heuristic. The reference SVD is evaluated in FP32, and SciPy CPQR runs on the CPU, including the device-to-host transfer in its measured time.

No model fine-tuning, synthetic KV reconstruction, or learned compression module is required.

### AW-HQDEIM_G: Gram-based spectral eviction

The alternative `aw_hqdeim_g` policy uses the codimension-one structure of strict saturated reselection. For a weighted historical candidate matrix $\widetilde{X}\in\mathbb{R}^{(M+1)\times 2d_h}$, form the Gram matrix

$$
G=\widetilde{X}\widetilde{X}^{\top}.
$$

When the candidate matrix has full row rank, $M+1\le 2d_h$, and the smallest eigenvalue is numerically separated, let $z$ be a unit eigenvector associated with the smallest Gram eigenvalue. The discarded candidate is

$$
i_* = \arg\max_i |z_i|.
$$

Equivalently, this minimizes the row leverage score in the dominant $M$-dimensional left-singular subspace, since that score equals $1-|z_i|^2$. The code scales the matrix before forming the Gram matrix and checks numerical rank and the smallest eigenvalue gap. If the spectral conditions fail, or the candidate count is not $M+1$, it falls back to weighted SVD–CPQR.

The spectral rule is a codimension-one maximum-volume selection rule; greedy CPQR is not assumed to produce the identical discarded index in every case. The optional selector-comparison diagnostics record actual agreement and disagreement.

### Adaptive AW-HQDEIM

The adaptive-order policy selects a spectral rank using cumulative squared singular-value energy, with a prescribed residual tolerance `--adaptive_tol`. The rank is clipped by candidate availability, the minimum rank, and the maximum historical budget $M$.

For a nonzero spectrum, the target criterion before clipping is

$$
\frac{\sum_{j=1}^{r}\sigma_j^2}{\sum_j\sigma_j^2}\ge 1-\varepsilon_{\mathrm{ROM}}.
$$

The target need not be achievable within $M$. Consequently, $M$ is an upper bound on the adaptive historical order, not a required realized cache size. Spectral-energy preservation alone does not guarantee predictive fidelity.

### Grouped-query attention and positional encoding

In Qwen2.5, cache management operates on **KV heads**, not on the individual query heads. For a KV head associated with $g$ query heads, the attention relevance increment is the mean of their attention probabilities over the currently retained context:

$$
a_i^{(\ell,h)}\leftarrow a_i^{(\ell,h)}+\frac{1}{g}\sum_{q\in\mathcal{G}(h)}p_{qi}.
$$

Scores are computed using the retained causal context, not an oracle Full-KV attention matrix. The implementation uses post-RoPE keys and preserves the original absolute token positions; retained tokens are not reindexed after eviction. Head-wise methods may retain distinct historical indices per KV head. The H2O-style baseline instead shares a layer-level importance ranking across KV heads.

## Supported models

| Role | Model | Hugging Face checkpoint | Architecture |
|---|---|---|---|
| **Primary** | **Qwen2.5-7B-Instruct** | `Qwen/Qwen2.5-7B-Instruct` | Qwen2, GQA, RoPE |
| Supplementary | GPT-2 Small | `openai-community/gpt2` | GPT-2 |
| Supplementary | GPT-2 Medium | `openai-community/gpt2-medium` | GPT-2 |
| Supplementary | Pythia-1B | `EleutherAI/pythia-1b` | GPT-NeoX |
| Supplementary | Pythia-2.8B | `EleutherAI/pythia-2.8b` | GPT-NeoX |

Qwen2.5-7B-Instruct has approximately 7.61 billion parameters, 28 decoder layers, 28 query heads and 4 KV heads (7 query heads per KV head; head dimension 128). The Qwen script reads the architecture dimensions from the loaded model configuration. All model parameters remain frozen during inference.

## Repository structure

The earlier deployment directories are retained:

```text
.
├── GPT2_deployment/
├── Pathia1b_deployment/
├── Pythia2.8_deployment/
├── .gitignore
└── README.md
```

`Pathia1b_deployment/` is the original repository spelling for Pythia-1B.

The primary benchmark is the new unified Qwen2.5 Python script. The commands below use a shell variable for the benchmark entry point. Set it to the actual script path in your checkout:

```bash
QWEN_SCRIPT=./qwen25_unified.py  # Replace with the actual Qwen benchmark script path.
```

The original repository excludes the following local directories through `.gitignore`:

```gitignore
/CPU_deployment/
/extra_files/
```

If the new Qwen script is placed under an ignored directory, move it to a tracked deployment directory or explicitly adjust `.gitignore` before publishing it. Keep large checkpoints, temporary reference logits and experiment outputs out of version control as appropriate.

## Installation

Python 3.10 or newer is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch 'transformers>=4.45,<5' accelerate scipy numpy psutil
```

`psutil` is optional and enables process-RSS measurements. The earlier GPT-2/Pythia scripts and plotting utilities may additionally require:

```bash
pip install pandas matplotlib safetensors
```

Install the PyTorch build appropriate for your CPU or CUDA environment. The Qwen model is loaded onto a single device; the evaluator does not implement model sharding or multi-GPU inference. A 7.61B-parameter FP32 model requires approximately 30.4 GB of parameter storage alone, excluding activations, KV tensors, allocator overhead and other working memory. Check available host memory, GPU VRAM and disk capacity before running long-context experiments.

## Primary experiments: Qwen2.5-7B

### Implemented cache policies

The main 18-policy comparison uses the following exact Qwen command-line identifiers.

| Paper / display name | `--methods` identifier | Selection principle |
|---|---|---|
| Full-KV | `full` | Retain the full history |
| Sliding | `sliding` | Recent window only |
| Random | `random` | Streaming reservoir-style historical sampling |
| StreamingLLM | `streamingllm` | Retain earliest historical positions |
| H2O | `h2o` | Shared layer-level cumulative-attention ranking |
| SnapKV | `snapkv` | Accumulated recent-token attention votes with local max pooling |
| Attention Top-K | `attention_topk` | Independent cumulative-attention ranking per KV head |
| Weighted Norm | `weighted_norm` | Rank by $(a_i+\varepsilon_a)\|x_i\|_2^2$ |
| HQ-DEIM (KV) | `qdeim_kv` | Unweighted joint-KV SVD–CPQR |
| HQ-DEIM (Key) | `qdeim_key` | Unweighted key-only SVD–CPQR |
| **AW-HQDEIM** | `aw_hqdeim` | Attention-weighted joint-KV SVD–CPQR |
| **AW-HQDEIM_G** | `aw_hqdeim_g` | Gram spectral eviction with weighted SVD–CPQR fallback |
| Adaptive AW-HQDEIM | `adaptive_aw_hqdeim` | Spectral-energy-based adaptive order and weighted Q-DEIM |
| CurDKV | `curdkv` | Product of projected key and value squared norms, with initial-token sinks |
| KeyDiff | `keydiff` | Negative cosine similarity to a mean-key anchor |
| Leverage Score | `leverage_score` | Unweighted joint-KV row-leverage ranking without CPQR |
| ManifoldKV | `manifoldkv` | Euclidean distance from the retained-history key centroid |
| Ada-KV | `adakv` | Layer-level attention-based allocation of historical quotas across KV heads |

Additional identifiers supported by the code:

| Identifier | Meaning |
|---|---|
| `aw_hqdeim_cpqr` | Alias for the original AW-HQDEIM SVD–CPQR policy |
| `min_leverage` | Alias for the Gram spectral eviction policy |
| `windowed_manifoldkv` | Centroid estimated from the last `--manifold_window` historical candidates |
| `manifold_proxy` | Alias for the global retained-history ManifoldKV selector |
| `adakv_proxy` | Compatibility alias for Ada-KV |

**Protocol A:** All comparisons use the same frozen model, tokenized blocks, recent window, scoring convention and comparable historical budgets. Fixed-order methods have at most $M$ historical entries per KV head after strict compaction. Ada-KV redistributes a total historical budget of $M H_{\mathrm{KV}}$ per layer, subject to availability; individual head quotas can exceed $M$. Adaptive AW-HQDEIM can use less than the maximum budget. Full-KV is unbounded, and Sliding intentionally uses no historical budget.

CurDKV, KeyDiff, ManifoldKV and Ada-KV implement their corresponding selection or allocation principles on the retained streaming candidates. H2O and SnapKV are controlled streaming adaptations. These are **not native published implementations**; a separate evaluation protocol is necessary for native-method comparisons.

### Experimental configuration

The following distinguishes the revised experiment settings from the executable defaults.

| Parameter | Qwen benchmark configuration / sweep | Script default |
|---|---|---|
| Model | Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |
| Recent window $W$ | 256 | 256 |
| Historical budget $M$ | 32, 64, 128; 256 for budget sensitivity | 128 |
| CPU context lengths $T$ | 2048, 4096; longer runs at 10240 | 2048, 4096, 8192 |
| GPU long-context example $T$ | 12288 | 2048, 4096, 8192 |
| Sequence batch size | 1 | Fixed at 1 |
| Attention exponent $\gamma$ | 0.5; sensitivity sweep below | 0.5 |
| Stabilizer $\varepsilon_a$ | $10^{-6}$; sensitivity sweep below | $10^{-6}$ |
| Adaptive residual tolerance | 0.01 | 0.01 |
| Minimum adaptive rank | 1 | 1 |
| Selection interval | 1 for strict budget | 1 |
| Precision | FP32 for the principal CPU/GPU examples | `fp32` |
| Seed | 12 for representative runs | 12 |
| Maximum blocks per file and length | Set according to available held-out text | 10 |

The longer lengths and sweep values are example experimental settings, not claims that all runs are included in this repository. The CLI default method list is only `full,aw_hqdeim,curdkv,leverage_score,keydiff,aw_hqdeim_g`; specify the full list explicitly for a complete comparison.

### Text corpora and statistical units

Prepare UTF-8 held-out text files representing five domains:

```text
novel.txt
scientific.txt
wikipedia.txt
news.txt
code.txt
```

`--lengths` specifies tokenized block lengths. `--max_blocks` limits the number of blocks per text file and length. `--skip_tokens` sets the initial token offset; `--stride 0` uses the block length as the stride. A nonzero stride must be at least as large as each selected block length. Only complete blocks are evaluated; insufficient text triggers a warning.

Within a domain and context length, distinct nonoverlapping blocks are the statistical units. Blocks at different context lengths can overlap, so the built-in analysis keeps lengths separate. Repeated seeds on identical deterministic text blocks are not independent statistical observations.

### Quick validation

Run synthetic CurDKV/KeyDiff selector checks without loading the model:

```bash
python "$QWEN_SCRIPT" --selector_tests_only --save_dir results_qwen/selector_checks
```

Validate the custom Full-KV decoder against the native Hugging Face forward pass and run spectral-selector diagnostics:

```bash
python "$QWEN_SCRIPT" \
  --device cpu --dtype fp32 \
  --verify_full --verify_selectors --verify_new_selectors \
  --save_dir results_qwen/validation_cpu
```

`--verify_full` checks maximum absolute logit error and minimum cosine similarity (defaults: 0.25 and 0.999). `--verify_selectors` runs CPU FP64 synthetic tests at $M\in\{8,16,32,128\}$ and checks interpolation and spectral-energy identities on accepted cases. Its skipped-case counter includes CPQR/Gram mismatches as well as ill-conditioned cases; it is not a pure conditioning statistic. These checks do not substitute for full runtime and numerical validation on the target hardware and software stack.

### CPU teacher-forced comparison

Define the full main method list once in your shell:

```bash
METHODS=full,sliding,random,streamingllm,h2o,snapkv,attention_topk,weighted_norm,qdeim_kv,qdeim_key,aw_hqdeim,aw_hqdeim_g,adaptive_aw_hqdeim,curdkv,keydiff,leverage_score,manifoldkv,adakv
TEXTS=(novel.txt scientific.txt wikipedia.txt news.txt code.txt)
```

Start with a small smoke test using an available corpus:

```bash
python "$QWEN_SCRIPT" \
  --device cpu --dtype fp32 --verify_full \
  --text_files novel.txt --lengths 384 --max_blocks 1 \
  --w 64 --m 32 --methods full,aw_hqdeim,aw_hqdeim_g \
  --save_dir results_qwen/smoke_cpu
```

Run the main CPU budget sweep:

```bash
for M in 32 64 128; do
  python "$QWEN_SCRIPT" \
    --model Qwen/Qwen2.5-7B-Instruct \
    --device cpu --dtype fp32 \
    --text_files "${TEXTS[@]}" --lengths 2048,4096 --max_blocks 10 \
    --w 256 --m "$M" --gamma 0.5 --eps 1e-6 \
    --methods "$METHODS" --selection_every 1 --seed 12 \
    --compute_kl --save_dir "results_qwen/cpu/M${M}"
done
```

For a longer CPU run, use `--lengths 10240 --w 256 --m 128` with a separate output directory. Ensure that each selected text file contains enough tokenized positions.

### Long-context GPU comparison

The same evaluator supports a single CUDA device. A representative FP32 run for $T=12288$ is:

```bash
python "$QWEN_SCRIPT" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --device cuda:0 --dtype fp32 --verify_full \
  --text_files "${TEXTS[@]}" --lengths 12288 --max_blocks 1 \
  --w 256 --m 128 --methods "$METHODS" \
  --selection_every 1 --seed 12 \
  --save_dir results_qwen/gpu/T12288_M128
```

The example uses one block per domain to limit cost; increase it for broader statistical comparisons. Add `--compute_kl` for approximate KL and logit-MSE evaluation. For hardware-constrained experiments, `--dtype bf16` or `--dtype fp16` may be used, but compare methods at the same precision and report precision separately from FP32 results. Timings are synchronized eager execution, not optimized serving throughput.

### Spectral and eviction diagnostics

```bash
python "$QWEN_SCRIPT" \
  --device cpu --dtype fp32 --text_files novel.txt \
  --lengths 2048 --max_blocks 1 --w 256 --m 128 \
  --methods aw_hqdeim,aw_hqdeim_g \
  --compare_selectors --energy_diagnostics --diagnostics_every 100 \
  --save_dir results_qwen/spectral_diagnostics
```

The code records single-eviction agreement with minimum cumulative attention and minimum weighted norm, spectral acceptance and fallback counts, Gram/CPQR discard agreement, and optional retained singular-value energy. Agreement rates use all eligible single evictions; `--diagnostics_every` only subsamples the detailed eviction records. Optional energy and cross-selector tests add work and should be disabled in timing-only comparisons.

### Sensitivity and amortized selection

Representative sweeps can be configured through these options (use distinct output directories for each setting):

| Parameter | CLI | Example sweep |
|---|---|---|
| Attention weighting | `--gamma` | 0, 0.25, 0.5, 1 |
| Regularization | `--eps` | 1e-8, 1e-6, 1e-4, 1e-2 |
| Historical capacity | `--m` | 32, 64, 128, 256 |
| Adaptive tolerance | `--adaptive_tol` | 0.001, 0.01, 0.05 |
| Selection interval | `--selection_every` | 1, 2, 4, 8 |
| Ada-KV allocation safeguard | `--adakv_alpha` | 1.0 (default), smaller values blend with uniform quotas |

Example weighting sweep:

```bash
for GAMMA in 0 0.25 0.5 1; do
  python "$QWEN_SCRIPT" \
    --device cpu --dtype fp32 --text_files novel.txt \
    --lengths 2048,4096 --max_blocks 1 --w 256 --m 128 \
    --methods full,aw_hqdeim,aw_hqdeim_g --gamma "$GAMMA" \
    --save_dir "results_qwen/sensitivity/gamma_${GAMMA}"
done
```

For a selection interval $B>1$, the implementation permits up to $B-1$ extra historical staging entries per fixed-budget KV head after compaction. This is not a strict $W+M$ cache; the reported extra staging slots and actual KV storage must be accounted for. Gram eviction falls back to CPQR outside its supported single-eviction case. Ada-KV requires `--selection_every 1`. Adaptive AW-HQDEIM may reselect earlier than the specified interval. `--shared` is reserved and raises an error; it does not implement a shared-head ablation.

### Free-running generation and retrieval

Provide a JSON Lines file with fields `id`, `prompt` and `answer`, for example `retrieval_tasks.jsonl`:

```json
{"id":"retrieval-001","prompt":"The access code is BLUE-47. What is the access code?","answer":"BLUE-47"}
```

```bash
python "$QWEN_SCRIPT" \
  --device cuda:0 --dtype fp32 \
  --tasks_jsonl retrieval_tasks.jsonl --max_prompt 8192 --max_new_tokens 64 \
  --w 256 --m 128 --methods full,aw_hqdeim,aw_hqdeim_g \
  --save_dir results_qwen/retrieval
```

The script performs greedy generation, truncates oversized prompts from the left to the last `--max_prompt` tokens, and evaluates a case-insensitive exact-substring match against the expected answer. This is an experimental retrieval proxy, not official LongBench or RULER scoring. Prompts are tokenized directly without automatic chat-template formatting. The measured prefill time is serial prompt processing, not a separately measured production time-to-first-token.

### Additional CLI options

| Option | Default / purpose |
|---|---|
| `--snap_pool` | 5; odd max-pooling kernel |
| `--curdkv_proj_dim` | 20; shared Gaussian projection dimension for K and V |
| `--curdkv_num_sinks` | 4; absolute initial-token sink quota within $M$ |
| `--keydiff_anchor` | `raw`; optional `normalized` mean-key anchor |
| `--manifold_window` | 512; historical reference window for `windowed_manifoldkv` |
| `--adaptive_min_head` | 0; optional extra Ada-KV head-quota floor, not the original allocation rule |
| `--adaptive_min_rank` | 1; minimum adaptive Q-DEIM rank subject to availability and budget |
| `--selector_trials` | 30 trials per synthetic setting |
| `--analyze_only` | Existing metrics CSV; skip model loading |
| `--analyze_baseline` | `aw_hqdeim`; reference method for paired analysis |

For all options, run `python "$QWEN_SCRIPT" --help`.

## Evaluation metrics and outputs

### Predictive fidelity

For a block of $T$ tokens, the teacher-forced evaluator scores $T-1$ next-token predictions. Each compressed method is compared against a separate Full-KV reference pass using the same token IDs. Reported metrics include mean negative log-likelihood (NLL), perplexity, relative perplexity degradation, optional forward KL divergence from Full-KV and optional logit MSE.

$$
\mathrm{PPL}=\exp(\overline{\mathrm{NLL}}),\qquad
\Delta\mathrm{PPL}(\%)=100\left(\frac{\mathrm{PPL}_{\mathrm{method}}}{\mathrm{PPL}_{\mathrm{Full}}}-1\right).
$$

The primary post-saturation metrics use the common zero-based prediction-position mask $t\ge W+M$ for every method, including adaptive methods and Full-KV. This is a fixed comparison cutoff rather than a method-specific measured saturation time. The block must satisfy $T-1>W+M$ to contain scored post-saturation positions.

`--compute_kl` stores reference logits in an FP16 disk-backed memory map, with approximately $2(T-1)V$ bytes of temporary disk storage for vocabulary size $V$. KL and logit MSE are therefore approximate even for FP32 model runs; a tiny nonzero Full-KV KL or MSE can arise from reference quantization. The map is removed after the block's method evaluations complete normally.

### Timing, memory and diagnostics

The script reports synchronized elapsed time, tokens per second, selection time and detailed SVD, QR, eigendecomposition, scoring, allocation, projection, cosine, compaction and diagnostics timings. Nested timing regions are inclusive; they must not be added together as independent costs.

Memory measurements distinguish persistent KV tensor bytes after compaction, auxiliary score/vote tensor bytes plus an estimated 8 bytes per position index, peak CUDA allocated memory, and optionally sampled process RSS. CUDA memory includes model parameters and temporary allocations; it is not the same quantity as active KV storage. Auxiliary accounting does not include all Python object or diagnostic-list overhead.

### Output files

| File | Contents |
|---|---|
| `args.json` | Exact parsed run configuration |
| `protocol.json` | Protocol conventions, method status and software/platform metadata |
| `metrics.csv` | Per-block, per-method fidelity, timing, memory and selection metrics |
| `<domain>_T<length>_b<block>_<method>_curve.json` | Position-wise NLL and optional KL |
| `evictions.jsonl` | Subsampled single-eviction diagnostics, when available |
| `full_adapter_check.json` | Native versus custom Full-KV logit validation, if requested |
| `selector_equivalence.json` | Synthetic spectral/interpolation diagnostics, if requested |
| `new_selector_checks.json` | Synthetic CurDKV/KeyDiff functional checks, if requested |
| `generation.jsonl` | Retrieval outputs, generation timings and substring scores, if requested |
| `paired_analysis.json` | Paired block-level statistical comparisons |

Use a new `--save_dir` for every budget, dtype, device, seed or sensitivity configuration. The CSV and JSONL files are appended on repeated runs, while individual curve files can be overwritten.

### Paired statistical analysis

The Qwen script automatically produces paired analysis after text evaluation. It also supports offline analysis:

```bash
python "$QWEN_SCRIPT" \
  --analyze_only results_qwen/cpu/M128/metrics.csv \
  --analyze_baseline aw_hqdeim \
  --save_dir results_qwen/analysis_M128
```

The analyzer pairs methods by domain, length, block index and start offset, and computes baseline-minus-competitor mean differences, 95% paired bootstrap intervals (2,000 resamples) and unadjusted Wilcoxon signed-rank p-values where applicable. Metrics include post-saturation NLL/PPL, elapsed time, selection time and peak active KV bytes. Multiple-testing correction is not built in. Keep configurations separate: the pairing key does not include seed, budget, precision or hardware, and repeated records for the same key/method overwrite earlier ones in the analysis dictionary.

## Memory and complexity

For a GQA decoder with $L$ layers, $H_{\mathrm{KV}}$ KV heads, head dimension $d_h$, and $b$ bytes per stored scalar, the persistent fixed-order KV tensor storage after strict compaction is bounded by

$$
\mathcal{M}_{\mathrm{KV}}\le 2b L H_{\mathrm{KV}}d_h(W+M).
$$

The same aggregate bound applies to strict Ada-KV despite nonuniform per-head allocations. Adaptive AW-HQDEIM may use less. With amortized fixed-budget selection, replace $W+M$ by $W+M+B-1$ for the post-compaction upper bound. The temporary current-token append and selection workspace are separate.

For standard multi-head attention (GPT-2/Pythia), $H_{\mathrm{KV}}d_h=d_{\mathrm{model}}$, recovering the earlier formula $2bLd_{\mathrm{model}}(W+M)$. For Qwen GQA, using the full model dimension instead would overestimate KV tensor storage.

At long sequence length $T$, the ideal persistent fixed-budget KV ratio and saving are approximately

$$
R_{\mathrm{KV}}\approx\frac{W+M}{T},\qquad
S_{\mathrm{KV}}\approx100\left(1-\frac{W+M}{T}\right)\%.
$$

These are logical/tensor-storage estimates, not total GPU-memory reductions. The actual evaluator reports the ratio relative to the measured Full-KV tensor peak.

For Qwen's nominal 28 layers, 4 KV heads and $d_h=128$, FP32 with $W=256$, $M=128$ gives an ideal persistent KV bound of 44,040,192 bytes (42 MiB), excluding model parameters, auxiliary state and transient workspace.

The cumulative attention cost per layer changes from approximately $\mathcal{O}(H_Q d_h T^2)$ for full causal attention to $\mathcal{O}(H_Q d_h T(W+M))$ for strict fixed-budget attention, where $H_Q$ is the query-head count. These expressions describe attention arithmetic alone, not the total model inference or selection cost. Once saturated, the strict fixed-budget Q-DEIM problem has $M+1$ historical rows independently of $T$; the model's positional/context limitations still apply.

## Supplementary experiments: GPT-2 and Pythia

The following sections preserve the earlier experiments and commands. Their short-context settings, method identifiers, seed aggregation and output filenames belong to the legacy adapters, not the primary Qwen evaluator. The legacy label `HQ-DEIM` refers to head-wise Q-DEIM using joint key–value features unless explicitly stated otherwise.

### Legacy cache policies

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

The earlier GPT-2/Pythia comparisons focus on:

- Full
- Random
- StreamingLLM
- H2O
- SnapKV
- HQ-DEIM
- AW-HQDEIM
- Adaptive AW-HQDEIM

---

### Legacy experimental protocol

The pretrained-model experiments follow a common frozen-model comparison protocol.

#### Common settings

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

#### Seeds

The experiments use:

```text
12
122
1254
```

For pretrained GPT-2 and Pythia models, these seeds do **not** create independently trained models. The pretrained parameters remain fixed; the seeds mainly control stochastic components such as the Random cache baseline.

#### Text domains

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

### GPT-2 Experiments

The GPT-2 experiments evaluate:

- GPT-2 Small
- GPT-2 Medium

The main historical-budget sweep is

$$
M \in \{5,8,16,32\}.
$$

The paper protocol uses at most 8192 tokenized positions from each corpus and evaluates one $T=192$ block for each dataset-seed configuration.

#### Example AW-HQDEIM comparison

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

#### Historical-budget sweep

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

#### Adaptive-tolerance sweep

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

### Pythia-1B Experiments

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

### Pythia-2.8B Experiments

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

### Running All Datasets and Seeds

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

### Legacy evaluation metrics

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

### Publication-Table Generation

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

### Legacy statistical aggregation

For each method:

1. Pair the compressed-cache result with the Full baseline from the **same model, dataset, seed, and historical-budget run**.
2. Compute the relative perplexity degradation.
3. Average the three seeds within each text domain.
4. Compute the mean and sample standard deviation across the five domains.

The five text domains are treated as the independent blocks for the Friedman rank test.

---

### Legacy experimental findings

The earlier GPT-2 and Pythia experiments reported in the original README emphasize the benefits of attention-weighted head-wise joint-KV selection over purely geometric selection, and the potential of adaptive rank selection to reduce logical cache usage. These findings are retained as historical context. The primary Qwen results should be interpreted using the revised post-saturation, timing and memory metrics rather than assuming that earlier short-context findings transfer unchanged.

The legacy H2O and SnapKV implementations are common-budget research adaptations, not copies of the original authors' implementations. Legacy scripts use their own method identifiers (`aw_qdeim_kv_headwise`, `qdeim_kv_headwise`, etc.) and flags such as `--local_window` and `--historical_budget`.

---

## Reproducibility and limitations

- Keep model, tokenizer, input token IDs, window, historical budget, device and precision matched across methods; report intentional exceptions such as Full, Sliding and adaptive realized budgets.
- Validate the custom Full-KV adapter on the installed Transformers version before interpreting compression errors.
- The Qwen evaluator is a serial, eager, single-device research decoder. No FlashAttention, optimized serving kernels, official benchmark scorer or native published baseline implementations are supplied by the new script.
- Disable optional cross-selector and energy diagnostics for fair timing-only experiments; report the selection interval and actual KV storage, especially when using staging slots.
- Use distinct held-out blocks for paired comparisons, and do not treat repeated deterministic seeds as new observations. Apply multiple-testing correction where required.
- Ensure sufficient context for post-saturation evaluation, and stay within the loaded checkpoint's positional/context constraints. The bounded selection problem does not imply unlimited valid model context.
- Verify memory requirements before loading Qwen2.5-7B or Pythia-2.8B. Distinguish persistent tensor storage, auxiliary estimates, process RSS and total allocated GPU memory.
- The Qwen script documents static compilation as its initial validation status. Run the synthetic checks and Full-KV adapter validation on the target hardware/software stack before relying on new results.
- Consult the associated manuscript and actual run outputs for numerical benchmark results; the example commands in this README describe experiment configurations, not measured outcomes.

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


**Ali Forootani**
Senior Member, IEEE
Max Planck Institute of Geoanthropology, Jena, Germany.

**Email**: `aliforootani@ieee.org, aliforootani@gea.mpg.de, aliforootani@gmail.com`


---

## License

Please add the intended open-source license before public release, for example `MIT`, `Apache-2.0`, or another license compatible with your publication and institutional requirements.
