#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Q-DEIM KV-cache comparison for autoregressive decoder-only language models
(Pythia-2.8B / GPT-NeoX pretrained adapter edition)
==========================================================================

This is a self-contained research script for comparing KV-cache retention
policies under one common decoder architecture and one common pretrained
reference model.


AW-HQDEIM introduces attention-conditioned geometric landmark selection for 
KV-cache compression. Rather than retaining tokens solely according to attention
importance, it weights joint key-value representations by head-specific attention
relevance and applies Q-DEIM independently within each
attention head to preserve a diverse set of informative historical states.


DeepKoopNet and every Koopman / latent-memory component have been removed.
The cache methods are exactly:

    1) full       : keep all historical + recent KV
    2) sliding    : keep only the newest W KV pairs
    3) random     : newest W + M random historical KV (streaming reservoir)
    4) uniform    : newest W + M approximately uniform historical landmarks
    5) streamingllm: newest W + first M attention-sink KV pairs
    6) h2o        : newest W + M historical heavy hitters using cumulative
                    attention scores (H2O-style recognized KV-cache baseline)
    7) snapkv     : newest W + M historical KV selected from observation-window
                    attention votes with local max-pooling (SnapKV-style baseline)
    8) qdeim_k    : newest W + M streaming Q-DEIM landmarks selected from K
    9) qdeim_kv   : newest W + M streaming Q-DEIM landmarks selected from [K,V]
   10) acl_qdeim_kv: Attention-Calibrated Locality + Q-DEIM historical
                     compression. Stage I calibrates and freezes W*=min{W:
                     C_sat(W)>=tau}; Stage II uses Q-DEIM([K,V]) for M
                     historical landmarks. No full-attention analysis is needed
                     online once W* has been calibrated.
    11) aw_qdeim_kv_headwise: Head-wise Attention-Weighted Q-DEIM. Each head h
                      keeps its own cumulative attention importance a_i^(h),
                      forms sqrt(a_i^(h)+eps)[K_i^(h),V_i^(h)], and applies
                      Q-DEIM independently to retain M historical landmarks.
    12) adaptive_aw_hqdeim: Adaptive-Order AW-HQDEIM. For every batch item and
                      head, the reduced order r_t^(h) is selected from the
                      singular-value energy of the attention-weighted historical
                      [K_h,V_h] snapshot matrix. Q-DEIM then retains exactly
                      r_t^(h) landmarks, capped by M_max=historical_budget.

StreamingLLM follows the attention-sink idea from:
    Xiao et al., "Efficient Streaming Language Models with Attention Sinks",
    ICLR 2024. In this common W/M budget, M is the number of initial sink tokens
    and W is the recent rolling window.

The H2O baseline follows the central Heavy-Hitter Oracle idea from:
    Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference
    of Large Language Models", NeurIPS 2023.
The implementation here is intentionally compact and model-agnostic: it keeps
recent tokens plus historical tokens with the largest cumulative attention
mass. It is an H2O-style research baseline, not a copy of the authors' code.

SnapKV follows the observation-window voting idea from:
    Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation",
    NeurIPS 2024. The original method compresses the prompt once using per-head
    attention votes from the prompt's final observation window and 1-D pooling.
    Because this script evaluates every position as a streaming autoregressive
    step, the implementation below is a bounded streaming analogue: while a token
    remains in the newest-W observation window it accumulates per-head attention
    votes; when it leaves that window, its vote is frozen, pooled with retained
    historical candidates, and the top M positions per head are kept. This makes
    SnapKV compatible with the same constant W+M cache budget used by the other
    methods; it is not a copy of the authors' prompt-prefill implementation.

Fair-comparison principle
-------------------------
By default, train/load ONE full-causal reference GPT and freeze its weights.
Then evaluate every cache policy using exactly the same model parameters,
W, M, validation blocks, and tokenization. This isolates the effect of the
cache policy from retraining effects.

The script reports for each policy:
    - next-token cross-entropy
    - perplexity
    - KL(full-reference || cache-policy)
    - logit MSE versus full reference
    - approximate active KV memory
    - compression ratio relative to full KV
    - optional wall-clock throughput

It can also:
    - estimate W from saturated empirical full-attention mass C_sat(W)
    - run the two-stage ACL-QDEIM-KV method:
          Stage I  : Attention-Calibrated Locality
                     W* = min{W : C_sat(W) >= tau}
          Stage II : Q-DEIM Historical Compression
                     C_t = C_t^local(W*) union C_t^QDEIM(M)
      The calibration is offline; deployment uses the frozen W*.
    - compare Q-DEIM diagnostics/extensions:
          global_qdeim_kv       : full-history oracle selector
          qdeim_kv_headwise     : bounded per-head Q-DEIM selector
          aw_qdeim_kv_headwise  : bounded per-head attention-weighted Q-DEIM
          adaptive_aw_hqdeim      : tolerance-driven adaptive-order AW-HQDEIM
    - sweep multiple W and M values
    - save CSV / JSON reports
    - generate text with any cache policy

Examples
--------
Train a small reference model and compare all policies:

    python qdeim_kv_cache_comparison.py \
        --text_file corpus.txt \
        --d_model 128 --num_heads 4 --num_layers 4 \
        --block_size 128 --local_window 32 --historical_budget 32 \
        --epochs 10 --batch_size 16 --compare

Use an existing checkpoint:

    python qdeim_kv_cache_comparison.py \
        --checkpoint results_qdeim_kv/reference_best.pt \
        --text_file corpus.txt --compare

Automatically choose W from 95% saturated recent-attention mass, then compare:

    python qdeim_kv_cache_comparison.py \
        --text_file corpus.txt --auto_select_window --window_target_mass 0.95 \
        --historical_budget 32 --compare

Run the explicit two-stage Attention-Calibrated Locality + Q-DEIM-KV method.
Including acl_qdeim_kv automatically performs Stage-I calibration unless a
previously calibrated W* is supplied with --calibrated_window:

    python qdeim_kv_cache_comparison.py \
        --text_file corpus.txt --methods acl_qdeim_kv \
        --window_target_mass 0.95 --historical_budget 32 --compare

Deploy/evaluate with an already frozen W*=268 (no attention calibration pass):

    python qdeim_kv_cache_comparison.py \
        --text_file corpus.txt --checkpoint results_qdeim_kv/reference_best.pt \
        --methods acl_qdeim_kv --calibrated_window 268 \
        --historical_budget 32 --compare

Sweep W and M:

    python qdeim_kv_cache_comparison.py \
        --text_file corpus.txt --checkpoint results_qdeim_kv/reference_best.pt \
        --sweep_w 16,32,64 --sweep_m 8,16,32 --compare

Quick smoke test:

    python qdeim_kv_cache_comparison.py --demo --epochs 1 \
        --d_model 48 --num_heads 4 --num_layers 2 --block_size 32 \
        --local_window 8 --historical_budget 4 --batch_size 4 \
        --max_steps_per_epoch 2 --eval_max_batches 2 --compare --skip_generation
        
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
      --compare \
      --skip_generation
done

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



for M in 5 6 7 8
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


for M in 8 16 32
do
    python qdeim_kv_cache_comparison_pythia28b.py \
      --model_name EleutherAI/pythia-2.8b \
      --text_file novel.txt \
      --max_tokens 4096 \
      --methods full,qdeim_kv_headwise,aw_qdeim_kv_headwise \
      --block_size 192 \
      --local_window 64 \
      --historical_budget $M \
      --eval_max_batches 2 \
      --cpu \
      --compare \
      --skip_generation \
      --save_dir results_pythia28b_qdeim_debug_M${M}
done


for M in 8 16 32
do
    python qdeim_kv_cache_comparison_pythia28b.py \
      --model_name EleutherAI/pythia-2.8b \
      --text_file novel.txt \
      --max_tokens 4096 \
      --methods full,h2o,snapkv,aw_qdeim_kv_headwise,adaptive_aw_hqdeim \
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
      --save_dir results_pythia28b_novel_T192_M${M}
done
    
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# 0. Utilities
# =============================================================================


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(x):
        if isinstance(x, dict):
            return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [convert(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, torch.Tensor):
            if x.numel() == 1:
                return x.detach().cpu().item()
            return x.detach().cpu().tolist()
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        return x

    with open(path, "w", encoding="utf-8") as f:
        json.dump(convert(payload), f, indent=2, sort_keys=True)


def top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    cutoff = values[..., -1, None]
    return logits.masked_fill(logits < cutoff, float("-inf"))


def parse_csv_ints(spec: str) -> List[int]:
    out: List[int] = []
    for x in str(spec).split(","):
        x = x.strip()
        if not x:
            continue
        value = int(x)
        if value < 1:
            raise ValueError("CSV integer values must be >= 1")
        out.append(value)
    return sorted(set(out))


def parse_methods(spec: str) -> List[str]:
    valid = [
        "full",
        "sliding",
        "random",
        "uniform",
        "streamingllm",
        "h2o",
        "snapkv",
        "qdeim_k",
        "qdeim_kv",
        "acl_qdeim_kv",
        "global_qdeim_kv",
        "qdeim_kv_headwise",
        "aw_qdeim_kv_headwise",
        "adaptive_aw_hqdeim",
    ]
    if str(spec).strip().lower() in {"all", "*"}:
        return valid
    aliases = {
        "q-deim-k": "qdeim_k",
        "q-deim-kv": "qdeim_kv",
        "qdeim-k": "qdeim_k",
        "qdeim-kv": "qdeim_kv",
        "acl-qdeim-kv": "acl_qdeim_kv",
        "ac_qdeim_kv": "acl_qdeim_kv",
        "ac-qdeim-kv": "acl_qdeim_kv",
        "attention_qdeim": "acl_qdeim_kv",
        "attention-qdeim": "acl_qdeim_kv",
        "attention_calibrated_qdeim": "acl_qdeim_kv",
        "attention-calibrated-qdeim": "acl_qdeim_kv",
        "global-qdeim-kv": "global_qdeim_kv",
        "global_qdeim": "global_qdeim_kv",
        "global-qdeim": "global_qdeim_kv",
        "qdeim-kv-headwise": "qdeim_kv_headwise",
        "headwise_qdeim_kv": "qdeim_kv_headwise",
        "headwise-qdeim-kv": "qdeim_kv_headwise",
        "aw-qdeim-kv-headwise": "aw_qdeim_kv_headwise",
        "attention-weighted-qdeim-kv-headwise": "aw_qdeim_kv_headwise",
        "headwise_attention_weighted_qdeim": "aw_qdeim_kv_headwise",
        "headwise-attention-weighted-qdeim": "aw_qdeim_kv_headwise",
        "haw_qdeim_kv": "aw_qdeim_kv_headwise",
        "haw-qdeim-kv": "aw_qdeim_kv_headwise",
        "qdeim_kv_headwise_attention": "aw_qdeim_kv_headwise",
        "qdeim-kv-headwise-attention": "aw_qdeim_kv_headwise",
        "adaptive-order-aw-hqdeim": "adaptive_aw_hqdeim",
        "adaptive_order_aw_hqdeim": "adaptive_aw_hqdeim",
        "adaptive-aw-hqdeim": "adaptive_aw_hqdeim",
        "adaptive_aw_qdeim_kv_headwise": "adaptive_aw_hqdeim",
        "adaptive-aw-qdeim-kv-headwise": "adaptive_aw_hqdeim",
        "ao-aw-hqdeim": "adaptive_aw_hqdeim",
        "h2o-style": "h2o",
        "streaming-llm": "streamingllm",
        "streaming_llm": "streamingllm",
        "snap-kv": "snapkv",
        "snap_kv": "snapkv",
        "snapkv-style": "snapkv",
    }
    out: List[str] = []
    for raw in str(spec).split(","):
        key = raw.strip().lower()
        if not key:
            continue
        key = aliases.get(key, key)
        if key not in valid:
            raise ValueError(f"Unknown method={raw!r}. Valid methods: {valid}")
        if key not in out:
            out.append(key)
    if not out:
        raise ValueError("At least one comparison method is required")
    return out


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# =============================================================================
# 1. Byte tokenizer and block dataset
# =============================================================================


class ByteTokenizer:
    """Minimal dependency-free UTF-8 byte tokenizer."""

    vocab_size: int = 256

    @staticmethod
    def encode(text: str) -> List[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids: Sequence[int]) -> str:
        data = bytes(int(i) % 256 for i in ids)
        return data.decode("utf-8", errors="replace")


class TokenBlockDataset(Dataset):
    """Contiguous teacher-forcing blocks with one-token-shifted targets."""

    def __init__(self, tokens: torch.Tensor, block_size: int, stride: Optional[int] = None):
        super().__init__()
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1-D tensor")
        if len(tokens) < block_size + 1:
            raise ValueError(
                f"Need at least block_size+1={block_size + 1} tokens, got {len(tokens)}"
            )
        self.tokens = tokens.long()
        self.block_size = int(block_size)
        self.stride = int(stride or block_size)
        self.starts = list(range(0, len(tokens) - block_size, self.stride))
        if not self.starts:
            self.starts = [0]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        chunk = self.tokens[s : s + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def load_token_stream(
    text_file: Optional[str],
    token_file: Optional[str],
    demo: bool,
) -> Tuple[torch.Tensor, int, Optional[ByteTokenizer]]:
    if text_file:
        text = Path(text_file).read_text(encoding="utf-8")
        tok = ByteTokenizer()
        return torch.tensor(tok.encode(text), dtype=torch.long), tok.vocab_size, tok

    if token_file:
        p = Path(token_file)
        if p.suffix.lower() == ".npy":
            arr = np.load(p)
        elif p.suffix.lower() == ".npz":
            data = np.load(p)
            arr = None
            for key in ("tokens", "input_ids", "ids"):
                if key in data:
                    arr = data[key]
                    break
            if arr is None:
                raise ValueError(".npz must contain tokens, input_ids, or ids")
        else:
            raise ValueError("--token_file must be .npy or .npz")
        arr = np.asarray(arr).reshape(-1).astype(np.int64)
        if arr.size == 0 or arr.min() < 0:
            raise ValueError("Token IDs must be a nonempty non-negative array")
        return torch.from_numpy(arr), int(arr.max()) + 1, None

    if demo:
        text = (
            "Autoregressive transformers cache keys and values from previous tokens. "
            "A compact cache should preserve recent context and informative long-range "
            "tokens while reducing memory. Q-DEIM selects representative landmarks. "
            "Random, uniform, StreamingLLM, H2O, SnapKV, sliding-window, and "
            "Q-DEIM policies provide useful baselines for a controlled comparison.\n"
        ) * 300
        tok = ByteTokenizer()
        return torch.tensor(tok.encode(text), dtype=torch.long), tok.vocab_size, tok

    raise ValueError("Provide --text_file, --token_file, --demo, or a checkpoint plus corpus")


def split_token_stream(tokens: torch.Tensor, train_frac: float) -> Tuple[torch.Tensor, torch.Tensor]:
    if not (0.0 < train_frac < 1.0):
        raise ValueError("train_frac must be in (0,1)")
    n = len(tokens)
    cut = int(round(n * train_frac))
    cut = min(max(cut, 2), n - 2)
    return tokens[:cut], tokens[cut:]


def make_loaders(
    tokens: torch.Tensor,
    block_size: int,
    batch_size: int,
    train_frac: float,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    train_tokens, val_tokens = split_token_stream(tokens, train_frac)
    if len(train_tokens) < block_size + 1:
        raise ValueError("Training split is too short for block_size")
    if len(val_tokens) < block_size + 1:
        # For small demo corpora, take a tail block from the full stream.
        val_tokens = tokens[-(block_size + 1) :]

    train_ds = TokenBlockDataset(train_tokens, block_size, stride=block_size)
    val_ds = TokenBlockDataset(val_tokens, block_size, stride=block_size)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    return train_loader, val_loader


# =============================================================================
# 2. Q-DEIM pivot selection
# =============================================================================


def _mgs_cpqr_pivots(a: torch.Tensor, n_pivots: int, eps: float = 1e-10) -> torch.Tensor:
    """Return CPQR pivot indices using modified Gram-Schmidt.

    Q-DEIM applies QR with column pivoting to U_r^T. PyTorch's public QR API
    does not expose pivoting, so only the pivot-selection part is implemented.

    Args:
        a: [r, N], typically U_r^T.
        n_pivots: desired number of selected columns.
    """
    if a.ndim != 2:
        raise ValueError("_mgs_cpqr_pivots expects a rank-2 matrix")
    m, n = a.shape
    r = min(int(n_pivots), m, n)
    if r <= 0:
        return torch.empty(0, dtype=torch.long, device=a.device)

    work = a.clone()
    perm = torch.arange(n, device=a.device, dtype=torch.long)
    col_norm_sq = (work * work).sum(dim=0)

    for k in range(r):
        p = k + int(torch.argmax(col_norm_sq[k:]).item())
        if p != k:
            tmp = work[:, k].clone()
            work[:, k] = work[:, p]
            work[:, p] = tmp
            tmp_perm = perm[k].clone()
            perm[k] = perm[p]
            perm[p] = tmp_perm
            tmp_norm = col_norm_sq[k].clone()
            col_norm_sq[k] = col_norm_sq[p]
            col_norm_sq[p] = tmp_norm

        v = work[:, k]
        nv = torch.linalg.vector_norm(v)
        if float(nv.detach().cpu()) > eps and k + 1 < n:
            q = v / nv
            trailing = work[:, k + 1 :]
            coeff = torch.matmul(q, trailing)
            trailing = trailing - q.unsqueeze(1) * coeff.unsqueeze(0)
            work[:, k + 1 :] = trailing
            col_norm_sq[k + 1 :] = (trailing * trailing).sum(dim=0)
        col_norm_sq[k] = -torch.inf

    return perm[:r]


# =============================================================================
# 3. Runtime KV cache
# =============================================================================


@dataclass
class LayerCache:
    # Recent exact window.
    local_k: Optional[torch.Tensor] = None       # [B,H,W,Dh]
    local_v: Optional[torch.Tensor] = None
    local_score: Optional[torch.Tensor] = None   # [B,W], cumulative attention mass
    local_pos: Optional[torch.Tensor] = None     # [B,W], absolute token positions

    # Historical retained landmarks/heavy hitters.
    hist_k: Optional[torch.Tensor] = None        # [B,H,<=M,Dh]
    hist_v: Optional[torch.Tensor] = None
    hist_score: Optional[torch.Tensor] = None    # [B,<=M]
    hist_pos: Optional[torch.Tensor] = None      # [B,<=M]

    # SnapKV-style per-head observation-window votes. These are kept separate
    # because original SnapKV selects important prefix positions independently
    # for each attention head.
    snap_local_score: Optional[torch.Tensor] = None  # [B,H,W]
    snap_hist_score: Optional[torch.Tensor] = None   # [B,H,<=M], frozen after eviction
    snap_hist_pos: Optional[torch.Tensor] = None     # [B,H,<=M]

    # Head-wise Q-DEIM keeps a different historical position set for each head.
    head_hist_pos: Optional[torch.Tensor] = None        # [B,H,<=M]
    # Adaptive-order head-wise methods use dense padding only for tensorization.
    # True retained landmark counts are encoded by this boolean validity mask.
    head_hist_valid: Optional[torch.Tensor] = None      # [B,H,<=M], bool

    # Head-wise Attention-Weighted Q-DEIM needs true head-specific cumulative
    # attention importance. Recent scores keep accumulating while a token is in
    # the exact W window; retained historical scores continue accumulating after
    # selection, independently for every head.
    head_local_score: Optional[torch.Tensor] = None     # [B,H,W]
    head_hist_score: Optional[torch.Tensor] = None      # [B,H,<=M]

    # Global-QDEIM oracle archive. These tensors intentionally retain EVERY
    # token that has left the recent window. They are used only by the diagnostic
    # global_qdeim_kv method and therefore do not represent a deployable bounded
    # KV cache.
    oracle_k: Optional[torch.Tensor] = None             # [B,H,N_hist,Dh]
    oracle_v: Optional[torch.Tensor] = None
    oracle_score: Optional[torch.Tensor] = None         # [B,N_hist], diagnostic only
    oracle_pos: Optional[torch.Tensor] = None           # [B,N_hist]

    # Number of tokens that have crossed from recent -> historical region.
    hist_seen: int = 0


class KVCacheSelfAttention(nn.Module):
    """Self-attention supporting all requested cache policies.

    Active KV used by one current query is:

        full      : all past/current KV
        sliding   : recent W
        random    : random historical M + recent W
        uniform   : uniform historical M + recent W
        streamingllm: first-M attention sinks + recent W
        h2o         : heavy-hitter historical M + recent W
        snapkv      : observation-window-voted historical M + recent W
        qdeim_k     : Q-DEIM(K) historical M + recent W
        qdeim_kv    : bounded streaming Q-DEIM([K,V]) historical M + recent W
        acl_qdeim_kv: same bounded Q-DEIM([K,V]) runtime as qdeim_kv, but W is
                      the frozen Stage-I attention-calibrated window W*.
        global_qdeim_kv: oracle Q-DEIM over the COMPLETE evicted history; only M
                      selected rows enter attention, but full history is retained
                      internally for reselection, so it is diagnostic rather than
                      a deployable memory-saving cache.
        qdeim_kv_headwise: bounded streaming Q-DEIM([K_h,V_h]) independently per
                      attention head; each head has its own M historical pivots.
        aw_qdeim_kv_headwise: bounded streaming Head-wise Attention-Weighted
                      Q-DEIM. Head h selects from sqrt(a_h+eps)[K_h,V_h] using
                      its own cumulative attention importance a_h.
        adaptive_aw_hqdeim: adaptive-order AW-HQDEIM. Head h chooses its reduced
                      order from weighted SVD energy, then Q-DEIM selects that
                      many historical interpolation landmarks, up to M_max.

    StreamingLLM retains the earliest M K/V rows as attention sinks. SnapKV
    uses per-head observation-window attention votes with 1-D max pooling.
    Q-DEIM, uniform, H2O, StreamingLLM, and SnapKV retain actual K/V rows; no
    synthetic K/V is reconstructed.
    """

    VALID_MODES = {
        "full", "sliding", "random", "uniform", "streamingllm",
        "h2o", "snapkv", "qdeim_k", "qdeim_kv", "acl_qdeim_kv",
        "global_qdeim_kv", "qdeim_kv_headwise", "aw_qdeim_kv_headwise",
        "adaptive_aw_hqdeim"
    }

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        local_window: int,
        historical_budget: int,
        dropout: float,
        snapkv_kernel_size: int = 5,
        aw_qdeim_eps: float = 1e-8,
        adaptive_rom_eps: float = 1e-2,
        adaptive_min_rank: int = 1,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if local_window < 1:
            raise ValueError("local_window must be >= 1")
        if historical_budget < 1:
            raise ValueError("historical_budget must be >= 1")

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = d_model // num_heads
        self.local_window = int(local_window)
        self.historical_budget = int(historical_budget)
        self.snapkv_kernel_size = int(snapkv_kernel_size)
        if self.snapkv_kernel_size < 1 or self.snapkv_kernel_size % 2 == 0:
            raise ValueError("snapkv_kernel_size must be a positive odd integer")
        self.aw_qdeim_eps = float(aw_qdeim_eps)
        if self.aw_qdeim_eps <= 0.0:
            raise ValueError("aw_qdeim_eps must be > 0")
        self.adaptive_rom_eps = float(adaptive_rom_eps)
        if not (0.0 <= self.adaptive_rom_eps < 1.0):
            raise ValueError("adaptive_rom_eps must be in [0,1)")
        self.adaptive_min_rank = int(adaptive_min_rank)
        if self.adaptive_min_rank < 1:
            raise ValueError("adaptive_min_rank must be >= 1")
        self.cache_mode = "sliding"

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

    def set_cache_config(self, mode: str, local_window: int, historical_budget: int) -> None:
        mode = str(mode).lower().strip()
        if mode not in self.VALID_MODES:
            raise ValueError(f"cache mode must be one of {sorted(self.VALID_MODES)}")
        local_window = int(local_window)
        historical_budget = int(historical_budget)
        if local_window < 1:
            raise ValueError("local_window must be >= 1")
        if historical_budget < 1:
            raise ValueError("historical_budget must be >= 1")
        if mode == "qdeim_k" and historical_budget > self.d_model:
            raise ValueError(
                f"Q-DEIM-K requires M <= d_model={self.d_model}; got M={historical_budget}"
            )
        if mode in {"qdeim_kv", "acl_qdeim_kv", "global_qdeim_kv"} and historical_budget > 2 * self.d_model:
            raise ValueError(
                f"Token-wise Q-DEIM-KV requires M <= 2*d_model={2*self.d_model}; got M={historical_budget}"
            )
        if mode in {"qdeim_kv_headwise", "aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"} and historical_budget > 2 * self.head_dim:
            raise ValueError(
                f"Head-wise Q-DEIM-KV variants require M <= 2*head_dim={2*self.head_dim}; "
                f"got M={historical_budget}"
            )
        self.cache_mode = mode
        self.local_window = local_window
        self.historical_budget = historical_budget

    def init_cache(self) -> LayerCache:
        return LayerCache()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), self.num_heads, self.head_dim)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), self.d_model)

    def _flatten_token_axis(self, x: torch.Tensor) -> torch.Tensor:
        # [B,H,N,Dh] -> [B,N,d_model]
        return x.permute(0, 2, 1, 3).contiguous().view(x.size(0), x.size(2), self.d_model)

    @staticmethod
    def _gather_kv(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # x [B,H,N,Dh], indices [B,M]
        B, H, _, Dh = x.shape
        idx = indices[:, None, :, None].expand(B, H, indices.size(1), Dh)
        return torch.gather(x, 2, idx)

    @staticmethod
    def _gather_rows(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # x [B,N], indices [B,M]
        return torch.gather(x, 1, indices)

    @staticmethod
    def _gather_head_rows(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # x [B,H,N], indices [B,H,M]
        return torch.gather(x, 2, indices)

    @staticmethod
    def _gather_kv_headwise(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        # x [B,H,N,Dh], indices [B,H,M]
        idx = indices.unsqueeze(-1).expand(-1, -1, -1, x.size(-1))
        return torch.gather(x, 2, idx)

    @staticmethod
    def _append_token_4d(base: Optional[torch.Tensor], token: torch.Tensor) -> torch.Tensor:
        # token [B,H,Dh]
        token = token.unsqueeze(2)
        return token if base is None else torch.cat([base, token], dim=2)

    @staticmethod
    def _append_token_2d(base: Optional[torch.Tensor], token: torch.Tensor) -> torch.Tensor:
        # token [B]
        token = token.unsqueeze(1)
        return token if base is None else torch.cat([base, token], dim=1)

    @staticmethod
    def _append_token_3d(base: Optional[torch.Tensor], token: torch.Tensor) -> torch.Tensor:
        # token [B,H]
        token = token.unsqueeze(2)
        return token if base is None else torch.cat([base, token], dim=2)

    @staticmethod
    def _concat_4d(a: Optional[torch.Tensor], b: torch.Tensor) -> torch.Tensor:
        return b if a is None else torch.cat([a, b], dim=2)

    @staticmethod
    def _concat_2d(a: Optional[torch.Tensor], b: torch.Tensor) -> torch.Tensor:
        return b if a is None else torch.cat([a, b], dim=1)

    def _qdeim_select_indices(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        basis: str,
        M: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, N, _ = k.shape
        M = min(int(M), N)
        kf = self._flatten_token_axis(k)
        if basis == "k":
            feature = kf
        elif basis == "kv":
            vf = self._flatten_token_axis(v)
            feature = torch.cat([kf, vf], dim=-1)
        else:
            raise ValueError("basis must be k or kv")

        feature_work = torch.nan_to_num(feature.detach().float())
        feature_dim = feature_work.size(-1)
        if M > feature_dim:
            raise ValueError(
                f"Q-DEIM rank/landmark count M={M} exceeds feature dimension={feature_dim}"
            )

        # U rows correspond to candidate token positions.
        U, S, _ = torch.linalg.svd(feature_work, full_matrices=False)
        U_r = U[:, :, :M]

        all_idx: List[torch.Tensor] = []
        conditions: List[torch.Tensor] = []
        for b in range(B):
            idx_b = _mgs_cpqr_pivots(U_r[b].transpose(0, 1), M)
            all_idx.append(idx_b)
            ptu = U_r[b].index_select(0, idx_b)
            try:
                conditions.append(torch.linalg.cond(ptu))
            except RuntimeError:
                conditions.append(torch.tensor(float("inf"), device=ptu.device))

        idx = torch.stack(all_idx, dim=0)
        denom = (S * S).sum(dim=-1).clamp_min(1e-12)
        energy = ((S[:, :M] * S[:, :M]).sum(dim=-1) / denom).mean()
        condition = torch.stack(conditions).mean()
        return idx, {
            "qdeim_rank_energy": energy.to(k.dtype),
            "qdeim_condition": condition.to(k.dtype),
        }

    def _qdeim_select_indices_headwise(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        M: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Q-DEIM selection independently for every attention head.

        Args:
            k, v: [B,H,N,Dh] candidate historical KV rows.
            M: number of landmarks retained PER HEAD.

        Returns:
            idx: [B,H,M], where each head may select different token positions.
            diag: mean retained SVD energy and interpolation-condition statistic
                  across batch items and heads.
        """
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
            raise ValueError("Head-wise Q-DEIM expects matching [B,H,N,Dh] K/V tensors")
        B, H, N, Dh = k.shape
        M = min(int(M), N)
        feature_dim = 2 * Dh
        if M > feature_dim:
            raise ValueError(
                f"Head-wise Q-DEIM rank/landmark count M={M} exceeds "
                f"per-head [K,V] feature dimension={feature_dim}"
            )

        feature = torch.cat([k, v], dim=-1)  # [B,H,N,2Dh]
        work = torch.nan_to_num(feature.detach().float())
        U, S, _ = torch.linalg.svd(work, full_matrices=False)
        U_r = U[..., :M]  # [B,H,N,M]

        idx_all: List[torch.Tensor] = []
        conditions: List[torch.Tensor] = []
        for b in range(B):
            idx_heads: List[torch.Tensor] = []
            for h in range(H):
                idx_bh = _mgs_cpqr_pivots(U_r[b, h].transpose(0, 1), M)
                idx_heads.append(idx_bh)
                ptu = U_r[b, h].index_select(0, idx_bh)
                try:
                    conditions.append(torch.linalg.cond(ptu))
                except RuntimeError:
                    conditions.append(torch.tensor(float("inf"), device=ptu.device))
            idx_all.append(torch.stack(idx_heads, dim=0))
        idx = torch.stack(idx_all, dim=0)  # [B,H,M]

        denom = (S * S).sum(dim=-1).clamp_min(1e-12)
        energy = ((S[..., :M] * S[..., :M]).sum(dim=-1) / denom).mean()
        condition = torch.stack(conditions).mean()
        return idx, {
            "qdeim_rank_energy": energy.to(k.dtype),
            "qdeim_condition": condition.to(k.dtype),
            "qdeim_headwise": torch.tensor(1.0, device=k.device, dtype=k.dtype),
        }

    def _attention_weighted_qdeim_select_indices_headwise(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_score: torch.Tensor,
        M: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Head-wise Attention-Weighted Q-DEIM.

        For every batch item b and attention head h, define

            X_i^(h)       = [K_i^(h), V_i^(h)]
            X_tilde_i^(h) = sqrt(a_i^(h) + eps) * X_i^(h),

        where a_i^(h) is the *head-specific cumulative causal attention mass*
        collected online up to the current selection step. Q-DEIM is then applied
        to the left singular vectors of X_tilde^(h), independently for each head.

        Args:
            k, v: [B,H,N,Dh] candidate historical KV rows.
            attention_score: [B,H,N] non-negative cumulative attention mass.
            M: number of historical landmarks retained PER HEAD.

        Returns:
            idx: [B,H,M] head-specific candidate indices.
            diag: Q-DEIM energy/conditioning plus attention-weight diagnostics.
        """
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
            raise ValueError(
                "Head-wise Attention-Weighted Q-DEIM expects matching [B,H,N,Dh] K/V tensors"
            )
        if attention_score.ndim != 3 or attention_score.shape != k.shape[:3]:
            raise ValueError(
                "attention_score must have shape [B,H,N] matching the K/V candidate axis"
            )

        B, H, N, Dh = k.shape
        M = min(int(M), N)
        feature_dim = 2 * Dh
        if M > feature_dim:
            raise ValueError(
                f"Head-wise Attention-Weighted Q-DEIM rank/landmark count M={M} exceeds "
                f"per-head [K,V] feature dimension={feature_dim}"
            )

        feature = torch.cat([k, v], dim=-1)  # [B,H,N,2Dh]
        feature_work = torch.nan_to_num(feature.detach().float())
        score_work = torch.nan_to_num(
            attention_score.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)

        # This is the defining row weighting from the proposed method:
        # X_tilde_i^(h) = sqrt(a_i^(h) + eps) [K_i^(h), V_i^(h)].
        weights = torch.sqrt(score_work + float(self.aw_qdeim_eps))
        weighted_feature = feature_work * weights.unsqueeze(-1)

        U, S, _ = torch.linalg.svd(weighted_feature, full_matrices=False)
        U_r = U[..., :M]  # [B,H,N,M]

        idx_all: List[torch.Tensor] = []
        conditions: List[torch.Tensor] = []
        for b in range(B):
            idx_heads: List[torch.Tensor] = []
            for h in range(H):
                idx_bh = _mgs_cpqr_pivots(U_r[b, h].transpose(0, 1), M)
                idx_heads.append(idx_bh)
                ptu = U_r[b, h].index_select(0, idx_bh)
                try:
                    conditions.append(torch.linalg.cond(ptu))
                except RuntimeError:
                    conditions.append(torch.tensor(float("inf"), device=ptu.device))
            idx_all.append(torch.stack(idx_heads, dim=0))
        idx = torch.stack(idx_all, dim=0)  # [B,H,M]

        denom = (S * S).sum(dim=-1).clamp_min(1e-12)
        energy = ((S[..., :M] * S[..., :M]).sum(dim=-1) / denom).mean()
        condition = torch.stack(conditions).mean()
        return idx, {
            "qdeim_rank_energy": energy.to(k.dtype),
            "qdeim_condition": condition.to(k.dtype),
            "qdeim_headwise": torch.tensor(1.0, device=k.device, dtype=k.dtype),
            "qdeim_attention_weighted": torch.tensor(1.0, device=k.device, dtype=k.dtype),
            "head_attention_score_mean": score_work.mean().to(k.dtype),
            "head_attention_weight_mean": weights.mean().to(k.dtype),
        }

    def _adaptive_attention_weighted_qdeim_select_indices_headwise(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_score: torch.Tensor,
        valid_mask: torch.Tensor,
        M_max: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Adaptive-Order head-wise Attention-Weighted Q-DEIM.

        For each batch item ``b`` and head ``h``, form the valid historical
        weighted snapshot matrix

            X_tilde_i^(h) = sqrt(a_i^(h) + eps) [K_i^(h), V_i^(h)].

        If its singular values are ``sigma_j``, choose the smallest order

            r_t^(h) = min { r : sum_{j<=r} sigma_j^2 / sum_j sigma_j^2
                                  >= 1 - adaptive_rom_eps },

        then clamp it to ``adaptive_min_rank <= r_t^(h) <= M_max`` and to the
        available numerical dimensions. Q-DEIM is applied to U[:, :r_t^(h)].

        Because different heads can have different orders, returned indices are
        padded to the largest selected order in the current batch/layer. The
        accompanying boolean mask identifies real landmarks; padded entries are
        never allowed to receive attention.
        """
        if k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
            raise ValueError("Adaptive AW-HQDEIM expects matching [B,H,N,Dh] K/V tensors")
        if attention_score.ndim != 3 or attention_score.shape != k.shape[:3]:
            raise ValueError("attention_score must be [B,H,N] and match K/V")
        if valid_mask.ndim != 3 or valid_mask.shape != k.shape[:3]:
            raise ValueError("valid_mask must be [B,H,N] and match K/V")

        B, H, N, Dh = k.shape
        feature_dim = 2 * Dh
        M_max = min(int(M_max), feature_dim, N)
        if M_max < 1:
            raise ValueError("Adaptive AW-HQDEIM requires M_max >= 1")

        feature = torch.cat([k, v], dim=-1)
        feature_work = torch.nan_to_num(feature.detach().float())
        score_work = torch.nan_to_num(
            attention_score.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).clamp_min(0.0)
        valid_work = valid_mask.detach().bool()
        weights = torch.sqrt(score_work + float(self.aw_qdeim_eps))
        weighted = feature_work * weights.unsqueeze(-1)

        selected: List[List[torch.Tensor]] = []
        ranks: List[torch.Tensor] = []
        energies: List[torch.Tensor] = []
        residuals: List[torch.Tensor] = []
        conditions: List[torch.Tensor] = []
        target = 1.0 - float(self.adaptive_rom_eps)

        for b in range(B):
            selected_b: List[torch.Tensor] = []
            ranks_b: List[torch.Tensor] = []
            for h in range(H):
                valid_idx = torch.nonzero(valid_work[b, h], as_tuple=False).flatten()
                n_valid = int(valid_idx.numel())
                if n_valid == 0:
                    # This should not occur after the first historical eviction,
                    # but keep the selector total and deterministic.
                    selected_b.append(torch.empty(0, dtype=torch.long, device=k.device))
                    ranks_b.append(torch.tensor(0, dtype=torch.long, device=k.device))
                    energies.append(torch.tensor(1.0, device=k.device))
                    residuals.append(torch.tensor(0.0, device=k.device))
                    conditions.append(torch.tensor(1.0, device=k.device))
                    continue

                X = weighted[b, h].index_select(0, valid_idx)
                U, S, _ = torch.linalg.svd(X, full_matrices=False)
                max_rank = min(M_max, n_valid, int(S.numel()))
                if max_rank < 1:
                    raise RuntimeError("Adaptive AW-HQDEIM encountered empty numerical rank")

                sq = S[:max_rank] * S[:max_rank]
                total_all = (S * S).sum().clamp_min(1e-12)
                cumulative = torch.cumsum(sq, dim=0) / total_all
                if float(total_all.detach().cpu()) <= 1e-11:
                    r = min(max(self.adaptive_min_rank, 1), max_rank)
                else:
                    hit = torch.nonzero(cumulative >= target, as_tuple=False)
                    r_energy = int(hit[0, 0].item()) + 1 if hit.numel() else max_rank
                    r = max(self.adaptive_min_rank, r_energy)
                    r = min(r, max_rank)

                U_r = U[:, :r]
                piv_local = _mgs_cpqr_pivots(U_r.transpose(0, 1), r)
                piv_global = valid_idx.index_select(0, piv_local)
                selected_b.append(piv_global)
                ranks_b.append(torch.tensor(r, dtype=torch.long, device=k.device))

                retained_energy = (S[:r] * S[:r]).sum() / total_all
                energies.append(retained_energy)
                residuals.append((1.0 - retained_energy).clamp_min(0.0))
                ptu = U_r.index_select(0, piv_local)
                try:
                    conditions.append(torch.linalg.cond(ptu))
                except RuntimeError:
                    conditions.append(torch.tensor(float("inf"), device=k.device))
            selected.append(selected_b)
            ranks.append(torch.stack(ranks_b, dim=0))

        rank_tensor = torch.stack(ranks, dim=0)  # [B,H]
        pad_r = max(int(rank_tensor.max().item()), 1)
        idx = torch.zeros(B, H, pad_r, dtype=torch.long, device=k.device)
        out_valid = torch.zeros(B, H, pad_r, dtype=torch.bool, device=k.device)
        for b in range(B):
            for h in range(H):
                sel = selected[b][h]
                r = int(sel.numel())
                if r:
                    idx[b, h, :r] = sel
                    out_valid[b, h, :r] = True

        finite_conditions = [c for c in conditions if bool(torch.isfinite(c).item())]
        condition = (
            torch.stack(finite_conditions).mean()
            if finite_conditions else torch.tensor(float("inf"), device=k.device)
        )
        energy = torch.stack(energies).mean() if energies else torch.tensor(1.0, device=k.device)
        residual = torch.stack(residuals).mean() if residuals else torch.tensor(0.0, device=k.device)
        rank_f = rank_tensor.float()
        return idx, out_valid, {
            "qdeim_rank_energy": energy.to(k.dtype),
            "qdeim_condition": condition.to(k.dtype),
            "qdeim_headwise": torch.tensor(1.0, device=k.device, dtype=k.dtype),
            "qdeim_attention_weighted": torch.tensor(1.0, device=k.device, dtype=k.dtype),
            "qdeim_adaptive_order": torch.tensor(1.0, device=k.device, dtype=k.dtype),
            "adaptive_order_mean": rank_f.mean().to(k.dtype),
            "adaptive_order_min": rank_f.min().to(k.dtype),
            "adaptive_order_max": rank_f.max().to(k.dtype),
            "adaptive_residual_energy_mean": residual.to(k.dtype),
            "adaptive_target_energy": torch.tensor(target, device=k.device, dtype=k.dtype),
            "head_attention_score_mean": score_work[valid_work].mean().to(k.dtype),
            "head_attention_weight_mean": weights[valid_work].mean().to(k.dtype),
        }

    def _uniform_indices(self, pos: torch.Tensor, M: int) -> torch.Tensor:
        """Streaming bounded approximation to uniform historical landmarks.

        Candidate rows are the previous landmarks plus the newly evicted token.
        We choose rows closest to M equally spaced absolute-position targets.
        This never stores the complete history, so it remains a true bounded
        cache rather than an offline oracle.
        """
        B, N = pos.shape
        M = min(M, N)
        if M == N:
            return torch.arange(N, device=pos.device).view(1, N).expand(B, N)

        out: List[torch.Tensor] = []
        for b in range(B):
            p = pos[b].float()
            targets = torch.linspace(float(p.min()), float(p.max()), M, device=pos.device)
            chosen: List[int] = []
            available = torch.ones(N, dtype=torch.bool, device=pos.device)
            for target in targets:
                dist = torch.abs(p - target)
                dist = dist.masked_fill(~available, float("inf"))
                j = int(torch.argmin(dist).item())
                chosen.append(j)
                available[j] = False
            chosen_t = torch.tensor(chosen, device=pos.device, dtype=torch.long)
            # Keep chronological order for interpretability.
            _, order = torch.sort(pos[b].index_select(0, chosen_t))
            out.append(chosen_t.index_select(0, order))
        return torch.stack(out, dim=0)

    def _snapkv_select_indices(
        self,
        score: torch.Tensor,
        pos: torch.Tensor,
        M: int,
    ) -> torch.Tensor:
        """Select per-head SnapKV-style historical positions.

        Args:
            score: [B,H,N] frozen observation-window votes.
            pos:   [B,H,N] absolute positions corresponding to candidate K/V rows.
            M:     number of historical rows retained per head.

        The original SnapKV performs 1-D pooling over prefix vote scores before
        top-k selection to preserve clusters around important positions. Here the
        same operation is applied to the bounded streaming candidate set.
        """
        if score.ndim != 3 or pos.ndim != 3:
            raise ValueError("SnapKV score/pos tensors must be [B,H,N]")
        B, H, N = score.shape
        M = min(int(M), N)
        if M <= 0:
            return torch.empty(B, H, 0, dtype=torch.long, device=score.device)
        if M == N:
            return torch.arange(N, device=score.device).view(1, 1, N).expand(B, H, N)

        # Put candidates in chronological order before pooling.
        chrono = torch.argsort(pos, dim=2)
        score_sorted = self._gather_head_rows(score, chrono).float()
        pos_sorted = self._gather_head_rows(pos, chrono)

        kernel = min(self.snapkv_kernel_size, N)
        if kernel % 2 == 0:
            kernel -= 1
        kernel = max(kernel, 1)
        if kernel > 1:
            pooled = F.max_pool1d(
                score_sorted.reshape(B * H, 1, N),
                kernel_size=kernel,
                stride=1,
                padding=kernel // 2,
            ).reshape(B, H, N)
        else:
            pooled = score_sorted

        # Deterministic tiny tie-break toward newer positions.
        denom = pos_sorted.amax(dim=2, keepdim=True).float().clamp_min(1.0) + 1.0
        ranking = pooled + 1e-8 * (pos_sorted.float() / denom)
        idx_sorted = torch.topk(ranking, k=M, dim=2, largest=True, sorted=False).indices
        idx = self._gather_head_rows(chrono, idx_sorted)

        # Keep the selected K/V rows in chronological order per head.
        selected_pos = self._gather_head_rows(pos, idx)
        order = torch.argsort(selected_pos, dim=2)
        return self._gather_head_rows(idx, order)


    def _compress_history(
        self,
        cache: LayerCache,
        k_old: torch.Tensor,
        v_old: torch.Tensor,
        score_old: torch.Tensor,
        pos_old: torch.Tensor,
        snap_score_old: Optional[torch.Tensor] = None,
        head_score_old: Optional[torch.Tensor] = None,
    ) -> Tuple[LayerCache, Dict[str, torch.Tensor]]:
        """Assimilate one recent-window eviction into the historical policy."""
        mode = self.cache_mode
        M = self.historical_budget
        diag: Dict[str, torch.Tensor] = {}
        cache.hist_seen += 1

        if mode in {"full", "sliding"}:
            # full never reaches here (no eviction); sliding discards the token.
            return cache, diag

        if mode == "streamingllm":
            # StreamingLLM = fixed attention sinks + rolling recent window.
            # The first M tokens that leave the recent window are exactly absolute
            # positions 0..M-1, so retaining them forever realizes the sink cache.
            if cache.hist_k is None or cache.hist_k.size(2) < M:
                cache.hist_k = self._append_token_4d(cache.hist_k, k_old)
                cache.hist_v = self._append_token_4d(cache.hist_v, v_old)
                cache.hist_score = self._append_token_2d(cache.hist_score, score_old)
                cache.hist_pos = self._append_token_2d(cache.hist_pos, pos_old)
            return cache, diag

        if mode == "snapkv":
            # Per-head streaming analogue of SnapKV. A token accumulates attention
            # votes only while it is inside the recent observation window. Once it
            # leaves, its vote is frozen. Historical candidates are max-pooled and
            # top-M selected independently for every head.
            if snap_score_old is None:
                raise RuntimeError("SnapKV eviction requires per-head observation-window scores")
            pos_old_h = pos_old[:, None].expand(-1, self.num_heads)
            cand_k = self._append_token_4d(cache.hist_k, k_old)
            cand_v = self._append_token_4d(cache.hist_v, v_old)
            cand_score = self._append_token_3d(cache.snap_hist_score, snap_score_old)
            cand_pos = self._append_token_3d(cache.snap_hist_pos, pos_old_h)
            N = cand_k.size(2)

            if N <= M:
                cache.hist_k = cand_k
                cache.hist_v = cand_v
                cache.snap_hist_score = cand_score
                cache.snap_hist_pos = cand_pos
                return cache, diag

            idx_h = self._snapkv_select_indices(cand_score, cand_pos, M)
            cache.hist_k = self._gather_kv_headwise(cand_k, idx_h)
            cache.hist_v = self._gather_kv_headwise(cand_v, idx_h)
            cache.snap_hist_score = self._gather_head_rows(cand_score, idx_h)
            cache.snap_hist_pos = self._gather_head_rows(cand_pos, idx_h)
            diag["snapkv_vote_mean"] = cache.snap_hist_score.mean().to(k_old.dtype)
            return cache, diag

        if mode == "global_qdeim_kv":
            # Diagnostic oracle: preserve the complete evicted historical KV set,
            # then rerun token-wise Q-DEIM([K,V]) on ALL historical candidates.
            # Only M selected rows enter attention, but the oracle archive itself
            # grows with history and therefore must not be interpreted as a
            # deployable bounded-memory cache.
            cache.oracle_k = self._append_token_4d(cache.oracle_k, k_old)
            cache.oracle_v = self._append_token_4d(cache.oracle_v, v_old)
            cache.oracle_score = self._append_token_2d(cache.oracle_score, score_old)
            cache.oracle_pos = self._append_token_2d(cache.oracle_pos, pos_old)
            N = cache.oracle_k.size(2)

            if N <= M:
                cache.hist_k = cache.oracle_k
                cache.hist_v = cache.oracle_v
                cache.hist_score = cache.oracle_score
                cache.hist_pos = cache.oracle_pos
                diag["oracle_history_tokens"] = torch.tensor(
                    float(N), device=k_old.device, dtype=k_old.dtype
                )
                return cache, diag

            idx, qdiag = self._qdeim_select_indices(
                cache.oracle_k, cache.oracle_v, "kv", M
            )
            diag.update(qdiag)
            cache.hist_k = self._gather_kv(cache.oracle_k, idx)
            cache.hist_v = self._gather_kv(cache.oracle_v, idx)
            cache.hist_score = self._gather_rows(cache.oracle_score, idx)
            cache.hist_pos = self._gather_rows(cache.oracle_pos, idx)
            diag["oracle_history_tokens"] = torch.tensor(
                float(N), device=k_old.device, dtype=k_old.dtype
            )
            return cache, diag

        if mode == "adaptive_aw_hqdeim":
            # Adaptive-Order AW-HQDEIM: bounded streaming reduced-order memory.
            # Previous retained landmarks plus the newly evicted exact token form
            # the candidate set. Each (batch, head) independently determines its
            # intrinsic weighted reduced order from singular-value energy.
            if head_score_old is None:
                raise RuntimeError("Adaptive AW-HQDEIM eviction requires [B,H] head scores")

            pos_old_h = pos_old[:, None].expand(-1, self.num_heads)
            cand_k = self._append_token_4d(cache.hist_k, k_old)
            cand_v = self._append_token_4d(cache.hist_v, v_old)
            cand_score_h = self._append_token_3d(cache.head_hist_score, head_score_old)
            cand_pos_h = self._append_token_3d(cache.head_hist_pos, pos_old_h)

            if cache.head_hist_valid is None:
                old_valid = None
            else:
                old_valid = cache.head_hist_valid
            new_valid = torch.ones(
                k_old.size(0), self.num_heads, 1, device=k_old.device, dtype=torch.bool
            )
            cand_valid = new_valid if old_valid is None else torch.cat([old_valid, new_valid], dim=2)

            idx_h, selected_valid, qdiag = (
                self._adaptive_attention_weighted_qdeim_select_indices_headwise(
                    cand_k, cand_v, cand_score_h, cand_valid, M
                )
            )
            diag.update(qdiag)
            cache.hist_k = self._gather_kv_headwise(cand_k, idx_h)
            cache.hist_v = self._gather_kv_headwise(cand_v, idx_h)
            cache.head_hist_score = self._gather_head_rows(cand_score_h, idx_h)
            cache.head_hist_pos = self._gather_head_rows(cand_pos_h, idx_h)
            cache.head_hist_valid = selected_valid

            # Zero padded entries and place them after real chronological entries.
            valid_f = selected_valid.unsqueeze(-1).to(cache.hist_k.dtype)
            cache.hist_k = cache.hist_k * valid_f
            cache.hist_v = cache.hist_v * valid_f
            cache.head_hist_score = cache.head_hist_score * selected_valid.to(cache.head_hist_score.dtype)
            sentinel = torch.full_like(cache.head_hist_pos, torch.iinfo(cache.head_hist_pos.dtype).max)
            sortable_pos = torch.where(selected_valid, cache.head_hist_pos, sentinel)
            order_h = torch.argsort(sortable_pos, dim=2)
            cache.hist_k = self._gather_kv_headwise(cache.hist_k, order_h)
            cache.hist_v = self._gather_kv_headwise(cache.hist_v, order_h)
            cache.head_hist_score = self._gather_head_rows(cache.head_hist_score, order_h)
            cache.head_hist_pos = self._gather_head_rows(cache.head_hist_pos, order_h)
            cache.head_hist_valid = self._gather_head_rows(
                cache.head_hist_valid.to(torch.long), order_h
            ).bool()
            cache.hist_score = None
            cache.hist_pos = None
            return cache, diag

        if mode == "aw_qdeim_kv_headwise":
            # Proposed method: Head-wise Attention-Weighted Q-DEIM.
            # Each head has both its own retained KV rows and its own cumulative
            # attention scores. The newly evicted token carries the head-specific
            # attention it accumulated while residing in the exact recent window.
            if head_score_old is None:
                raise RuntimeError(
                    "Head-wise Attention-Weighted Q-DEIM eviction requires [B,H] head scores"
                )
            pos_old_h = pos_old[:, None].expand(-1, self.num_heads)
            cand_k = self._append_token_4d(cache.hist_k, k_old)
            cand_v = self._append_token_4d(cache.hist_v, v_old)
            cand_score_h = self._append_token_3d(cache.head_hist_score, head_score_old)
            cand_pos_h = self._append_token_3d(cache.head_hist_pos, pos_old_h)
            N = cand_k.size(2)

            if N <= M:
                cache.hist_k = cand_k
                cache.hist_v = cand_v
                cache.head_hist_score = cand_score_h
                cache.head_hist_pos = cand_pos_h
                cache.hist_score = None
                cache.hist_pos = None
                return cache, diag

            idx_h, qdiag = self._attention_weighted_qdeim_select_indices_headwise(
                cand_k, cand_v, cand_score_h, M
            )
            diag.update(qdiag)
            cache.hist_k = self._gather_kv_headwise(cand_k, idx_h)
            cache.hist_v = self._gather_kv_headwise(cand_v, idx_h)
            cache.head_hist_score = self._gather_head_rows(cand_score_h, idx_h)
            cache.head_hist_pos = self._gather_head_rows(cand_pos_h, idx_h)

            # Keep head-specific rows chronologically ordered. The same permutation
            # must be applied to K, V, positions, and cumulative attention scores.
            order_h = torch.argsort(cache.head_hist_pos, dim=2)
            cache.hist_k = self._gather_kv_headwise(cache.hist_k, order_h)
            cache.hist_v = self._gather_kv_headwise(cache.hist_v, order_h)
            cache.head_hist_score = self._gather_head_rows(cache.head_hist_score, order_h)
            cache.head_hist_pos = self._gather_head_rows(cache.head_hist_pos, order_h)
            cache.hist_score = None
            cache.hist_pos = None
            return cache, diag

        if mode == "qdeim_kv_headwise":
            # Bounded streaming Q-DEIM independently per head. Previous per-head
            # landmarks plus the newly evicted token form the candidate set.
            # Unlike token-wise Q-DEIM, head h may retain a different token set.
            pos_old_h = pos_old[:, None].expand(-1, self.num_heads)
            cand_k = self._append_token_4d(cache.hist_k, k_old)
            cand_v = self._append_token_4d(cache.hist_v, v_old)
            cand_pos_h = self._append_token_3d(cache.head_hist_pos, pos_old_h)
            N = cand_k.size(2)

            if N <= M:
                cache.hist_k = cand_k
                cache.hist_v = cand_v
                cache.head_hist_pos = cand_pos_h
                # hist_score has no unambiguous token meaning when each head has
                # different positions, so it is intentionally unused.
                cache.hist_score = None
                cache.hist_pos = None
                return cache, diag

            idx_h, qdiag = self._qdeim_select_indices_headwise(cand_k, cand_v, M)
            diag.update(qdiag)
            cache.hist_k = self._gather_kv_headwise(cand_k, idx_h)
            cache.hist_v = self._gather_kv_headwise(cand_v, idx_h)
            cache.head_hist_pos = self._gather_head_rows(cand_pos_h, idx_h)

            # Chronological order is not required by attention, but keeping each
            # head's rows ordered makes diagnostics and debugging easier.
            order_h = torch.argsort(cache.head_hist_pos, dim=2)
            cache.hist_k = self._gather_kv_headwise(cache.hist_k, order_h)
            cache.hist_v = self._gather_kv_headwise(cache.hist_v, order_h)
            cache.head_hist_pos = self._gather_head_rows(cache.head_hist_pos, order_h)
            cache.hist_score = None
            cache.hist_pos = None
            return cache, diag

        if mode == "random":
            if cache.hist_k is None or cache.hist_k.size(2) < M:
                cache.hist_k = self._append_token_4d(cache.hist_k, k_old)
                cache.hist_v = self._append_token_4d(cache.hist_v, v_old)
                cache.hist_score = self._append_token_2d(cache.hist_score, score_old)
                cache.hist_pos = self._append_token_2d(cache.hist_pos, pos_old)
                return cache, diag

            # Exact streaming reservoir sampling: each historical token seen so
            # far has equal probability M / hist_seen of residing in the cache.
            B = k_old.size(0)
            for b in range(B):
                j = int(torch.randint(0, cache.hist_seen, (1,), device=k_old.device).item())
                if j < M:
                    cache.hist_k[b, :, j, :] = k_old[b]
                    cache.hist_v[b, :, j, :] = v_old[b]
                    cache.hist_score[b, j] = score_old[b]
                    cache.hist_pos[b, j] = pos_old[b]
            # Sort reservoir by position for easier diagnostics; attention itself
            # is permutation invariant over the KV set.
            order = torch.argsort(cache.hist_pos, dim=1)
            cache.hist_k = self._gather_kv(cache.hist_k, order)
            cache.hist_v = self._gather_kv(cache.hist_v, order)
            cache.hist_score = self._gather_rows(cache.hist_score, order)
            cache.hist_pos = self._gather_rows(cache.hist_pos, order)
            return cache, diag

        # Other policies choose M rows from [old retained landmarks ; new eviction].
        cand_k = self._append_token_4d(cache.hist_k, k_old)
        cand_v = self._append_token_4d(cache.hist_v, v_old)
        cand_score = self._append_token_2d(cache.hist_score, score_old)
        cand_pos = self._append_token_2d(cache.hist_pos, pos_old)
        N = cand_k.size(2)

        if N <= M:
            cache.hist_k = cand_k
            cache.hist_v = cand_v
            cache.hist_score = cand_score
            cache.hist_pos = cand_pos
            return cache, diag

        if mode == "uniform":
            idx = self._uniform_indices(cand_pos, M)
        elif mode == "qdeim_k":
            idx, qdiag = self._qdeim_select_indices(cand_k, cand_v, "k", M)
            diag.update(qdiag)
        elif mode in {"qdeim_kv", "acl_qdeim_kv"}:
            # Stage II for ACL-QDEIM-KV is exactly the same bounded historical
            # Q-DEIM([K,V]) update as qdeim_kv. Its distinction is Stage I:
            # local_window is a frozen attention-calibrated W* rather than an
            # arbitrary hand-chosen window. No full-attention operation occurs
            # inside this online cache update.
            idx, qdiag = self._qdeim_select_indices(cand_k, cand_v, "kv", M)
            diag.update(qdiag)
        elif mode == "h2o":
            # Token-level cumulative attention score averaged over heads.
            # Tie-break toward newer tokens by adding a tiny normalized position term.
            pos_scale = cand_pos.float() / max(float(cand_pos.max().item()) + 1.0, 1.0)
            ranking_score = cand_score.float() + 1e-8 * pos_scale
            idx = torch.topk(ranking_score, k=M, dim=1, largest=True, sorted=False).indices
            # Chronological order after selection.
            selected_pos = self._gather_rows(cand_pos, idx)
            order = torch.argsort(selected_pos, dim=1)
            idx = self._gather_rows(idx, order)
        else:
            raise RuntimeError(f"Unexpected cache mode: {mode}")

        cache.hist_k = self._gather_kv(cand_k, idx)
        cache.hist_v = self._gather_kv(cand_v, idx)
        cache.hist_score = self._gather_rows(cand_score, idx)
        cache.hist_pos = self._gather_rows(cand_pos, idx)
        return cache, diag

    def full_causal(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Ordinary full causal self-attention for reference training/analysis."""
        if x.ndim != 3:
            raise ValueError("full_causal expects [B,T,d_model]")
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
        alpha = F.softmax(scores, dim=-1)
        heads = torch.matmul(self.attn_dropout(alpha), v)
        merged = heads.transpose(1, 2).contiguous().view(B, T, self.d_model)
        out = self.out_dropout(self.o_proj(merged))
        return out, alpha if return_attention else None

    def step(
        self,
        x_t: torch.Tensor,
        position: int,
        cache: LayerCache,
    ) -> Tuple[torch.Tensor, LayerCache, Dict[str, torch.Tensor]]:
        """One cached autoregressive attention step."""
        q = self._split_heads(self.q_proj(x_t))
        k = self._split_heads(self.k_proj(x_t))
        v = self._split_heads(self.v_proj(x_t))
        B = x_t.size(0)
        diag: Dict[str, torch.Tensor] = {}

        # Full cache: never evict; local_k/local_v simply contain the entire prefix.
        if self.cache_mode != "full":
            if cache.local_k is not None and cache.local_k.size(2) >= self.local_window:
                k_old = cache.local_k[:, :, 0, :]
                v_old = cache.local_v[:, :, 0, :]
                score_old = cache.local_score[:, 0]
                pos_old = cache.local_pos[:, 0]
                snap_score_old = (
                    cache.snap_local_score[:, :, 0]
                    if self.cache_mode == "snapkv" and cache.snap_local_score is not None
                    else None
                )
                head_score_old = (
                    cache.head_local_score[:, :, 0]
                    if self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}
                    and cache.head_local_score is not None
                    else None
                )
                cache, cdiag = self._compress_history(
                    cache,
                    k_old,
                    v_old,
                    score_old,
                    pos_old,
                    snap_score_old=snap_score_old,
                    head_score_old=head_score_old,
                )
                diag.update(cdiag)
                cache.local_k = cache.local_k[:, :, 1:, :]
                cache.local_v = cache.local_v[:, :, 1:, :]
                cache.local_score = cache.local_score[:, 1:]
                cache.local_pos = cache.local_pos[:, 1:]
                if cache.snap_local_score is not None:
                    cache.snap_local_score = cache.snap_local_score[:, :, 1:]
                if cache.head_local_score is not None:
                    cache.head_local_score = cache.head_local_score[:, :, 1:]

        # Append current token to exact recent region.
        cache.local_k = self._append_token_4d(cache.local_k, k)
        cache.local_v = self._append_token_4d(cache.local_v, v)
        zero_score = torch.zeros(B, device=x_t.device, dtype=x_t.dtype)
        pos = torch.full((B,), int(position), device=x_t.device, dtype=torch.long)
        cache.local_score = self._append_token_2d(cache.local_score, zero_score)
        cache.local_pos = self._append_token_2d(cache.local_pos, pos)
        if self.cache_mode == "snapkv":
            zero_head_score = torch.zeros(
                B, self.num_heads, device=x_t.device, dtype=x_t.dtype
            )
            cache.snap_local_score = self._append_token_3d(
                cache.snap_local_score, zero_head_score
            )
        elif self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}:
            zero_head_score = torch.zeros(
                B, self.num_heads, device=x_t.device, dtype=x_t.dtype
            )
            cache.head_local_score = self._append_token_3d(
                cache.head_local_score, zero_head_score
            )

        if self.cache_mode in {"full", "sliding"} or cache.hist_k is None:
            active_k = cache.local_k
            active_v = cache.local_v
            hist_n = 0
            historical_valid = None
        else:
            active_k = torch.cat([cache.hist_k, cache.local_k], dim=2)
            active_v = torch.cat([cache.hist_v, cache.local_v], dim=2)
            hist_n = cache.hist_k.size(2)  # dense/padded historical axis length
            historical_valid = (
                cache.head_hist_valid
                if self.cache_mode == "adaptive_aw_hqdeim" else None
            )

        scores = torch.matmul(q.unsqueeze(2), active_k.transpose(-2, -1)).squeeze(2)
        scores = scores / math.sqrt(self.head_dim)
        if historical_valid is not None and hist_n > 0:
            invalid_hist = ~historical_valid
            scores[:, :, :hist_n] = scores[:, :, :hist_n].masked_fill(
                invalid_hist, float("-inf")
            )
        alpha = F.softmax(scores, dim=-1)
        heads = torch.matmul(self.attn_dropout(alpha).unsqueeze(2), active_v).squeeze(2)
        out = self.out_dropout(self.o_proj(self._merge_heads(heads)))

        # Attention-derived importance state. H2O keeps accumulating attention
        # on historical + recent tokens. SnapKV instead accumulates per-head votes
        # only while tokens are in the newest-W observation window, then freezes
        # those votes once the tokens become historical.
        attn_head_score = alpha.detach().to(cache.local_score.dtype)
        attn_token_score = attn_head_score.mean(dim=1)
        if self.cache_mode == "snapkv":
            local_head_score = attn_head_score[:, :, hist_n:] if hist_n > 0 else attn_head_score
            assert cache.snap_local_score is not None
            cache.snap_local_score = cache.snap_local_score + local_head_score
            # Keep token-level recent scores only as a compact diagnostic.
            local_token_score = (
                attn_token_score[:, hist_n:] if hist_n > 0 else attn_token_score
            )
            cache.local_score = cache.local_score + local_token_score
        elif self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}:
            # The proposed methods must preserve the *actual head-specific*
            # cumulative attention a_i^(h), not the mean over heads. Historical
            # positions differ per head, but alpha[:,h,:hist_n] is aligned with
            # head h's own retained historical rows, so the update is well-defined.
            assert cache.head_local_score is not None
            if hist_n > 0:
                assert cache.head_hist_score is not None
                cache.head_hist_score = (
                    cache.head_hist_score + attn_head_score[:, :, :hist_n]
                )
                if self.cache_mode == "adaptive_aw_hqdeim" and cache.head_hist_valid is not None:
                    cache.head_hist_score = cache.head_hist_score * cache.head_hist_valid.to(
                        cache.head_hist_score.dtype
                    )
                cache.head_local_score = (
                    cache.head_local_score + attn_head_score[:, :, hist_n:]
                )
                cache.local_score = (
                    cache.local_score + attn_token_score[:, hist_n:]
                )
            else:
                cache.head_local_score = cache.head_local_score + attn_head_score
                cache.local_score = cache.local_score + attn_token_score
        elif self.cache_mode == "qdeim_kv_headwise":
            # Historical positions differ across heads, so a single [B,M]
            # cumulative score has no well-defined meaning. Only update the
            # shared recent-window token scores.
            local_token_score = (
                attn_token_score[:, hist_n:] if hist_n > 0 else attn_token_score
            )
            cache.local_score = cache.local_score + local_token_score
        elif hist_n > 0:
            if cache.hist_score is not None:
                cache.hist_score = cache.hist_score + attn_token_score[:, :hist_n]
            cache.local_score = cache.local_score + attn_token_score[:, hist_n:]
        else:
            cache.local_score = cache.local_score + attn_token_score

        if self.cache_mode == "adaptive_aw_hqdeim" and cache.head_hist_valid is not None:
            order_per_head = cache.head_hist_valid.sum(dim=2).float()
            logical_hist = order_per_head.mean()
            logical_active = logical_hist + float(cache.local_k.size(2))
            diag["active_kv_tokens"] = logical_active.to(x_t.dtype)
            diag["allocated_active_kv_tokens"] = torch.tensor(
                float(active_k.size(2)), device=x_t.device, dtype=x_t.dtype
            )
            diag["historical_tokens"] = logical_hist.to(x_t.dtype)
            diag["adaptive_order_mean"] = order_per_head.mean().to(x_t.dtype)
            diag["adaptive_order_min"] = order_per_head.min().to(x_t.dtype)
            diag["adaptive_order_max"] = order_per_head.max().to(x_t.dtype)
        else:
            diag["active_kv_tokens"] = torch.tensor(
                float(active_k.size(2)), device=x_t.device, dtype=x_t.dtype
            )
            diag["historical_tokens"] = torch.tensor(
                float(hist_n), device=x_t.device, dtype=x_t.dtype
            )
        if cache.hist_score is not None and cache.hist_score.numel() > 0:
            diag["historical_score_mean"] = cache.hist_score.mean()
        if cache.snap_hist_score is not None and cache.snap_hist_score.numel() > 0:
            diag["snapkv_vote_mean"] = cache.snap_hist_score.mean().to(x_t.dtype)
        if cache.head_hist_score is not None and cache.head_hist_score.numel() > 0:
            diag["head_attention_score_mean"] = cache.head_hist_score.mean().to(x_t.dtype)
        if cache.oracle_k is not None:
            diag["oracle_history_tokens"] = torch.tensor(
                float(cache.oracle_k.size(2)), device=x_t.device, dtype=x_t.dtype
            )
        return out, cache, diag


# =============================================================================
# 4. GPT decoder
# =============================================================================


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_mult: float, dropout: float):
        super().__init__()
        hidden = int(round(ff_mult * d_model))
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KVCacheDecoderBlock(nn.Module):
    def __init__(self, config: "ModelConfig"):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = KVCacheSelfAttention(
            d_model=config.d_model,
            num_heads=config.num_heads,
            local_window=config.local_window,
            historical_budget=config.historical_budget,
            dropout=config.dropout,
            snapkv_kernel_size=config.snapkv_kernel_size,
            aw_qdeim_eps=config.aw_qdeim_eps,
            adaptive_rom_eps=config.adaptive_rom_eps,
            adaptive_min_rank=config.adaptive_min_rank,
        )
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config.d_model, config.ff_mult, config.dropout)

    def full_causal(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, alpha = self.attn.full_causal(self.ln1(x), return_attention)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, alpha

    def step(
        self,
        x_t: torch.Tensor,
        position: int,
        cache: LayerCache,
    ) -> Tuple[torch.Tensor, LayerCache, Dict[str, torch.Tensor]]:
        attn_out, cache, diag = self.attn.step(self.ln1(x_t), position, cache)
        x_t = x_t + attn_out
        x_t = x_t + self.ffn(self.ln2(x_t))
        return x_t, cache, diag


@dataclass
class ModelConfig:
    vocab_size: int = 256
    max_seq_len: int = 1024
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 4
    ff_mult: float = 4.0
    dropout: float = 0.1
    local_window: int = 32
    historical_budget: int = 32
    snapkv_kernel_size: int = 5
    aw_qdeim_eps: float = 1e-8
    adaptive_rom_eps: float = 1e-2
    adaptive_min_rank: int = 1


class KVCacheAutoregressiveDecoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([KVCacheDecoderBlock(config) for _ in range(config.num_layers)])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)
        self.runtime_cache_mode = "sliding"
        self.set_cache_policy("sliding", config.local_window, config.historical_budget)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_cache_policy(
        self,
        mode: str,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
    ) -> None:
        W = int(self.config.local_window if local_window is None else local_window)
        M = int(self.config.historical_budget if historical_budget is None else historical_budget)
        self.config.local_window = W
        self.config.historical_budget = M
        for block in self.blocks:
            block.attn.set_cache_config(mode, W, M)
        self.runtime_cache_mode = str(mode).lower().strip()

    def set_snapkv_kernel_size(self, kernel_size: int) -> None:
        kernel_size = int(kernel_size)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("snapkv_kernel_size must be a positive odd integer")
        self.config.snapkv_kernel_size = kernel_size
        for block in self.blocks:
            block.attn.snapkv_kernel_size = kernel_size

    def set_aw_qdeim_eps(self, eps: float) -> None:
        eps = float(eps)
        if eps <= 0.0:
            raise ValueError("aw_qdeim_eps must be > 0")
        self.config.aw_qdeim_eps = eps
        for block in self.blocks:
            block.attn.aw_qdeim_eps = eps

    def set_adaptive_aw_hqdeim_config(self, rom_eps: float, min_rank: int) -> None:
        rom_eps = float(rom_eps)
        min_rank = int(min_rank)
        if not (0.0 <= rom_eps < 1.0):
            raise ValueError("adaptive_rom_eps must be in [0,1)")
        if min_rank < 1:
            raise ValueError("adaptive_min_rank must be >= 1")
        self.config.adaptive_rom_eps = rom_eps
        self.config.adaptive_min_rank = min_rank
        for block in self.blocks:
            block.attn.adaptive_rom_eps = rom_eps
            block.attn.adaptive_min_rank = min_rank

    def init_cache(self) -> List[LayerCache]:
        return [block.attn.init_cache() for block in self.blocks]

    def forward_full_attention(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
    ):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B,T]")
        B, T = input_ids.shape
        if T > self.config.max_seq_len:
            raise ValueError(
                f"T={T} exceeds max_seq_len={self.config.max_seq_len}"
            )
        positions = torch.arange(T, device=input_ids.device, dtype=torch.long)
        positions = positions.unsqueeze(0).expand(B, T)
        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))

        attentions: List[torch.Tensor] = []
        for block in self.blocks:
            x, alpha = block.full_causal(x, return_attention=return_attentions)
            if return_attentions:
                assert alpha is not None
                attentions.append(alpha)

        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return (logits, attentions) if return_attentions else logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_attentions:
            return logits, loss, attentions
        return logits, loss

    def step(
        self,
        token_t: torch.Tensor,
        position: int,
        caches: Optional[List[LayerCache]] = None,
    ) -> Tuple[torch.Tensor, List[LayerCache], Dict[str, List[torch.Tensor]]]:
        if token_t.ndim != 1:
            raise ValueError("token_t must be [B]")
        if position >= self.config.max_seq_len:
            raise ValueError("position exceeds max_seq_len")
        B = token_t.size(0)
        pos = torch.full((B,), int(position), device=token_t.device, dtype=torch.long)
        x = self.drop(self.token_emb(token_t) + self.pos_emb(pos))
        if caches is None:
            caches = self.init_cache()

        new_caches: List[LayerCache] = []
        diag_all: Dict[str, List[torch.Tensor]] = {
            "active_kv_tokens": [],
            "historical_tokens": [],
            "qdeim_rank_energy": [],
            "qdeim_condition": [],
            "historical_score_mean": [],
            "snapkv_vote_mean": [],
            "qdeim_headwise": [],
            "qdeim_attention_weighted": [],
            "head_attention_score_mean": [],
            "head_attention_weight_mean": [],
            "oracle_history_tokens": [],
            "allocated_active_kv_tokens": [],
            "qdeim_adaptive_order": [],
            "adaptive_order_mean": [],
            "adaptive_order_min": [],
            "adaptive_order_max": [],
            "adaptive_residual_energy_mean": [],
            "adaptive_target_energy": [],
        }
        for block, cache in zip(self.blocks, caches):
            x, cache, diag = block.step(x, position, cache)
            new_caches.append(cache)
            for k, v in diag.items():
                diag_all.setdefault(k, []).append(v)
        logits = self.lm_head(self.ln_f(x))
        return logits, new_caches, diag_all

    def forward_cached(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced sequence logits through the actual runtime cache policy."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B,T]")
        B, T = input_ids.shape
        if T > self.config.max_seq_len:
            raise ValueError("Sequence longer than max_seq_len")
        caches = self.init_cache()
        logits_all: List[torch.Tensor] = []
        for t in range(T):
            logits_t, caches, _ = self.step(input_ids[:, t], t, caches)
            logits_all.append(logits_t)
        return torch.stack(logits_all, dim=1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        mode: Optional[str] = None,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        greedy: bool = False,
    ) -> torch.Tensor:
        self.eval()
        if mode is not None:
            self.set_cache_policy(mode, local_window, historical_budget)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.ndim != 2:
            raise ValueError("prompt_ids must be [T] or [B,T]")
        B, T0 = prompt_ids.shape
        if T0 == 0:
            raise ValueError("Prompt must contain at least one token")
        if T0 + max_new_tokens > self.config.max_seq_len:
            raise ValueError("Prompt + generation exceeds max_seq_len")

        caches = self.init_cache()
        logits = None
        for t in range(T0):
            logits, caches, _ = self.step(prompt_ids[:, t], t, caches)
        assert logits is not None

        generated = [prompt_ids]
        current_pos = T0 - 1
        for _ in range(max_new_tokens):
            if temperature <= 0:
                greedy = True
            if greedy:
                next_token = logits.argmax(dim=-1)
            else:
                scaled = logits / max(temperature, 1e-6)
                scaled = top_k_logits(scaled, top_k)
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
            generated.append(next_token.unsqueeze(1))
            current_pos += 1
            logits, caches, _ = self.step(next_token, current_pos, caches)
        return torch.cat(generated, dim=1)

    def cache_memory_report(
        self,
        sequence_length: int,
        mode: Optional[str] = None,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
        bytes_per_element: int = 4,
    ) -> Dict[str, float]:
        mode = self.runtime_cache_mode if mode is None else str(mode).lower().strip()
        W = self.config.local_window if local_window is None else int(local_window)
        M = self.config.historical_budget if historical_budget is None else int(historical_budget)
        T = int(sequence_length)
        L = self.config.num_layers
        d = self.config.d_model

        full_tokens = T
        if mode == "full":
            active_tokens = T
        elif mode == "sliding":
            active_tokens = min(W, T)
        else:
            recent = min(W, T)
            historical = min(M, max(T - recent, 0))
            active_tokens = recent + historical

        full_elements = L * 2 * full_tokens * d
        active_elements = L * 2 * active_tokens * d
        mb = float(bytes_per_element) / (1024 ** 2)

        # global_qdeim_kv is an oracle: attention sees W+M rows, but complete
        # historical KV is retained for global reselection. We therefore report
        # both active-attention compression and deployable storage separately.
        is_oracle = mode == "global_qdeim_kv"
        oracle_storage_tokens = T if is_oracle else active_tokens
        oracle_storage_elements = L * 2 * oracle_storage_tokens * d

        report = {
            "mode": mode,
            "sequence_length": float(T),
            "W": float(W),
            "M": float(M if mode not in {"full", "sliding"} else 0),
            "active_kv_tokens_per_layer": float(active_tokens),
            "full_kv_tokens_per_layer": float(full_tokens),
            "active_kv_mb": active_elements * mb,
            "full_kv_mb": full_elements * mb,
            "compression_ratio_active_over_full": active_elements / max(full_elements, 1),
            "memory_saving_percent": 100.0 * (1.0 - active_elements / max(full_elements, 1)),
            "diagnostic_oracle": bool(is_oracle),
            "deployable_storage_kv_tokens_per_layer": float(oracle_storage_tokens),
            "deployable_storage_kv_mb": oracle_storage_elements * mb,
            "deployable_storage_saving_percent": 100.0 * (
                1.0 - oracle_storage_elements / max(full_elements, 1)
            ),
        }
        if mode == "adaptive_aw_hqdeim":
            report["M_is_cap_not_fixed_order"] = True
            report["memory_values_are_dense_upper_bounds"] = True
            report["adaptive_target_energy"] = 1.0 - float(self.config.adaptive_rom_eps)
            report["adaptive_min_rank"] = float(self.config.adaptive_min_rank)
        return report



# =============================================================================
# Pythia / GPT-NeoX adapter: use pretrained projections/MLP while reusing cache policy
# =============================================================================

class ExternalQKVCacheAttention(KVCacheSelfAttention):
    """
    Cache-policy engine that receives already-projected per-head Q/K/V from GPT-NeoX/Pythia.

    It deliberately does NOT own q_proj/k_proj/v_proj/o_proj parameters.  Pythia's
    pretrained `query_key_value` and `dense` projections are used by
    PythiaKVCacheAutoregressiveDecoder;
    this class only performs cache retention, attention over retained KV rows, and
    the Q-DEIM/H2O/SnapKV bookkeeping.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        local_window: int,
        historical_budget: int,
        snapkv_kernel_size: int = 5,
        aw_qdeim_eps: float = 1e-8,
        adaptive_rom_eps: float = 1e-2,
        adaptive_min_rank: int = 1,
    ):
        nn.Module.__init__(self)
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if local_window < 1 or historical_budget < 1:
            raise ValueError("local_window and historical_budget must be >= 1")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model // num_heads)
        self.local_window = int(local_window)
        self.historical_budget = int(historical_budget)
        self.snapkv_kernel_size = int(snapkv_kernel_size)
        if self.snapkv_kernel_size < 1 or self.snapkv_kernel_size % 2 == 0:
            raise ValueError("snapkv_kernel_size must be a positive odd integer")
        self.aw_qdeim_eps = float(aw_qdeim_eps)
        self.adaptive_rom_eps = float(adaptive_rom_eps)
        self.adaptive_min_rank = int(adaptive_min_rank)
        self.cache_mode = "sliding"

        # Inference benchmark: Pythia is eval/frozen, therefore dropout is inactive.
        self.attn_dropout = nn.Dropout(0.0)
        self.out_dropout = nn.Dropout(0.0)

    def step_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position: int,
        cache: LayerCache,
    ) -> Tuple[torch.Tensor, LayerCache, Dict[str, torch.Tensor]]:
        """
        One GPT-NeoX/Pythia attention step from external Q/K/V.

        q,k,v are [B,H,Dh].  Returned attention output is [B,d_model] BEFORE
        Pythia's pretrained attention.dense projection; the wrapper applies it and the residual.
        """
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("q, k, v must be [B,H,Dh]")
        if q.shape != k.shape or q.shape != v.shape:
            raise ValueError("q, k, v must have identical shapes")
        B, H, Dh = q.shape
        if H != self.num_heads or Dh != self.head_dim:
            raise ValueError(
                f"Expected [B,{self.num_heads},{self.head_dim}], got {tuple(q.shape)}"
            )
        diag: Dict[str, torch.Tensor] = {}

        # Full cache: never evict; local_k/local_v simply contain the entire prefix.
        if self.cache_mode != "full":
            if cache.local_k is not None and cache.local_k.size(2) >= self.local_window:
                k_old = cache.local_k[:, :, 0, :]
                v_old = cache.local_v[:, :, 0, :]
                score_old = cache.local_score[:, 0]
                pos_old = cache.local_pos[:, 0]
                snap_score_old = (
                    cache.snap_local_score[:, :, 0]
                    if self.cache_mode == "snapkv" and cache.snap_local_score is not None
                    else None
                )
                head_score_old = (
                    cache.head_local_score[:, :, 0]
                    if self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}
                    and cache.head_local_score is not None
                    else None
                )
                cache, cdiag = self._compress_history(
                    cache,
                    k_old,
                    v_old,
                    score_old,
                    pos_old,
                    snap_score_old=snap_score_old,
                    head_score_old=head_score_old,
                )
                diag.update(cdiag)
                cache.local_k = cache.local_k[:, :, 1:, :]
                cache.local_v = cache.local_v[:, :, 1:, :]
                cache.local_score = cache.local_score[:, 1:]
                cache.local_pos = cache.local_pos[:, 1:]
                if cache.snap_local_score is not None:
                    cache.snap_local_score = cache.snap_local_score[:, :, 1:]
                if cache.head_local_score is not None:
                    cache.head_local_score = cache.head_local_score[:, :, 1:]

        # Append current token to exact recent region.
        cache.local_k = self._append_token_4d(cache.local_k, k)
        cache.local_v = self._append_token_4d(cache.local_v, v)
        zero_score = torch.zeros(B, device=q.device, dtype=q.dtype)
        pos = torch.full((B,), int(position), device=q.device, dtype=torch.long)
        cache.local_score = self._append_token_2d(cache.local_score, zero_score)
        cache.local_pos = self._append_token_2d(cache.local_pos, pos)
        if self.cache_mode == "snapkv":
            zero_head_score = torch.zeros(
                B, self.num_heads, device=q.device, dtype=q.dtype
            )
            cache.snap_local_score = self._append_token_3d(
                cache.snap_local_score, zero_head_score
            )
        elif self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}:
            zero_head_score = torch.zeros(
                B, self.num_heads, device=q.device, dtype=q.dtype
            )
            cache.head_local_score = self._append_token_3d(
                cache.head_local_score, zero_head_score
            )

        if self.cache_mode in {"full", "sliding"} or cache.hist_k is None:
            active_k = cache.local_k
            active_v = cache.local_v
            hist_n = 0
            historical_valid = None
        else:
            active_k = torch.cat([cache.hist_k, cache.local_k], dim=2)
            active_v = torch.cat([cache.hist_v, cache.local_v], dim=2)
            hist_n = cache.hist_k.size(2)  # dense/padded historical axis length
            historical_valid = (
                cache.head_hist_valid
                if self.cache_mode == "adaptive_aw_hqdeim" else None
            )

        scores = torch.matmul(q.unsqueeze(2), active_k.transpose(-2, -1)).squeeze(2)
        scores = scores / math.sqrt(self.head_dim)
        if historical_valid is not None and hist_n > 0:
            invalid_hist = ~historical_valid
            scores[:, :, :hist_n] = scores[:, :, :hist_n].masked_fill(
                invalid_hist, float("-inf")
            )
        alpha = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        heads = torch.matmul(self.attn_dropout(alpha).unsqueeze(2), active_v).squeeze(2)
        out = self._merge_heads(heads)

        # Attention-derived importance state. H2O keeps accumulating attention
        # on historical + recent tokens. SnapKV instead accumulates per-head votes
        # only while tokens are in the newest-W observation window, then freezes
        # those votes once the tokens become historical.
        attn_head_score = alpha.detach().to(cache.local_score.dtype)
        attn_token_score = attn_head_score.mean(dim=1)
        if self.cache_mode == "snapkv":
            local_head_score = attn_head_score[:, :, hist_n:] if hist_n > 0 else attn_head_score
            assert cache.snap_local_score is not None
            cache.snap_local_score = cache.snap_local_score + local_head_score
            # Keep token-level recent scores only as a compact diagnostic.
            local_token_score = (
                attn_token_score[:, hist_n:] if hist_n > 0 else attn_token_score
            )
            cache.local_score = cache.local_score + local_token_score
        elif self.cache_mode in {"aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"}:
            # The proposed methods must preserve the *actual head-specific*
            # cumulative attention a_i^(h), not the mean over heads. Historical
            # positions differ per head, but alpha[:,h,:hist_n] is aligned with
            # head h's own retained historical rows, so the update is well-defined.
            assert cache.head_local_score is not None
            if hist_n > 0:
                assert cache.head_hist_score is not None
                cache.head_hist_score = (
                    cache.head_hist_score + attn_head_score[:, :, :hist_n]
                )
                if self.cache_mode == "adaptive_aw_hqdeim" and cache.head_hist_valid is not None:
                    cache.head_hist_score = cache.head_hist_score * cache.head_hist_valid.to(
                        cache.head_hist_score.dtype
                    )
                cache.head_local_score = (
                    cache.head_local_score + attn_head_score[:, :, hist_n:]
                )
                cache.local_score = (
                    cache.local_score + attn_token_score[:, hist_n:]
                )
            else:
                cache.head_local_score = cache.head_local_score + attn_head_score
                cache.local_score = cache.local_score + attn_token_score
        elif self.cache_mode == "qdeim_kv_headwise":
            # Historical positions differ across heads, so a single [B,M]
            # cumulative score has no well-defined meaning. Only update the
            # shared recent-window token scores.
            local_token_score = (
                attn_token_score[:, hist_n:] if hist_n > 0 else attn_token_score
            )
            cache.local_score = cache.local_score + local_token_score
        elif hist_n > 0:
            if cache.hist_score is not None:
                cache.hist_score = cache.hist_score + attn_token_score[:, :hist_n]
            cache.local_score = cache.local_score + attn_token_score[:, hist_n:]
        else:
            cache.local_score = cache.local_score + attn_token_score

        if self.cache_mode == "adaptive_aw_hqdeim" and cache.head_hist_valid is not None:
            order_per_head = cache.head_hist_valid.sum(dim=2).float()
            logical_hist = order_per_head.mean()
            logical_active = logical_hist + float(cache.local_k.size(2))
            diag["active_kv_tokens"] = logical_active.to(q.dtype)
            diag["allocated_active_kv_tokens"] = torch.tensor(
                float(active_k.size(2)), device=q.device, dtype=q.dtype
            )
            diag["historical_tokens"] = logical_hist.to(q.dtype)
            diag["adaptive_order_mean"] = order_per_head.mean().to(q.dtype)
            diag["adaptive_order_min"] = order_per_head.min().to(q.dtype)
            diag["adaptive_order_max"] = order_per_head.max().to(q.dtype)
        else:
            diag["active_kv_tokens"] = torch.tensor(
                float(active_k.size(2)), device=q.device, dtype=q.dtype
            )
            diag["historical_tokens"] = torch.tensor(
                float(hist_n), device=q.device, dtype=q.dtype
            )
        if cache.hist_score is not None and cache.hist_score.numel() > 0:
            diag["historical_score_mean"] = cache.hist_score.mean()
        if cache.snap_hist_score is not None and cache.snap_hist_score.numel() > 0:
            diag["snapkv_vote_mean"] = cache.snap_hist_score.mean().to(q.dtype)
        if cache.head_hist_score is not None and cache.head_hist_score.numel() > 0:
            diag["head_attention_score_mean"] = cache.head_hist_score.mean().to(q.dtype)
        if cache.oracle_k is not None:
            diag["oracle_history_tokens"] = torch.tensor(
                float(cache.oracle_k.size(2)), device=q.device, dtype=q.dtype
            )
        return out, cache, diag



class PythiaKVCacheAutoregressiveDecoder(nn.Module):
    """
    Frozen Hugging Face GPT-NeoX/Pythia causal LM with the benchmark's runtime
    KV-cache policies.

    The reference logits come directly from Hugging Face full causal attention.
    The cached path manually executes the SAME frozen GPT-NeoX blocks and changes
    only which historical K/V rows are retained and exposed to attention.

    This adapter is intentionally specialized to EleutherAI Pythia-style
    GPTNeoXForCausalLM models.  It reproduces:
        - token embeddings from ``gpt_neox.embed_in``;
        - input/post-attention LayerNorms;
        - fused ``attention.query_key_value`` projection;
        - partial rotary position embeddings (RoPE) on Q/K;
        - the pretrained ``attention.dense`` output projection;
        - GPT-NeoX parallel or sequential residual formulation;
        - the pretrained MLP and final layer norm;
        - the frozen language-model head.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        local_window: int,
        historical_budget: int,
        snapkv_kernel_size: int = 5,
        aw_qdeim_eps: float = 1e-8,
        adaptive_rom_eps: float = 1e-2,
        adaptive_min_rank: int = 1,
    ):
        super().__init__()
        self.hf_model = hf_model

        if not hasattr(hf_model, "gpt_neox"):
            raise TypeError(
                "This adapter requires a GPTNeoXForCausalLM-style model with .gpt_neox"
            )
        neox = hf_model.gpt_neox
        if not hasattr(neox, "layers") or not hasattr(neox, "embed_in"):
            raise TypeError(
                "This adapter requires GPT-NeoX blocks under hf_model.gpt_neox.layers"
            )

        hf_cfg = hf_model.config
        model_type = str(getattr(hf_cfg, "model_type", ""))
        if model_type and model_type != "gpt_neox":
            raise TypeError(
                f"Expected Hugging Face model_type='gpt_neox', got {model_type!r}"
            )

        d_model = int(getattr(hf_cfg, "hidden_size"))
        num_heads = int(getattr(hf_cfg, "num_attention_heads"))
        num_layers = int(getattr(hf_cfg, "num_hidden_layers"))
        max_seq_len = int(getattr(hf_cfg, "max_position_embeddings", 2048))
        vocab_size = int(hf_cfg.vocab_size)
        intermediate_size = int(getattr(hf_cfg, "intermediate_size", 4 * d_model))

        if d_model % num_heads != 0:
            raise ValueError("Pythia hidden size must be divisible by number of heads")
        if len(neox.layers) != num_layers:
            raise ValueError(
                f"Config says {num_layers} layers but model exposes {len(neox.layers)}"
            )

        self.head_dim = d_model // num_heads
        # Pythia configs historically expose rotary_pct/rotary_emb_base.  Recent
        # Transformers converts these to rope_parameters internally, so support both.
        rope_parameters = getattr(hf_cfg, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            rotary_pct = float(
                rope_parameters.get(
                    "partial_rotary_factor", getattr(hf_cfg, "rotary_pct", 0.25)
                )
            )
            rope_theta = float(
                rope_parameters.get(
                    "rope_theta", getattr(hf_cfg, "rotary_emb_base", 10000.0)
                )
            )
            rope_type = str(rope_parameters.get("rope_type", "default"))
        else:
            rotary_pct = float(getattr(hf_cfg, "rotary_pct", 0.25))
            rope_theta = float(getattr(hf_cfg, "rotary_emb_base", 10000.0))
            rope_scaling = getattr(hf_cfg, "rope_scaling", None)
            rope_type = "default" if not rope_scaling else str(rope_scaling.get("type", "scaled"))

        self.rotary_ndims = int(self.head_dim * rotary_pct)
        if self.rotary_ndims <= 0 or self.rotary_ndims > self.head_dim:
            raise ValueError(
                f"Invalid Pythia rotary dimension {self.rotary_ndims} for head_dim={self.head_dim}"
            )
        if self.rotary_ndims % 2 != 0:
            raise ValueError(
                f"Rotary dimension must be even; got rotary_ndims={self.rotary_ndims}"
            )
        if rope_type not in {"default", "None", "none"}:
            raise NotImplementedError(
                "This research adapter implements Pythia's standard/default RoPE only. "
                f"The loaded config reports rope_type={rope_type!r}."
            )
        self.rope_theta = float(rope_theta)

        self.config = ModelConfig(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            ff_mult=float(intermediate_size) / float(d_model),
            dropout=0.0,
            local_window=int(local_window),
            historical_budget=int(historical_budget),
            snapkv_kernel_size=int(snapkv_kernel_size),
            aw_qdeim_eps=float(aw_qdeim_eps),
            adaptive_rom_eps=float(adaptive_rom_eps),
            adaptive_min_rank=int(adaptive_min_rank),
        )

        self.policy_attn = nn.ModuleList([
            ExternalQKVCacheAttention(
                d_model=d_model,
                num_heads=num_heads,
                local_window=local_window,
                historical_budget=historical_budget,
                snapkv_kernel_size=snapkv_kernel_size,
                aw_qdeim_eps=aw_qdeim_eps,
                adaptive_rom_eps=adaptive_rom_eps,
                adaptive_min_rank=adaptive_min_rank,
            )
            for _ in range(num_layers)
        ])
        self.runtime_cache_mode = "sliding"
        self.set_cache_policy("sliding", local_window, historical_budget)

        # Precompute Pythia's standard inverse frequencies in float32.  The exact
        # cos/sin values for the current absolute position are generated on demand.
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_ndims, 2, dtype=torch.float32)
                / float(self.rotary_ndims)
            )
        )
        self.register_buffer("pythia_inv_freq", inv_freq, persistent=False)

        for p in self.hf_model.parameters():
            p.requires_grad = False
        self.hf_model.eval()

    @property
    def kv_bytes_per_element(self) -> int:
        try:
            return int(next(self.hf_model.parameters()).element_size())
        except StopIteration:
            return 4

    def set_cache_policy(
        self,
        mode: str,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
    ) -> None:
        W = int(self.config.local_window if local_window is None else local_window)
        M = int(self.config.historical_budget if historical_budget is None else historical_budget)
        self.config.local_window = W
        self.config.historical_budget = M
        for engine in self.policy_attn:
            engine.set_cache_config(mode, W, M)
        self.runtime_cache_mode = str(mode).lower().strip()

    def set_snapkv_kernel_size(self, kernel_size: int) -> None:
        kernel_size = int(kernel_size)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("snapkv_kernel_size must be a positive odd integer")
        self.config.snapkv_kernel_size = kernel_size
        for engine in self.policy_attn:
            engine.snapkv_kernel_size = kernel_size

    def set_aw_qdeim_eps(self, eps: float) -> None:
        eps = float(eps)
        if eps <= 0:
            raise ValueError("aw_qdeim_eps must be > 0")
        self.config.aw_qdeim_eps = eps
        for engine in self.policy_attn:
            engine.aw_qdeim_eps = eps

    def set_adaptive_aw_hqdeim_config(self, eps: float, min_rank: int) -> None:
        eps = float(eps)
        min_rank = int(min_rank)
        if not (0.0 <= eps < 1.0):
            raise ValueError("adaptive_rom_eps must be in [0,1)")
        if min_rank < 1:
            raise ValueError("adaptive_min_rank must be >= 1")
        self.config.adaptive_rom_eps = eps
        self.config.adaptive_min_rank = min_rank
        for engine in self.policy_attn:
            engine.adaptive_rom_eps = eps
            engine.adaptive_min_rank = min_rank

    def init_cache(self) -> List[LayerCache]:
        return [engine.init_cache() for engine in self.policy_attn]

    @torch.no_grad()
    def forward_full_attention(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
    ):
        out = self.hf_model(
            input_ids=input_ids,
            use_cache=False,
            output_attentions=bool(return_attentions),
            return_dict=True,
        )
        logits = out.logits
        if targets is None:
            if return_attentions:
                if out.attentions is None:
                    raise RuntimeError(
                        "Hugging Face did not return attention tensors. Load with "
                        "attn_implementation='eager' and use a Transformers version "
                        "that supports output_attentions for GPT-NeoX."
                    )
                return logits, list(out.attentions)
            return logits
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
        if return_attentions:
            if out.attentions is None:
                raise RuntimeError(
                    "Hugging Face did not return attention tensors for Stage-I calibration"
                )
            return logits, loss, list(out.attentions)
        return logits, loss

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_pythia_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply standard Pythia/GPT-NeoX partial RoPE to one decoding position."""
        if q.shape != k.shape or q.ndim != 3:
            raise ValueError("RoPE expects matching q,k with shape [B,H,Dh]")

        # Match Hugging Face GPTNeoXRotaryEmbedding: frequencies are evaluated in
        # fp32, duplicated, then cos/sin are cast back to the Q/K dtype.
        pos = torch.full(
            (q.size(0), 1), float(position), device=q.device, dtype=torch.float32
        )
        inv_freq = self.pythia_inv_freq.to(device=q.device, dtype=torch.float32)
        freqs = pos * inv_freq.unsqueeze(0)  # [B, rotary_ndims/2]
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().to(dtype=q.dtype).unsqueeze(1)  # [B,1,rotary_ndims]
        sin = emb.sin().to(dtype=q.dtype).unsqueeze(1)

        q_rot, q_pass = q[..., : self.rotary_ndims], q[..., self.rotary_ndims :]
        k_rot, k_pass = k[..., : self.rotary_ndims], k[..., self.rotary_ndims :]
        q_rot = (q_rot * cos) + (self._rotate_half(q_rot) * sin)
        k_rot = (k_rot * cos) + (self._rotate_half(k_rot) * sin)
        q = torch.cat([q_rot, q_pass], dim=-1)
        k = torch.cat([k_rot, k_pass], dim=-1)
        return q, k

    @torch.no_grad()
    def step(
        self,
        token_t: torch.Tensor,
        position: int,
        caches: Optional[List[LayerCache]] = None,
    ) -> Tuple[torch.Tensor, List[LayerCache], Dict[str, List[torch.Tensor]]]:
        if token_t.ndim != 1:
            raise ValueError("token_t must be [B]")
        if position >= self.config.max_seq_len:
            raise ValueError(
                f"position={position} exceeds Pythia max_seq_len={self.config.max_seq_len}"
            )
        if caches is None:
            caches = self.init_cache()

        neox = self.hf_model.gpt_neox
        x = neox.embed_in(token_t)
        if hasattr(neox, "emb_dropout"):
            x = neox.emb_dropout(x)

        diag_all: Dict[str, List[torch.Tensor]] = {
            "active_kv_tokens": [],
            "historical_tokens": [],
            "qdeim_rank_energy": [],
            "qdeim_condition": [],
            "historical_score_mean": [],
            "snapkv_vote_mean": [],
            "qdeim_headwise": [],
            "qdeim_attention_weighted": [],
            "head_attention_score_mean": [],
            "head_attention_weight_mean": [],
            "oracle_history_tokens": [],
            "allocated_active_kv_tokens": [],
            "qdeim_adaptive_order": [],
            "adaptive_order_mean": [],
            "adaptive_order_min": [],
            "adaptive_order_max": [],
            "adaptive_residual_energy_mean": [],
            "adaptive_target_energy": [],
        }
        new_caches: List[LayerCache] = []

        for layer, engine, cache in zip(neox.layers, self.policy_attn, caches):
            residual = x
            x_ln = layer.input_layernorm(x)

            # GPT-NeoX fused QKV layout is [B,H,3*Dh] and then chunked into
            # query/key/value along the final dimension.
            qkv = layer.attention.query_key_value(x_ln)
            qkv = qkv.view(token_t.size(0), self.config.num_heads, 3 * self.head_dim)
            q, k, v = qkv.chunk(3, dim=-1)
            q, k = self._apply_pythia_rope(q, k, position)

            attn_merged, cache, diag = engine.step_qkv(q, k, v, position, cache)
            attn_output = layer.attention.dense(attn_merged)
            if hasattr(layer, "post_attention_dropout"):
                attn_output = layer.post_attention_dropout(attn_output)

            use_parallel = bool(
                getattr(
                    layer,
                    "use_parallel_residual",
                    getattr(self.hf_model.config, "use_parallel_residual", True),
                )
            )
            if use_parallel:
                mlp_output = layer.mlp(layer.post_attention_layernorm(residual))
                if hasattr(layer, "post_mlp_dropout"):
                    mlp_output = layer.post_mlp_dropout(mlp_output)
                x = residual + attn_output + mlp_output
            else:
                attn_residual = residual + attn_output
                mlp_output = layer.mlp(layer.post_attention_layernorm(attn_residual))
                if hasattr(layer, "post_mlp_dropout"):
                    mlp_output = layer.post_mlp_dropout(mlp_output)
                x = attn_residual + mlp_output

            new_caches.append(cache)
            for key, value in diag.items():
                diag_all.setdefault(key, []).append(value)

        x = neox.final_layer_norm(x)
        logits = self.hf_model.lm_head(x)
        return logits, new_caches, diag_all

    @torch.no_grad()
    def forward_cached(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [B,T]")
        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError("Sequence longer than Pythia positional limit")
        caches = self.init_cache()
        logits_all: List[torch.Tensor] = []
        for t in range(input_ids.size(1)):
            logits_t, caches, _ = self.step(input_ids[:, t], t, caches)
            logits_all.append(logits_t)
        return torch.stack(logits_all, dim=1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        mode: Optional[str] = None,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 0,
        greedy: bool = False,
    ) -> torch.Tensor:
        self.eval()
        if mode is not None:
            self.set_cache_policy(mode, local_window, historical_budget)
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.ndim != 2:
            raise ValueError("prompt_ids must be [T] or [B,T]")
        if prompt_ids.size(1) + max_new_tokens > self.config.max_seq_len:
            raise ValueError("Prompt + generation exceeds Pythia positional limit")

        caches = self.init_cache()
        logits = None
        for t in range(prompt_ids.size(1)):
            logits, caches, _ = self.step(prompt_ids[:, t], t, caches)
        assert logits is not None

        generated = [prompt_ids]
        current_pos = prompt_ids.size(1) - 1
        for _ in range(max_new_tokens):
            if temperature <= 0:
                greedy = True
            if greedy:
                next_token = logits.argmax(dim=-1)
            else:
                scaled = logits / max(float(temperature), 1e-6)
                scaled = top_k_logits(scaled, int(top_k))
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
            generated.append(next_token.unsqueeze(1))
            current_pos += 1
            logits, caches, _ = self.step(next_token, current_pos, caches)
        return torch.cat(generated, dim=1)

    def cache_memory_report(
        self,
        sequence_length: int,
        mode: Optional[str] = None,
        local_window: Optional[int] = None,
        historical_budget: Optional[int] = None,
        bytes_per_element: Optional[int] = None,
    ) -> Dict[str, float]:
        mode = self.runtime_cache_mode if mode is None else str(mode).lower().strip()
        W = self.config.local_window if local_window is None else int(local_window)
        M = self.config.historical_budget if historical_budget is None else int(historical_budget)
        T = int(sequence_length)
        L = self.config.num_layers
        d = self.config.d_model
        bpe = int(self.kv_bytes_per_element if bytes_per_element is None else bytes_per_element)

        full_tokens = T
        if mode == "full":
            active_tokens = T
        elif mode == "sliding":
            active_tokens = min(W, T)
        else:
            recent = min(W, T)
            historical = min(M, max(T - recent, 0))
            active_tokens = recent + historical

        full_elements = L * 2 * full_tokens * d
        active_elements = L * 2 * active_tokens * d
        mb = float(bpe) / (1024 ** 2)

        is_oracle = mode == "global_qdeim_kv"
        storage_tokens = T if is_oracle else active_tokens
        storage_elements = L * 2 * storage_tokens * d

        report = {
            "mode": mode,
            "sequence_length": float(T),
            "W": float(W),
            "M": float(M if mode not in {"full", "sliding"} else 0),
            "active_kv_tokens_per_layer": float(active_tokens),
            "full_kv_tokens_per_layer": float(full_tokens),
            "active_kv_mb": active_elements * mb,
            "full_kv_mb": full_elements * mb,
            "compression_ratio_active_over_full": active_elements / max(full_elements, 1),
            "memory_saving_percent": 100.0 * (1.0 - active_elements / max(full_elements, 1)),
            "diagnostic_oracle": bool(is_oracle),
            "deployable_storage_kv_tokens_per_layer": float(storage_tokens),
            "deployable_storage_kv_mb": storage_elements * mb,
            "deployable_storage_saving_percent": 100.0 * (
                1.0 - storage_elements / max(full_elements, 1)
            ),
            "bytes_per_kv_element": float(bpe),
        }
        if mode == "adaptive_aw_hqdeim":
            report["M_is_cap_not_fixed_order"] = True
            report["memory_values_are_dense_upper_bounds"] = True
            report["adaptive_target_energy"] = 1.0 - float(self.config.adaptive_rom_eps)
            report["adaptive_min_rank"] = float(self.config.adaptive_min_rank)
        return report


def load_pythia_token_stream(
    text_file: Optional[str],
    demo: bool,
    tokenizer,
    max_tokens: int = 0,
) -> torch.Tensor:
    if text_file:
        text = Path(text_file).read_text(encoding="utf-8")
    elif demo:
        text = (
            "KV-cache compression should preserve local context and informative "
            "long-range states while reducing memory. Pythia-2.8B provides a fixed "
            "pretrained GPT-NeoX reference model for a controlled cache-policy comparison.\n"
        ) * 500
    else:
        raise ValueError("Provide --text_file or --demo")

    # Avoid tokenizer warnings for a corpus longer than the model context window.
    old_max = getattr(tokenizer, "model_max_length", None)
    try:
        tokenizer.model_max_length = int(1e30)
        ids = tokenizer.encode(text, add_special_tokens=False)
    finally:
        if old_max is not None:
            tokenizer.model_max_length = old_max

    if max_tokens and max_tokens > 0:
        ids = ids[: int(max_tokens)]
    if len(ids) < 3:
        raise ValueError("Tokenized corpus is too short")
    return torch.tensor(ids, dtype=torch.long)


def _resolve_hf_dtype(name: str, device: torch.device):
    key = str(name).strip().lower()
    if device.type == "cpu":
        if key not in {"auto", "float32", "fp32"}:
            print("CPU mode: forcing float32 for reliable Pythia/SVD evaluation")
        return torch.float32
    if key in {"auto", ""}:
        return None
    if key in {"float32", "fp32"}:
        return torch.float32
    if key in {"float16", "fp16", "half"}:
        return torch.float16
    if key in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError("--dtype must be auto,float32,float16,bfloat16")


def load_frozen_pythia(
    model_name: str,
    device: torch.device,
    dtype_name: str = "auto",
    local_files_only: bool = False,
    low_cpu_mem_usage: bool = True,
):
    """Load a frozen GPT-NeoX/Pythia model with memory-conscious CPU loading.

    Pythia-2.8B is large enough that avoiding an unnecessary second host-memory
    copy during ``from_pretrained`` is useful on a 32-GB laptop.  We therefore
    request Hugging Face's ``low_cpu_mem_usage`` path by default.  The fallback
    sequence keeps compatibility with older Transformers releases that may use
    ``torch_dtype`` instead of ``dtype`` or may not accept
    ``attn_implementation`` / ``low_cpu_mem_usage``.
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required. Install with: pip install 'transformers>=4.40' "
            "safetensors"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=bool(local_files_only),
    )
    dtype = _resolve_hf_dtype(dtype_name, device)

    common = {
        "local_files_only": bool(local_files_only),
        # Required when Stage-I attention calibration requests output_attentions.
        "attn_implementation": "eager",
    }
    if low_cpu_mem_usage:
        common["low_cpu_mem_usage"] = True

    attempts: List[Dict] = []

    # Current Transformers spelling.
    kw = dict(common)
    if dtype is not None:
        kw["dtype"] = dtype
    attempts.append(kw)

    # Older Transformers spelling.
    kw = dict(common)
    if dtype is not None:
        kw["torch_dtype"] = dtype
    attempts.append(kw)

    # Older releases may not accept low_cpu_mem_usage.
    if low_cpu_mem_usage:
        kw = dict(common)
        kw.pop("low_cpu_mem_usage", None)
        if dtype is not None:
            kw["torch_dtype"] = dtype
        attempts.append(kw)

    # Final compatibility fallback: omit explicit attention implementation too.
    kw = {"local_files_only": bool(local_files_only)}
    if dtype is not None:
        kw["torch_dtype"] = dtype
    attempts.append(kw)

    hf_model = None
    last_type_error: Optional[TypeError] = None
    for load_kwargs in attempts:
        try:
            hf_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
            break
        except TypeError as exc:
            last_type_error = exc
            continue

    if hf_model is None:
        assert last_type_error is not None
        raise last_type_error

    if str(getattr(hf_model.config, "model_type", "")) != "gpt_neox":
        raise TypeError(
            f"--model_name must resolve to GPT-NeoX/Pythia; got model_type="
            f"{getattr(hf_model.config, 'model_type', None)!r}"
        )

    # Keep a single frozen model copy.  On CPU this is float32 by design for
    # stable reference logits and SVD/Q-DEIM calculations.
    hf_model.to(device)
    hf_model.eval()
    hf_model.requires_grad_(False)
    return tokenizer, hf_model


# =============================================================================
# 5. Reference training
# =============================================================================


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    print_every: int = 50
    max_steps_per_epoch: int = 0


@torch.no_grad()
def evaluate_full_reference(
    model: KVCacheAutoregressiveDecoder,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model.forward_full_attention(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        loss_sum += float(loss.detach().cpu())
        token_count += y.numel()
    if token_count == 0:
        raise ValueError("No validation batches available")
    ce = loss_sum / token_count
    return {"loss": ce, "perplexity": float(math.exp(min(ce, 50.0)))}


def train_full_reference(
    model: KVCacheAutoregressiveDecoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: TrainConfig,
    save_dir: Path,
    eval_max_batches: int = 0,
) -> Dict[str, float]:
    save_dir.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val = float("inf")
    global_step = 0
    last_metrics: Dict[str, float] = {}

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n_steps = 0
        for batch_idx, (x, y) in enumerate(train_loader):
            if cfg.max_steps_per_epoch and batch_idx >= cfg.max_steps_per_epoch:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            _, loss = model.forward_full_attention(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            running += float(loss.detach().cpu())
            n_steps += 1
            global_step += 1
            if cfg.print_every and global_step % cfg.print_every == 0:
                print(f"[reference] epoch={epoch} step={global_step} train_loss={running/max(n_steps,1):.6f}")

        val = evaluate_full_reference(model, val_loader, device, max_batches=eval_max_batches)
        train_loss = running / max(n_steps, 1)
        last_metrics = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val["loss"]),
            "val_perplexity": float(val["perplexity"]),
        }
        print(
            f"[reference] epoch={epoch}/{cfg.epochs} train={train_loss:.6f} "
            f"val={val['loss']:.6f} ppl={val['perplexity']:.4f}"
        )

        payload = {
            "model_config": asdict(model.config),
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_loss": val["loss"],
        }
        torch.save(payload, save_dir / "reference_last.pt")
        if val["loss"] < best_val:
            best_val = val["loss"]
            torch.save(payload, save_dir / "reference_best.pt")

    save_json(save_dir / "reference_final_metrics.json", last_metrics)
    return last_metrics


def load_checkpoint(path: str, device: torch.device) -> KVCacheAutoregressiveDecoder:
    payload = torch.load(path, map_location=device)
    if "model_config" not in payload or "state_dict" not in payload:
        raise ValueError("Checkpoint must contain model_config and state_dict")
    config = ModelConfig(**payload["model_config"])
    model = KVCacheAutoregressiveDecoder(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model


# =============================================================================
# 6. Empirical local-window analysis
# =============================================================================


@torch.no_grad()
def analyze_attention_window(
    model: KVCacheAutoregressiveDecoder,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 0,
    max_window: int = 0,
) -> Dict:
    """Estimate recent-attention mass curves for candidate local windows.

    Two curves are reported:

        C_all(W) = E[sum_{j=max(0,t-W+1)}^t alpha_{t,j}]

    averages over every causal query position t. Early queries with t+1 < W
    therefore contribute mass 1 because W already covers their whole available
    history.

        C_sat(W) = E[sum_{j=t-W+1}^t alpha_{t,j} | t+1 >= W]

    averages only over *saturated* queries t >= W-1, i.e. queries for which a
    full W-token recent window is actually available. Automatic W selection in
    this script uses C_sat(W), which avoids the optimistic contribution from
    short-context queries.

    Attention is averaged over validation batches, decoder layers, heads, and
    all eligible query positions.
    """
    model.eval()

    mass_sum_all: Optional[torch.Tensor] = None
    mass_sum_sat: Optional[torch.Tensor] = None
    row_count_sat: Optional[torch.Tensor] = None
    row_count_all = 0
    observed_T: Optional[int] = None

    for batch_idx, (x, _) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        _, attentions = model.forward_full_attention(x, return_attentions=True)

        for alpha in attentions:
            # alpha: [B,H,T,T], already causal and row-normalized.
            B, H, T, _ = alpha.shape

            if observed_T is None:
                observed_T = T
                use_W = T if max_window <= 0 else min(T, int(max_window))
                if use_W < 1:
                    raise ValueError("analysis_max_window must be >= 1 or 0 for full range")
                mass_sum_all = torch.zeros(use_W, device=device, dtype=torch.float64)
                mass_sum_sat = torch.zeros(use_W, device=device, dtype=torch.float64)
                row_count_sat = torch.zeros(use_W, device=device, dtype=torch.float64)
            elif T != observed_T:
                raise ValueError("Fixed sequence length required for attention analysis")

            assert mass_sum_all is not None
            assert mass_sum_sat is not None
            assert row_count_sat is not None
            use_W = mass_sum_all.numel()

            # Prefix sums over the key axis let us obtain the newest-W mass for
            # all query positions without repeatedly summing token slices.
            prefix = alpha.cumsum(dim=-1)
            t_idx = torch.arange(T, device=alpha.device, dtype=torch.long)
            diag_mass = prefix[:, :, t_idx, t_idx]  # [B,H,T], normally all ones

            for W in range(1, use_W + 1):
                left = t_idx - (W - 1)
                recent_mass = diag_mass.clone()

                # For queries with left > 0, subtract mass before the recent
                # W-token interval. For early queries, left <= 0 and the newest
                # W available keys are simply the entire causal prefix.
                if W < T:
                    # left > 0 is equivalent to t >= W. For those rows,
                    # subtract cumulative mass through key t-W.
                    q = t_idx[W:]
                    before = q - W
                    recent_mass[:, :, W:] = (
                        diag_mass[:, :, W:] - prefix[:, :, q, before]
                    )

                # Diagnostic all-query estimator (the behavior of the old code).
                mass_sum_all[W - 1] += recent_mass.double().sum()

                # Saturated estimator: only t >= W-1, so a complete W-token
                # recent window exists for every included query.
                saturated_mass = recent_mass[:, :, W - 1 :]
                mass_sum_sat[W - 1] += saturated_mass.double().sum()
                row_count_sat[W - 1] += float(B * H * (T - W + 1))

            row_count_all += B * H * T

    if (
        observed_T is None
        or mass_sum_all is None
        or mass_sum_sat is None
        or row_count_sat is None
        or row_count_all == 0
    ):
        raise ValueError("No batches available for window analysis")

    if torch.any(row_count_sat <= 0):
        raise RuntimeError("Internal error: saturated attention row count is zero")

    curve_all = (mass_sum_all / float(row_count_all)).detach().cpu().numpy()
    curve_sat = (mass_sum_sat / row_count_sat).detach().cpu().numpy()

    # Attention mass is mathematically in [0,1]. Clamp tiny floating-point
    # excursions and make the full-length endpoint exact when it is analyzed.
    curve_all = np.clip(curve_all, 0.0, 1.0)
    curve_sat = np.clip(curve_sat, 0.0, 1.0)
    if len(curve_sat) == observed_T:
        curve_all[-1] = 1.0
        curve_sat[-1] = 1.0

    sat_rows = row_count_sat.detach().cpu().numpy().astype(np.int64)

    return {
        "sequence_length": int(observed_T),
        "windows": list(range(1, len(curve_sat) + 1)),
        # C_W is kept as a backward-compatible alias, but now means the
        # saturated curve used for automatic selection.
        "C_W": curve_sat.tolist(),
        "C_sat_W": curve_sat.tolist(),
        "C_all_W": curve_all.tolist(),
        "rows_sat_W": sat_rows.tolist(),
        "rows_all": int(row_count_all),
        "window_estimator": "saturated",
        "saturated_query_condition": "t >= W - 1",
    }


def select_window_from_curve(report: Dict, target_mass: float) -> int:
    """Return the smallest W whose saturated recent-attention mass reaches target."""
    if not (0.0 < target_mass <= 1.0):
        raise ValueError("target_mass must be in (0,1]")

    if "C_sat_W" in report:
        curve = np.asarray(report["C_sat_W"], dtype=np.float64)
    else:
        # Backward compatibility for externally produced reports.
        curve = np.asarray(report["C_W"], dtype=np.float64)

    idx = np.flatnonzero(curve >= target_mass)
    if idx.size == 0:
        raise ValueError(
            f"Target saturated mass {target_mass} not reached; "
            "increase --analysis_max_window and/or --block_size"
        )
    return int(idx[0] + 1)


# =============================================================================
# 7. Frozen-reference cache-policy comparison
# =============================================================================


@torch.no_grad()
def evaluate_cache_policy(
    model: KVCacheAutoregressiveDecoder,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    W: int,
    M: int,
    max_batches: int = 0,
    measure_time: bool = True,
) -> Dict[str, float]:
    """Compare one frozen cache policy against full-causal reference logits."""
    model.eval()
    model.set_cache_policy(mode, W, M)

    ce_sum = 0.0
    kl_sum = 0.0
    mse_sum = 0.0
    token_count = 0
    logit_count = 0
    elapsed = 0.0

    q_energy: List[float] = []
    q_cond: List[float] = []
    oracle_hist_sizes: List[float] = []
    adaptive_orders: List[float] = []
    adaptive_order_mins: List[float] = []
    adaptive_order_maxs: List[float] = []
    adaptive_residuals: List[float] = []
    active_token_counts: List[float] = []
    allocated_active_token_counts: List[float] = []

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # Full reference is computed outside the measured cached-policy interval.
        ref_logits = model.forward_full_attention(x)

        synchronize_if_cuda(device)
        t0 = time.perf_counter()

        # Run explicitly so we can collect Q-DEIM diagnostics.
        caches = model.init_cache()
        logits_list: List[torch.Tensor] = []
        for t in range(x.size(1)):
            logits_t, caches, diag = model.step(x[:, t], t, caches)
            logits_list.append(logits_t)
            for e in diag.get("qdeim_rank_energy", []):
                q_energy.append(float(e.detach().cpu()))
            for c in diag.get("qdeim_condition", []):
                q_cond.append(float(c.detach().cpu()))
            for n_hist in diag.get("oracle_history_tokens", []):
                oracle_hist_sizes.append(float(n_hist.detach().cpu()))
            for r in diag.get("adaptive_order_mean", []):
                adaptive_orders.append(float(r.detach().cpu()))
            for r in diag.get("adaptive_order_min", []):
                adaptive_order_mins.append(float(r.detach().cpu()))
            for r in diag.get("adaptive_order_max", []):
                adaptive_order_maxs.append(float(r.detach().cpu()))
            for e in diag.get("adaptive_residual_energy_mean", []):
                adaptive_residuals.append(float(e.detach().cpu()))
            for a in diag.get("active_kv_tokens", []):
                active_token_counts.append(float(a.detach().cpu()))
            for a in diag.get("allocated_active_kv_tokens", []):
                allocated_active_token_counts.append(float(a.detach().cpu()))
        logits = torch.stack(logits_list, dim=1)

        synchronize_if_cuda(device)
        elapsed += time.perf_counter() - t0

        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        ce_sum += float(ce.detach().cpu())
        token_count += y.numel()

        ref_logp = F.log_softmax(ref_logits.float(), dim=-1)
        ref_p = ref_logp.exp()
        approx_logp = F.log_softmax(logits.float(), dim=-1)
        kl = (ref_p * (ref_logp - approx_logp)).sum(dim=-1).sum()
        kl_sum += float(kl.detach().cpu())

        mse_sum += float(F.mse_loss(logits.float(), ref_logits.float(), reduction="sum").cpu())
        logit_count += logits.numel()

    if token_count == 0:
        raise ValueError("No batches available for cache comparison")

    ce_mean = ce_sum / token_count
    result = {
        "method": mode,
        "W": float(W),
        "M": float(0 if mode in {"full", "sliding"} else M),
        "cross_entropy": ce_mean,
        "perplexity": float(math.exp(min(ce_mean, 50.0))),
        # Tiny negative values can occur from floating-point roundoff even though KL >= 0.
        "kl_full_to_method": max(kl_sum / token_count, 0.0),
        "logit_mse": mse_sum / max(logit_count, 1),
        "evaluated_tokens": float(token_count),
    }
    if measure_time and elapsed > 0:
        result["elapsed_seconds"] = elapsed
        result["tokens_per_second"] = token_count / elapsed

    if q_energy:
        result["qdeim_rank_energy_mean"] = float(np.mean(q_energy))
    if q_cond:
        finite = [x for x in q_cond if np.isfinite(x)]
        result["qdeim_condition_mean"] = float(np.mean(finite)) if finite else float("inf")
    if oracle_hist_sizes:
        result["oracle_history_tokens_mean"] = float(np.mean(oracle_hist_sizes))
        result["oracle_history_tokens_max"] = float(np.max(oracle_hist_sizes))
    if mode == "acl_qdeim_kv":
        result["window_source"] = "attention_calibrated_offline"
        result["stage_I"] = "Attention-Calibrated Locality"
        result["stage_II"] = "Q-DEIM Historical Compression from [K,V]"
    elif mode == "global_qdeim_kv":
        result["diagnostic_oracle"] = True
        result["selector_scope"] = "complete_evicted_history"
        result["deployable_bounded_memory"] = False
    elif mode == "qdeim_kv_headwise":
        result["selector_scope"] = "bounded_streaming_per_head"
        result["historical_budget_interpretation"] = "M landmarks per attention head"
    elif mode == "aw_qdeim_kv_headwise":
        result["selector_scope"] = "bounded_streaming_per_head_attention_weighted"
        result["historical_budget_interpretation"] = "M landmarks per attention head"
        result["attention_importance"] = "head-specific cumulative causal attention"
        result["weighted_geometry"] = "sqrt(a_i^(h)+eps) * [K_i^(h),V_i^(h)]"
    elif mode == "adaptive_aw_hqdeim":
        result["selector_scope"] = "bounded_streaming_per_head_attention_weighted_adaptive_order"
        result["historical_budget_interpretation"] = "M_max cap; actual r_t^(h) chosen from weighted SVD energy"
        result["attention_importance"] = "head-specific cumulative causal attention"
        result["weighted_geometry"] = "sqrt(a_i^(h)+eps) * [K_i^(h),V_i^(h)]"
        result["adaptive_rom_eps"] = float(model.config.adaptive_rom_eps)
        result["adaptive_target_energy"] = 1.0 - float(model.config.adaptive_rom_eps)
        result["adaptive_min_rank"] = float(model.config.adaptive_min_rank)
        if adaptive_orders:
            result["adaptive_order_mean"] = float(np.mean(adaptive_orders))
            result["adaptive_order_std"] = float(np.std(adaptive_orders))
            result["adaptive_order_min"] = float(np.min(adaptive_order_mins or adaptive_orders))
            result["adaptive_order_max"] = float(np.max(adaptive_order_maxs or adaptive_orders))
        if adaptive_residuals:
            result["adaptive_residual_energy_mean"] = float(np.mean(adaptive_residuals))
        if active_token_counts:
            result["empirical_active_kv_tokens_mean"] = float(np.mean(active_token_counts))
        if allocated_active_token_counts:
            result["dense_allocated_active_kv_tokens_mean"] = float(np.mean(allocated_active_token_counts))
    return result


# ACL-QDEIM-KV is a protocol-level method: unlike qdeim_kv with arbitrary W,
# its W is fixed by Stage-I attention calibration. During a W sweep, baselines
# may vary W but ACL-QDEIM-KV stays at the same calibrated W*.
def build_comparison_grid(
    methods: Sequence[str],
    W_values: Sequence[int],
    M_values: Sequence[int],
    calibrated_W: Optional[int] = None,
) -> List[Tuple[str, int, int]]:
    grid: List[Tuple[str, int, int]] = []
    seen = set()
    for method in methods:
        if method == "full":
            key = (method, int(W_values[0]), int(M_values[0]))
            if key not in seen:
                grid.append(key)
                seen.add(key)
        elif method == "sliding":
            for W in W_values:
                key = (method, int(W), int(M_values[0]))
                if key not in seen:
                    grid.append(key)
                    seen.add(key)
        elif method == "acl_qdeim_kv":
            if calibrated_W is None:
                raise ValueError(
                    "acl_qdeim_kv requires a calibrated W*. Use offline attention "
                    "calibration or pass --calibrated_window."
                )
            for M in M_values:
                key = (method, int(calibrated_W), int(M))
                if key not in seen:
                    grid.append(key)
                    seen.add(key)
        else:
            for W in W_values:
                for M in M_values:
                    key = (method, int(W), int(M))
                    if key not in seen:
                        grid.append(key)
                        seen.add(key)
    return grid


def write_comparison_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_comparison(
    model: KVCacheAutoregressiveDecoder,
    loader: DataLoader,
    device: torch.device,
    methods: Sequence[str],
    W_values: Sequence[int],
    M_values: Sequence[int],
    report_length: int,
    max_batches: int,
    seed: int,
    save_dir: Path,
    measure_time: bool,
    calibrated_W: Optional[int] = None,
) -> List[Dict]:
    rows: List[Dict] = []
    grid = build_comparison_grid(methods, W_values, M_values, calibrated_W=calibrated_W)

    for i, (method, W, M) in enumerate(grid):
        # Re-seed before each policy for reproducible random-reservoir decisions.
        set_seed(seed + 1000 + i)
        print(f"[compare] method={method:12s} W={W} M={0 if method in {'full','sliding'} else M}")
        metrics = evaluate_cache_policy(
            model=model,
            loader=loader,
            device=device,
            mode=method,
            W=W,
            M=M,
            max_batches=max_batches,
            measure_time=measure_time,
        )
        mem = model.cache_memory_report(
            report_length,
            mode=method,
            local_window=W,
            historical_budget=M,
        )
        metrics.update({
            "active_kv_mb_at_report_length": mem["active_kv_mb"],
            "full_kv_mb_at_report_length": mem["full_kv_mb"],
            "memory_saving_percent": mem["memory_saving_percent"],
            "compression_ratio_active_over_full": mem["compression_ratio_active_over_full"],
            "active_kv_tokens_per_layer": mem["active_kv_tokens_per_layer"],
            "diagnostic_oracle": mem["diagnostic_oracle"],
            "deployable_storage_kv_tokens_per_layer": mem["deployable_storage_kv_tokens_per_layer"],
            "deployable_storage_kv_mb": mem["deployable_storage_kv_mb"],
            "deployable_storage_saving_percent": mem["deployable_storage_saving_percent"],
        })
        if method == "adaptive_aw_hqdeim" and "adaptive_order_mean" in metrics:
            # Dense PyTorch tensors are padded to the largest head order for
            # vectorization, but the algorithmic cache contains only r_t^(h)
            # valid landmarks per head. Report both the M_max storage cap and an
            # empirical logical memory estimate based on measured mean order.
            r_bar = float(metrics["adaptive_order_mean"])
            T = int(report_length)
            recent = min(int(W), T)
            logical_hist = min(r_bar, max(T - recent, 0))
            logical_active = recent + logical_hist
            full_elements = model.config.num_layers * 2 * T * model.config.d_model
            logical_elements = model.config.num_layers * 2 * logical_active * model.config.d_model
            bytes_per_element = int(getattr(model, "kv_bytes_per_element", 4))
            mb = bytes_per_element / (1024 ** 2)
            metrics["empirical_logical_active_kv_tokens_at_report_length"] = logical_active
            metrics["empirical_logical_active_kv_mb_at_report_length"] = logical_elements * mb
            metrics["empirical_logical_memory_saving_percent"] = 100.0 * (
                1.0 - logical_elements / max(full_elements, 1)
            )
            metrics["M_max_cap"] = float(M)
            metrics["active_kv_mb_at_report_length_is_cap"] = True
        rows.append(metrics)
        oracle_note = (
            f" oracle_storage_save={metrics['deployable_storage_saving_percent']:.1f}%"
            if method == "global_qdeim_kv" else ""
        )
        adaptive_note = (
            f" r_mean={metrics.get('adaptive_order_mean', float('nan')):.2f}"
            f" logical_save={metrics.get('empirical_logical_memory_saving_percent', float('nan')):.1f}%"
            if method == "adaptive_aw_hqdeim" else ""
        )
        print(
            f"          CE={metrics['cross_entropy']:.6f} "
            f"PPL={metrics['perplexity']:.4f} "
            f"KL={metrics['kl_full_to_method']:.3e} "
            f"active_save_cap={metrics['memory_saving_percent']:.1f}%"
            f"{oracle_note}{adaptive_note}"
        )

    save_json(save_dir / "kv_cache_comparison.json", {"rows": rows})
    write_comparison_csv(save_dir / "kv_cache_comparison.csv", rows)
    return rows


# =============================================================================
# 8. Optional plotting
# =============================================================================


def save_comparison_plot(rows: List[Dict], path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"plot skipped: matplotlib unavailable ({exc})")
        return

    # Plot only one point per method when no sweep; otherwise label W/M explicitly.
    labels = []
    values = []
    for r in rows:
        m = str(r["method"])
        if m in {"full", "sliding"}:
            label = f"{m}\nW={int(r['W'])}" if m == "sliding" else "full"
        else:
            label = f"{m}\nW={int(r['W'])},M={int(r['M'])}"
        labels.append(label)
        values.append(float(r["perplexity"]))

    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(labels)), 5))
    ax.bar(np.arange(len(labels)), values)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Perplexity")
    ax.set_title("Frozen-model KV-cache comparison")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


# =============================================================================
# 9. CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Compare Full / Sliding / Random / Uniform / StreamingLLM / H2O / "
            "SnapKV / Q-DEIM-K / Q-DEIM-KV / ACL-QDEIM-KV / Global-QDEIM-KV "
            "/ Head-wise-QDEIM-KV / Head-wise-Attention-Weighted-QDEIM-KV "
            "/ Adaptive-Order-AW-HQDEIM caches"
        )
    )

    # Data.
    p.add_argument("--text_file", type=str, default=None)
    p.add_argument("--token_file", type=str, default=None)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--train_frac", type=float, default=0.9)
    p.add_argument("--num_workers", type=int, default=0)

    # Model.
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--ff_mult", type=float, default=4.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--block_size", type=int, default=128)

    # Cache budgets.
    p.add_argument("--local_window", type=int, default=32, help="Recent exact KV budget W")
    p.add_argument("--historical_budget", type=int, default=32, help="Historical landmark budget M")
    p.add_argument(
        "--methods",
        type=str,
        default="all",
        help=(
            "Comma-separated subset or 'all': full,sliding,random,uniform,"
            "streamingllm,h2o,snapkv,qdeim_k,qdeim_kv,acl_qdeim_kv,"
            "global_qdeim_kv,qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"
        ),
    )
    p.add_argument(
        "--snapkv_kernel_size",
        type=int,
        default=5,
        help="Odd 1-D max-pooling kernel for SnapKV-style clustered selection",
    )
    p.add_argument(
        "--aw_qdeim_eps",
        type=float,
        default=1e-8,
        help=(
            "Positive epsilon in Head-wise Attention-Weighted Q-DEIM: "
            "sqrt(a_i^(h) + eps) * [K_i^(h),V_i^(h)]"
        ),
    )
    p.add_argument(
        "--adaptive_rom_eps",
        type=float,
        default=1e-2,
        help=(
            "Discarded weighted-SVD energy tolerance epsilon_ROM for Adaptive-Order "
            "AW-HQDEIM. Each head chooses the smallest r with retained energy >= 1-epsilon."
        ),
    )
    p.add_argument(
        "--adaptive_min_rank",
        type=int,
        default=1,
        help="Minimum adaptive historical reduced order per head (default: 1)",
    )
    p.add_argument("--sweep_w", type=str, default="", help="Optional comma-separated W values")
    p.add_argument("--sweep_m", type=str, default="", help="Optional comma-separated M values")

    # Reference training.
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--print_every", type=int, default=50)
    p.add_argument("--max_steps_per_epoch", type=int, default=0)
    p.add_argument("--skip_training", action="store_true")

    # Window analysis.
    p.add_argument(
        "--auto_select_window",
        action="store_true",
        help="Automatically select the smallest W with saturated C_sat(W) >= target mass",
    )
    p.add_argument(
        "--window_target_mass",
        type=float,
        default=0.95,
        help="Target saturated recent-attention mass used for automatic W selection",
    )
    p.add_argument(
        "--calibrated_window",
        type=int,
        default=0,
        help=(
            "Previously calibrated frozen W*. If >0, Stage-I attention analysis is "
            "skipped and this W* is used directly. Useful for deployment/evaluation."
        ),
    )
    p.add_argument("--analysis_max_batches", type=int, default=8)
    p.add_argument(
        "--analysis_max_window",
        type=int,
        default=0,
        help="Largest W analyzed; 0 means up to the full block length",
    )

    # Comparison.
    p.add_argument("--compare", action="store_true")
    p.add_argument("--eval_max_batches", type=int, default=0)
    p.add_argument("--report_length", type=int, default=1024)
    p.add_argument("--no_timing", action="store_true")
    p.add_argument("--no_plot", action="store_true")

    # Generation.
    p.add_argument("--generation_method", type=str, default="qdeim_kv")
    p.add_argument("--prompt", type=str, default="The future of efficient language models")
    p.add_argument("--max_new_tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--skip_generation", action="store_true")

    # Runtime.
    p.add_argument("--save_dir", type=str, default="results_qdeim_kv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if args.d_model < 1 or args.num_heads < 1 or args.num_layers < 1:
        raise ValueError("Model dimensions/layers must be positive")
    if args.d_model % args.num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads")
    if args.block_size < 2:
        raise ValueError("block_size must be >= 2")
    if args.max_seq_len < args.block_size:
        raise ValueError("max_seq_len must be >= block_size")
    if args.local_window < 1 or args.historical_budget < 1:
        raise ValueError("W and M must be >= 1")
    if args.snapkv_kernel_size < 1 or args.snapkv_kernel_size % 2 == 0:
        raise ValueError("snapkv_kernel_size must be a positive odd integer")
    if args.aw_qdeim_eps <= 0.0:
        raise ValueError("aw_qdeim_eps must be > 0")
    if not (0.0 <= args.adaptive_rom_eps < 1.0):
        raise ValueError("adaptive_rom_eps must be in [0,1)")
    if args.adaptive_min_rank < 1:
        raise ValueError("adaptive_min_rank must be >= 1")
    if args.adaptive_min_rank > args.historical_budget:
        raise ValueError("adaptive_min_rank cannot exceed historical_budget (M_max)")
    if not (0.0 < args.train_frac < 1.0):
        raise ValueError("train_frac must be in (0,1)")
    if not (0.0 < args.window_target_mass <= 1.0):
        raise ValueError("window_target_mass must be in (0,1]")
    if args.calibrated_window < 0:
        raise ValueError("calibrated_window must be >= 0")
    if args.auto_select_window and args.calibrated_window > 0:
        raise ValueError(
            "Use either --auto_select_window or --calibrated_window, not both. "
            "The former estimates W*; the latter reuses an already frozen W*."
        )
    methods = parse_methods(args.methods)
    m_values = parse_csv_ints(args.sweep_m) if args.sweep_m.strip() else [args.historical_budget]
    # If a checkpoint is supplied, its architecture is authoritative and is
    # validated again immediately after loading.
    if not args.checkpoint:
        if "qdeim_k" in methods and max(m_values) > args.d_model:
            raise ValueError(
                f"Q-DEIM-K requires all M <= d_model={args.d_model}; requested max M={max(m_values)}"
            )
        if ({"qdeim_kv", "acl_qdeim_kv", "global_qdeim_kv"} & set(methods)) and max(m_values) > 2 * args.d_model:
            raise ValueError(
                f"Token-wise Q-DEIM-KV variants require all M <= 2*d_model={2*args.d_model}; "
                f"requested max M={max(m_values)}"
            )
        head_dim = args.d_model // args.num_heads
        if ({"qdeim_kv_headwise", "aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"} & set(methods)) and max(m_values) > 2 * head_dim:
            raise ValueError(
                f"Head-wise Q-DEIM-KV variants require all M <= 2*head_dim={2*head_dim}; "
                f"requested max M={max(m_values)}"
            )



def build_pythia_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate KV-cache retention/compression policies on frozen EleutherAI "
            "Pythia-2.8B / GPT-NeoX."
        )
    )

    # Hugging Face Pythia/GPT-NeoX.
    p.add_argument("--model_name", type=str, default="EleutherAI/pythia-2.8b")
    p.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="auto,float32,float16,bfloat16 (CPU uses float32 by default)",
    )
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument(
        "--disable_low_cpu_mem_usage",
        action="store_true",
        help=(
            "Disable Hugging Face low_cpu_mem_usage loading. By default it is enabled "
            "to reduce peak host RAM while loading Pythia-2.8B."
        ),
    )

    # Data/evaluation blocks.
    p.add_argument("--text_file", type=str, default=None)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--max_tokens", type=int, default=4096, help="Maximum corpus tokens to tokenize/evaluate; 0 = use whole tokenized corpus")
    p.add_argument("--train_frac", type=float, default=0.9)
    p.add_argument("--block_size", type=int, default=192)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)

    # Cache policies.
    p.add_argument("--local_window", type=int, default=64)
    p.add_argument("--historical_budget", type=int, default=32)
    p.add_argument(
        "--methods",
        type=str,
        default=(
            "full,random,streamingllm,h2o,snapkv,"
            "qdeim_kv_headwise,aw_qdeim_kv_headwise,adaptive_aw_hqdeim"
        ),
    )
    p.add_argument("--snapkv_kernel_size", type=int, default=5)
    p.add_argument("--aw_qdeim_eps", type=float, default=1e-8)
    p.add_argument("--adaptive_rom_eps", type=float, default=0.01)
    p.add_argument("--adaptive_min_rank", type=int, default=1)
    p.add_argument("--sweep_w", type=str, default="")
    p.add_argument("--sweep_m", type=str, default="")

    # Optional ACL window calibration.
    p.add_argument("--auto_select_window", action="store_true")
    p.add_argument("--window_target_mass", type=float, default=0.95)
    p.add_argument("--calibrated_window", type=int, default=0)
    p.add_argument("--analysis_max_batches", type=int, default=1)
    p.add_argument("--analysis_max_window", type=int, default=0)

    # Comparison.
    p.add_argument("--compare", action="store_true")
    p.add_argument("--eval_max_batches", type=int, default=2)
    p.add_argument("--report_length", type=int, default=192)
    p.add_argument("--no_timing", action="store_true")
    p.add_argument("--no_plot", action="store_true")

    # Generation.
    p.add_argument("--generation_method", type=str, default="adaptive_aw_hqdeim")
    p.add_argument("--prompt", type=str, default="The future of efficient language models")
    p.add_argument("--max_new_tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--skip_generation", action="store_true")

    # Runtime.
    p.add_argument("--save_dir", type=str, default="results_pythia28b_kv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p


def validate_pythia_runtime_args(args: argparse.Namespace, model) -> None:
    if not (0.0 < args.train_frac < 1.0):
        raise ValueError("train_frac must be in (0,1)")
    if args.block_size < 2:
        raise ValueError("block_size must be >= 2")
    if args.block_size > model.config.max_seq_len:
        raise ValueError(
            f"block_size={args.block_size} exceeds Pythia limit={model.config.max_seq_len}"
        )
    if args.local_window < 1 or args.historical_budget < 1:
        raise ValueError("W and M must be >= 1")
    if args.local_window >= args.block_size and args.compare:
        print(
            "WARNING: local_window >= block_size, so no token is evicted inside an "
            "evaluation block; compression policies will not be meaningfully exercised."
        )
    if args.adaptive_min_rank > args.historical_budget:
        raise ValueError("adaptive_min_rank cannot exceed historical_budget")
    if args.snapkv_kernel_size < 1 or args.snapkv_kernel_size % 2 == 0:
        raise ValueError("snapkv_kernel_size must be a positive odd integer")
    if args.aw_qdeim_eps <= 0:
        raise ValueError("aw_qdeim_eps must be > 0")
    if not (0.0 <= args.adaptive_rom_eps < 1.0):
        raise ValueError("adaptive_rom_eps must be in [0,1)")
    if not (0.0 < args.window_target_mass <= 1.0):
        raise ValueError("window_target_mass must be in (0,1]")
    if args.calibrated_window < 0:
        raise ValueError("calibrated_window must be >= 0")
    if args.auto_select_window and args.calibrated_window > 0:
        raise ValueError("Use --auto_select_window OR --calibrated_window, not both")

    methods = parse_methods(args.methods)
    m_values = (
        parse_csv_ints(args.sweep_m)
        if args.sweep_m.strip()
        else [int(args.historical_budget)]
    )
    if "qdeim_k" in methods and max(m_values) > model.config.d_model:
        raise ValueError("qdeim_k requires M <= d_model")
    if ({"qdeim_kv", "acl_qdeim_kv", "global_qdeim_kv"} & set(methods)) and max(m_values) > 2 * model.config.d_model:
        raise ValueError("token-wise qdeim_kv variants require M <= 2*d_model")
    head_dim = model.config.d_model // model.config.num_heads
    if ({"qdeim_kv_headwise", "aw_qdeim_kv_headwise", "adaptive_aw_hqdeim"} & set(methods)) and max(m_values) > 2 * head_dim:
        raise ValueError(
            f"head-wise Q-DEIM variants require M <= 2*head_dim={2*head_dim}"
        )


def main() -> None:
    args = build_pythia_arg_parser().parse_args()
    set_seed(args.seed)
    device = get_device(args.cpu)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    print(f"loading frozen Hugging Face model: {args.model_name}")
    tokenizer, hf_model = load_frozen_pythia(
        model_name=args.model_name,
        device=device,
        dtype_name=args.dtype,
        local_files_only=args.local_files_only,
        low_cpu_mem_usage=not args.disable_low_cpu_mem_usage,
    )

    model = PythiaKVCacheAutoregressiveDecoder(
        hf_model=hf_model,
        local_window=args.local_window,
        historical_budget=args.historical_budget,
        snapkv_kernel_size=args.snapkv_kernel_size,
        aw_qdeim_eps=args.aw_qdeim_eps,
        adaptive_rom_eps=args.adaptive_rom_eps,
        adaptive_min_rank=args.adaptive_min_rank,
    ).to(device)
    model.eval()
    validate_pythia_runtime_args(args, model)

    total_params = sum(p.numel() for p in hf_model.parameters())
    trainable_params = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    print(
        f"Pythia config: layers={model.config.num_layers}, heads={model.config.num_heads}, "
        f"d_model={model.config.d_model}, head_dim={model.config.d_model // model.config.num_heads}, "
        f"vocab={model.config.vocab_size}, max_seq_len={model.config.max_seq_len}"
    )
    print(f"parameters: {total_params:,}; trainable: {trainable_params:,}")

    save_json(
        save_dir / "model_config.json",
        {
            "model_name": args.model_name,
            "benchmark_config": asdict(model.config),
            "hf_config": hf_model.config.to_dict(),
            "frozen": True,
            "tokenizer": tokenizer.__class__.__name__,
            "dtype": str(next(hf_model.parameters()).dtype),
        },
    )

    tokens = load_pythia_token_stream(
        text_file=args.text_file,
        demo=args.demo,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
    )
    print(f"Pythia tokenizer tokens: {len(tokens):,}")

    _, val_loader = make_loaders(
        tokens=tokens,
        block_size=args.block_size,
        batch_size=args.batch_size,
        train_frac=args.train_frac,
        num_workers=args.num_workers,
    )

    comparison_methods = parse_methods(args.methods) if args.compare else []
    generation_method = (
        parse_methods(args.generation_method)[0]
        if not args.skip_generation
        else None
    )
    acl_requested = (
        "acl_qdeim_kv" in comparison_methods
        or generation_method == "acl_qdeim_kv"
    )

    selected_W = int(args.local_window)
    calibrated_W: Optional[int] = None
    if args.calibrated_window > 0:
        calibrated_W = int(args.calibrated_window)
        selected_W = calibrated_W
        print(f"using frozen calibrated W*={calibrated_W}")
    elif args.auto_select_window or acl_requested:
        report = analyze_attention_window(
            model=model,
            loader=val_loader,
            device=device,
            max_batches=args.analysis_max_batches,
            max_window=args.analysis_max_window,
        )
        calibrated_W = select_window_from_curve(report, args.window_target_mass)
        selected_W = calibrated_W
        report["target_mass"] = args.window_target_mass
        report["selected_W"] = calibrated_W
        report["model_name"] = args.model_name
        save_json(save_dir / "attention_window_report.json", report)
        print(
            f"Stage-I selected W*={calibrated_W} at target mass "
            f"{args.window_target_mass:.3f}"
        )

    rows: List[Dict] = []
    if args.compare:
        W_values = parse_csv_ints(args.sweep_w) if args.sweep_w.strip() else [selected_W]
        M_values = (
            parse_csv_ints(args.sweep_m)
            if args.sweep_m.strip()
            else [int(args.historical_budget)]
        )
        rows = run_comparison(
            model=model,
            loader=val_loader,
            device=device,
            methods=comparison_methods,
            W_values=W_values,
            M_values=M_values,
            report_length=min(args.report_length, model.config.max_seq_len),
            max_batches=args.eval_max_batches,
            seed=args.seed,
            save_dir=save_dir,
            measure_time=not args.no_timing,
            calibrated_W=calibrated_W,
        )

        # The full-cache row is also an adapter correctness check: it should match
        # direct HF Pythia full attention up to numerical precision.
        full_rows = [r for r in rows if r.get("method") == "full"]
        if full_rows:
            fr = full_rows[0]
            print(
                "[adapter-check] full custom-step vs HF reference: "
                f"KL={fr['kl_full_to_method']:.3e}, logit_MSE={fr['logit_mse']:.3e}"
            )
        if not args.no_plot:
            save_comparison_plot(rows, save_dir / "kv_cache_perplexity.png")
        print(f"saved: {save_dir / 'kv_cache_comparison.csv'}")

    if not args.skip_generation:
        method = generation_method or "adaptive_aw_hqdeim"
        generation_W = (
            int(calibrated_W)
            if method == "acl_qdeim_kv" and calibrated_W is not None
            else int(selected_W)
        )
        prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [int(tokenizer.eos_token_id)]
        max_prompt = model.config.max_seq_len - int(args.max_new_tokens)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        prompt_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device)

        generated = model.generate(
            prompt_tensor,
            max_new_tokens=args.max_new_tokens,
            mode=method,
            local_window=generation_W,
            historical_budget=args.historical_budget,
            temperature=args.temperature,
            top_k=args.top_k,
            greedy=args.greedy,
        )
        text = tokenizer.decode(generated[0].detach().cpu().tolist())
        print("\n--- generated text ---")
        print(text)
        print("--- end generation ---")
        (save_dir / f"generated_{method}.txt").write_text(text, encoding="utf-8")

    save_json(
        save_dir / "run_metadata.json",
        {
            "model_name": args.model_name,
            "seed": args.seed,
            "note_on_seeds": (
                "Pythia-2.8B weights are fixed. Seeds affect stochastic cache policies "
                "(notably random reservoir), not model initialization/training."
            ),
            "W": selected_W,
            "M": args.historical_budget,
            "adaptive_rom_eps": args.adaptive_rom_eps,
            "adaptive_min_rank": args.adaptive_min_rank,
        },
    )


if __name__ == "__main__":
    main()
