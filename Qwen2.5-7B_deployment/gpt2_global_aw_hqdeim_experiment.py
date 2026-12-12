#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-2 Small/Medium: global vs bounded streaming AW-HQDEIM.

Adapted from the supplied GPT-2 pretrained QKV adapter and Qwen _extended
Gram-eviction algorithm. Frozen Hugging Face GPT-2 weights throughout.

Methods:
    full             : exact reference with no compression.
    global_aw_hqdeim : unbounded all-history oracle, per-head accumulated
                       attention scores, weighted [K,V] SVD + CPQR Q-DEIM.
    streaming_aw_hqdeim : bounded head-wise weighted [K,V] SVD + CPQR.
    streaming_aw_hqdeim_g : bounded head-wise Gram spectral eviction with
                            explicit rank/gap guard and CPQR fallback.

Per-layer/per-head M historical KV positions + W most recent positions.
Global oracle archives all previous KV states and uses an ALL-history
shadow-attention distribution to update scores for evicted positions. The
prediction path still attends only selected W+M states. This intentionally
uses additional information and unbounded storage, not a practical policy.
Streaming methods update scores from the attention actually computed on
retained states. Their semantics differ from the oracle; compare accordingly.

Eager token-by-token teacher-forcing, not optimized inference throughput.
GPT-2 positional limit is 1024. Block_size is the number of predicted tokens
(and requires block_size+1 input tokens, i.e. <=1024 positions per block).

Example:
 python gpt2_global_aw_hqdeim_experiment.py \\
   --models gpt2,gpt2-medium --domains novel,scientific,wikipedia \\
   --data_dir ./texts --lengths 512,1023 --budgets 32,64 \\
   --window 128 --seed 12 --max_blocks 1 --device cuda \\
   --out_dir results_gpt2_global

Data files: ./texts/novel.txt, scientific.txt, wikipedia.txt.
Install: pip install torch transformers 'scipy>=1.10' numpy
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import qr as scipy_qr

METHODS = ("full", "global_aw_hqdeim", "streaming_aw_hqdeim", "streaming_aw_hqdeim_g")
MODEL_ALIASES = {
    "gpt2": "openai-community/gpt2",
    "gpt2-small": "openai-community/gpt2",
    "gpt2-medium": "openai-community/gpt2-medium",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def nums(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def names(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def json_write(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def safe_float(x: float) -> Optional[float]:
    return float(x) if math.isfinite(float(x)) else None


def gather_float(a: torch.Tensor) -> list[float]:
    return a.detach().float().cpu().tolist()


@dataclass
class HeadState:
    # Streaming: only retained positions. Global: every position in archive.
    k: torch.Tensor
    v: torch.Tensor
    scores: torch.Tensor
    positions: list[int]
    # Global-only active positions (indices into unbounded archive).
    active: Optional[list[int]] = None


class GPT2CacheExperiment:
    """GPT-2's exact pretrained transformer blocks, custom eager attention."""

    def __init__(self, model, method: str, window: int, budget: int,
                 gamma: float = 0.5, eps: float = 1e-6,
                 gram_tol: float = 1e-6, gram_gap_tol: float = 1e-6,
                 oracle_shadow: str = "full") -> None:
        if method not in METHODS:
            raise ValueError(f"Unsupported method: {method}")
        if window < 1 or budget < 1:
            raise ValueError("window and budget must be positive")
        if gamma < 0 or eps <= 0:
            raise ValueError("gamma must be nonnegative; eps must be positive")
        if oracle_shadow not in ("full", "retained"):
            raise ValueError("oracle_shadow must be full or retained")
        self.model = model
        self.method = method
        self.w = window
        self.m = budget
        self.gamma = gamma
        self.eps = eps
        self.gram_tol = gram_tol
        self.gram_gap_tol = gram_gap_tol
        self.oracle_shadow = oracle_shadow
        cfg = model.config
        if cfg.model_type != "gpt2":
            raise ValueError("Only original GPT-2 architecture is supported")
        self.num_heads = int(cfg.n_head)
        self.head_dim = int(cfg.n_embd) // self.num_heads
        self.layers = list(model.transformer.h)
        if budget > 2 * self.head_dim:
            raise ValueError(f"M={budget} exceeds [K,V] feature dimension {2*self.head_dim}")
        if getattr(cfg, "add_cross_attention", False):
            raise ValueError("GPT-2 cross attention not supported")
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.stats: dict[str, float] = {}
        self.counters: dict[str, int] = {}
        self.states: list[list[HeadState]] = []
        self.peak_active_kv = 0
        self.peak_archive_kv = 0
        self.peak_aux = 0
        self.max_active_tokens = 0
        self.reset()

    def reset(self) -> None:
        self.states = []
        self.stats = {x: 0.0 for x in ("svd_seconds", "qr_seconds", "eigh_seconds",
                                           "selector_seconds", "shadow_attention_seconds",
                                           "compaction_seconds", "attention_seconds")}
        self.counters = {x: 0 for x in ("selector_calls", "gram_valid", "gram_fallback",
                                             "rank_fallback", "shadow_calls", "evictions")}
        self.peak_active_kv = 0
        self.peak_archive_kv = 0
        self.peak_aux = 0
        self.max_active_tokens = 0
        for _ in self.layers:
            hs = []
            for _ in range(self.num_heads):
                hs.append(HeadState(
                    k=torch.empty((0, self.head_dim), device=self.device, dtype=self.dtype),
                    v=torch.empty((0, self.head_dim), device=self.device, dtype=self.dtype),
                    scores=torch.empty((0,), device=self.device, dtype=torch.float32),
                    positions=[],
                    active=[] if self.method == "global_aw_hqdeim" else None,
                ))
            self.states.append(hs)

    @contextlib.contextmanager
    def timer(self, key: str):
        synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            synchronize(self.device)
            self.stats[key] += time.perf_counter() - start

    def _cpqr(self, weighted: torch.Tensor, budget: int) -> list[int]:
        """SVD left singular vectors followed by pivoted QR of U_r.T.

        Rank-deficient fallback: add rows with highest weighted row norm.
        This is explicitly tracked and is a heuristic, not exact Q-DEIM.
        """
        n = weighted.shape[0]
        if budget >= n:
            return list(range(n))
        if budget <= 0:
            return []
        z = weighted.float()
        with self.timer("svd_seconds"):
            u, s, _ = torch.linalg.svd(z, full_matrices=False)
        tol = max(float(s[0]) * 1e-6, 1e-7) if s.numel() else 1e-7
        effective = min(budget, int((s > tol).sum().item()))
        chosen: list[int] = []
        if effective:
            with self.timer("qr_seconds"):
                _, _, piv = scipy_qr(u[:, :effective].T.detach().cpu().numpy(),
                                     pivoting=True, mode="economic")
            chosen = [int(i) for i in piv[:effective]]
        if effective < budget:
            self.counters["rank_fallback"] += 1
            norm = z.square().sum(dim=1).detach().cpu().tolist()
            chosen_set = set(chosen)
            rest = sorted((i for i in range(n) if i not in chosen_set),
                          key=lambda i: (-norm[i], i))
            chosen.extend(rest[:budget - len(chosen)])
        assert len(chosen) == budget and len(set(chosen)) == budget
        return sorted(chosen)

    def _gram_victim(self, weighted: torch.Tensor) -> Optional[int]:
        """Codimension-one Gram spectral victim when row rank and gap permit.

        This implements the supplied Qwen _extended.py Gram alternative, not a
        claim that greedy CPQR always matches the maximum-volume decision.
        """
        z = weighted.float()
        n, d = z.shape
        if n != self.m + 1 or n > d:
            return None
        mx = z.abs().max()
        if float(mx) <= 0:
            return None
        z = z / mx
        with self.timer("eigh_seconds"):
            eig, vec = torch.linalg.eigh(z @ z.T)
        tol = max(float(eig[-1]) * self.gram_tol, 1e-9)
        if float(eig[0]) <= tol:
            return None
        if n > 1 and float(eig[1] - eig[0]) <= max(
                float(eig[-1]) * self.gram_gap_tol, 1e-9):
            return None
        # The eviction vector is the smallest LEFT singular vector.
        return int(torch.argmax(vec[:, 0].abs()).item())

    def _select(self, st: HeadState, historical: list[int]) -> list[int]:
        if len(historical) <= self.m:
            return historical
        self.counters["selector_calls"] += 1
        with self.timer("selector_seconds"):
            idx = torch.tensor(historical, device=self.device, dtype=torch.long)
            x = torch.cat((st.k.index_select(0, idx),
                           st.v.index_select(0, idx)), dim=-1)
            a = st.scores.index_select(0, idx)
            weighted = x.float() * (a + self.eps).pow(self.gamma).unsqueeze(-1)
            if self.method == "streaming_aw_hqdeim_g":
                victim = self._gram_victim(weighted)
                if victim is not None:
                    self.counters["gram_valid"] += 1
                    chosen = [j for j in range(len(historical)) if j != victim]
                else:
                    self.counters["gram_fallback"] += 1
                    chosen = self._cpqr(weighted, self.m)
            else:
                chosen = self._cpqr(weighted, self.m)
            return [historical[i] for i in chosen]

    def _update_memory_peak(self) -> None:
        active_bytes = archive_bytes = aux_bytes = 0
        for layer in self.states:
            for st in layer:
                n_active = len(st.active) if st.active is not None else len(st.positions)
                n_archive = len(st.positions)
                token_bytes = 2 * self.head_dim * st.k.element_size()
                active_bytes += n_active * token_bytes
                archive_bytes += n_archive * token_bytes
                aux_bytes += st.scores.numel() * st.scores.element_size()
                aux_bytes += n_archive * 8
                if st.active is not None:
                    aux_bytes += n_active * 8
                self.max_active_tokens = max(self.max_active_tokens, n_active)
        self.peak_active_kv = max(self.peak_active_kv, active_bytes)
        self.peak_archive_kv = max(self.peak_archive_kv, archive_bytes)
        self.peak_aux = max(self.peak_aux, aux_bytes)

    @torch.no_grad()
    def step(self, token_id: torch.Tensor, t: int) -> torch.Tensor:
        """One token [1]; logits for predicting the NEXT token [1,V]."""
        if token_id.shape != (1,):
            raise ValueError("This benchmark supports batch size 1 only")
        tr = self.model.transformer
        position = torch.tensor([t], dtype=torch.long, device=self.device)
        x = tr.drop(tr.wte(token_id) + tr.wpe(position))
        for layer_i, block in enumerate(self.layers):
            residual = x
            ln = block.ln_1(x)
            qkv = block.attn.c_attn(ln)
            q_raw, k_raw, v_raw = qkv.split(int(self.model.config.n_embd), dim=-1)
            q = q_raw.reshape(self.num_heads, self.head_dim)
            k = k_raw.reshape(self.num_heads, self.head_dim)
            v = v_raw.reshape(self.num_heads, self.head_dim)
            if bool(getattr(block.attn, "scale_attn_by_inverse_layer_idx", False)):
                raise ValueError("GPT-2 layer-index attention scaling is not supported")
            if bool(getattr(block.attn, "reorder_and_upcast_attn", False)):
                raise ValueError("GPT-2 reordered/upcast attention not supported")
            outputs = []
            for h, st in enumerate(self.states[layer_i]):
                st.k = torch.cat((st.k, k[h:h+1]), dim=0)
                st.v = torch.cat((st.v, v[h:h+1]), dim=0)
                st.scores = torch.cat((st.scores, st.scores.new_zeros((1,))), dim=0)
                st.positions.append(t)
                if self.method == "global_aw_hqdeim":
                    # The active set was selected at the previous step.
                    # Always include the just-arrived current token.
                    active = (st.active or []) + [len(st.positions) - 1]
                else:
                    active = list(range(len(st.positions)))
                ix = torch.tensor(active, device=self.device, dtype=torch.long)
                with self.timer("attention_seconds"):
                    kk = st.k.index_select(0, ix)
                    vv = st.v.index_select(0, ix)
                    logits = (kk.float() @ q[h].float()) / math.sqrt(self.head_dim)
                    probs = F.softmax(logits, dim=-1)
                    context = probs.to(vv.dtype) @ vv
                outputs.append(context)
                # Scores of historical entries represent accumulated attention.
                # The token's self-attention mass is included by design.
                if self.method == "global_aw_hqdeim" and self.oracle_shadow == "full":
                    with self.timer("shadow_attention_seconds"):
                        full_logits = (st.k.float() @ q[h].float()) / math.sqrt(self.head_dim)
                        full_probs = F.softmax(full_logits, dim=-1)
                    st.scores += full_probs
                    self.counters["shadow_calls"] += 1
                else:
                    st.scores.index_add_(0, ix, probs)
                if self.method == "full":
                    continue
                # At step t retain the newest W including the just-read token.
                cutoff = t - self.w + 1
                historical = [j for j, p in enumerate(st.positions) if p < cutoff]
                recent = [j for j, p in enumerate(st.positions) if p >= cutoff]
                if self.method == "global_aw_hqdeim":
                    chosen = self._select(st, historical)
                    st.active = sorted(chosen + recent, key=lambda j: st.positions[j])
                    # Entire archive stays intact; this is intentional.
                else:
                    chosen = self._select(st, historical)
                    keep = sorted(chosen + recent, key=lambda j: st.positions[j])
                    if len(keep) < len(st.positions):
                        with self.timer("compaction_seconds"):
                            jx = torch.tensor(keep, device=self.device, dtype=torch.long)
                            st.k = st.k.index_select(0, jx).contiguous()
                            st.v = st.v.index_select(0, jx).contiguous()
                            st.scores = st.scores.index_select(0, jx)
                            st.positions = [st.positions[j] for j in keep]
                        self.counters["evictions"] += 1
                    assert len(st.positions) <= self.w + self.m
            # Output projection / residual / MLP precisely follow GPT-2.
            merged = torch.stack(outputs, 0).reshape(1, -1)
            attn_output = block.attn.c_proj(merged)
            attn_output = block.attn.resid_dropout(attn_output)
            x = residual + attn_output
            x = x + block.mlp(block.ln_2(x))
        self._update_memory_peak()
        return self.model.lm_head(tr.ln_f(x))


def read_blocks(tokenizer, path: Path, length: int, max_blocks: int,
                skip_tokens: int = 0) -> list[list[int]]:
    text = path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False)
    ids = ids[skip_tokens:]
    # T is the number of model positions. T-1 next-token predictions.
    if len(ids) < length:
        raise ValueError(f"{path}: only {len(ids)} tokens, need {length}")
    return [ids[i:i+length] for i in range(0, len(ids)-length+1, length)][:max_blocks]


@torch.no_grad()
def hf_reference(model, ids: list[int], device: torch.device) -> torch.Tensor:
    x = torch.tensor([ids], device=device, dtype=torch.long)
    return model(input_ids=x, use_cache=False, return_dict=True).logits[0, :-1].float()


@torch.no_grad()
def verify_full(model, ids: list[int], device: torch.device, tol: float) -> dict:
    # Compare to Hugging Face direct full-context computation on a SHORT block.
    reference = hf_reference(model, ids, device)
    runner = GPT2CacheExperiment(model, "full", window=2, budget=1)
    out = [runner.step(torch.tensor([x], device=device), t)[0].float()
           for t, x in enumerate(ids[:-1])]
    manual = torch.stack(out)
    diff = (manual - reference).abs()
    max_err = float(diff.max())
    cosine = float(F.cosine_similarity(manual, reference, dim=-1).min())
    result = {"max_abs_logit_error": max_err,
              "mean_abs_logit_error": float(diff.mean()),
              "min_cosine_similarity": cosine,
              "max_allowed_error": tol,
              "passed": max_err <= tol}
    if not result["passed"]:
        raise RuntimeError(f"Full adapter does not match Hugging Face: {result}")
    return result


@torch.no_grad()
def evaluate_one(model, ids: list[int], method: str, W: int, M: int,
                 args, reference_log_probs: torch.Tensor,
                 reference_nll: torch.Tensor) -> tuple[dict, list[dict]]:
    runner = GPT2CacheExperiment(model, method, W, M, gamma=args.gamma,
                                 eps=args.eps, gram_tol=args.gram_tol,
                                 gram_gap_tol=args.gram_gap_tol,
                                 oracle_shadow=args.oracle_shadow)
    device = runner.device
    inputs = torch.tensor(ids[:-1], dtype=torch.long, device=device)
    target = torch.tensor(ids[1:], dtype=torch.long, device=device)
    nll = []
    kls = []
    mse = []
    curve = []
    synchronize(device)
    start = time.perf_counter()
    # The shadow scoring and SciPy transfers are included in method latency.
    for t in range(inputs.numel()):
        logits = runner.step(inputs[t:t+1], t)[0].float()
        lp = F.log_softmax(logits, dim=-1)
        loss = -lp[target[t]]
        kl = (reference_log_probs[t].exp() * (reference_log_probs[t] - lp)).sum()
        nll.append(float(loss))
        kls.append(float(kl))
        mse.append(float((logits - args.reference_logits[t]).square().mean()))
        if args.save_curves:
            curve.append({"position": t, "method": method,
                          "nll": float(loss), "kl_full_policy": float(kl),
                          "logit_mse": mse[-1]})
    synchronize(device)
    elapsed = time.perf_counter() - start
    sat = [i for i in range(len(nll)) if i >= W + M]
    if not sat:
        raise ValueError(f"No saturated evaluation positions for T={len(ids)}, W={W}, M={M}")
    sat_ref = float(reference_nll[sat].mean())
    sat_nll = sum(nll[i] for i in sat) / len(sat)
    ref_ppl = math.exp(sat_ref)
    sat_ppl = math.exp(sat_nll)
    row = {
        "method": method, "T": len(ids), "W": W, "M": M,
        "n_predictions": len(nll), "n_saturation": len(sat),
        "mean_nll_all": float(np.mean(nll)), "ppl_all": math.exp(float(np.mean(nll))),
        "mean_nll_sat": sat_nll, "ppl_sat": sat_ppl,
        "full_ppl_sat": ref_ppl,
        "delta_ppl_percent_sat": 100.0 * (sat_ppl / ref_ppl - 1.0),
        "kl_sat": float(np.mean([kls[i] for i in sat])),
        "logit_mse_sat": float(np.mean([mse[i] for i in sat])),
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(nll) / elapsed,
        "selection_seconds": runner.stats["selector_seconds"],
        "svd_seconds": runner.stats["svd_seconds"],
        "qr_seconds": runner.stats["qr_seconds"],
        "eigh_seconds": runner.stats["eigh_seconds"],
        "shadow_attention_seconds": runner.stats["shadow_attention_seconds"],
        "compaction_seconds": runner.stats["compaction_seconds"],
        "peak_active_kv_bytes": runner.peak_active_kv,
        "peak_archive_kv_bytes": runner.peak_archive_kv,
        "peak_aux_bytes": runner.peak_aux,
        "max_active_tokens_per_head": runner.max_active_tokens,
        **runner.counters,
    }
    return row, curve


def append_csv(path: Path, row: dict) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="gpt2,gpt2-medium")
    p.add_argument("--domains", default="novel,scientific,wikipedia")
    p.add_argument("--data_dir", default=".")
    p.add_argument("--lengths", default="512,1024", help="GPT-2 supports at most 1024 input positions")
    p.add_argument("--budgets", default="32,64")
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--max_blocks", type=int, default=1)
    p.add_argument("--skip_tokens", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out_dir", default="results_gpt2_global")
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--gram_tol", type=float, default=1e-6)
    p.add_argument("--gram_gap_tol", type=float, default=1e-6)
    p.add_argument("--oracle_shadow", choices=("full", "retained"), default="full")
    p.add_argument("--verify_length", type=int, default=16)
    p.add_argument("--verify_tol", type=float, default=1e-3)
    p.add_argument("--save_curves", action="store_true")
    p.add_argument("--local_files_only", action="store_true")
    a = p.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    models = names(a.models)
    lengths = nums(a.lengths)
    budgets = nums(a.budgets)
    domains = names(a.domains)
    methods = names(a.methods)
    if any(m not in METHODS for m in methods):
        raise ValueError(f"Allowed methods: {METHODS}")
    if not lengths or any(t < 3 or t > 1024 for t in lengths):
        raise ValueError("All GPT-2 block lengths must be in [3,1024]")
    if not budgets or any(m < 1 for m in budgets) or a.window < 1:
        raise ValueError("window and budgets must be positive")
    if any(t <= a.window + max(budgets) + 1 for t in lengths):
        raise ValueError("T must exceed W+M+1 for every configuration")
    if a.max_blocks < 1 or a.verify_length < 2:
        raise ValueError("max_blocks>=1 and verify_length>=2 required")
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                          "cpu" if a.device == "auto" else a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed_everything(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_write(out / "args.json", {**vars(a), "resolved_device": str(device),
                                   "global_oracle_is_unbounded": True,
                                   "model_dtypes": "float32", "methods": methods})
    for model_id in models:
        model_name = MODEL_ALIASES.get(model_id, model_id)
        print(f"Loading {model_name} on {device} in float32", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=a.local_files_only)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float32,
                attn_implementation="eager", local_files_only=a.local_files_only)
        except (TypeError, ValueError):
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float32, local_files_only=a.local_files_only)
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.config.model_type != "gpt2":
            raise ValueError(f"Expected gpt2 model; got {model.config.model_type}")
        if max(lengths) > model.config.n_positions:
            raise ValueError(f"Input length exceeds GPT-2 limit {model.config.n_positions}")
        if max(budgets) > 2 * model.config.n_embd // model.config.n_head:
            raise ValueError("Budget exceeds 2*head_dim")
        label = "gpt2-small" if model_id in ("gpt2", "gpt2-small") else model_id.replace("/", "_")
        model_dir = out / label
        model_dir.mkdir(exist_ok=True)
        verify_ids = tok.encode("This is a short deterministic verification of the pretrained GPT-2 decoder. " * 8,
                                add_special_tokens=False)[:a.verify_length]
        verification = verify_full(model, verify_ids, device, a.verify_tol)
        json_write(model_dir / "full_adapter_check.json", verification)
        print("adapter verification:", verification, flush=True)
        for domain in domains:
            path = Path(a.data_dir) / f"{domain}.txt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing corpus: {path}")
            for T in lengths:
                blocks = read_blocks(tok, path, T, a.max_blocks, a.skip_tokens)
                for block_i, ids in enumerate(blocks):
                    # Full logits/reference calculated once per model/domain/block.
                    logits = hf_reference(model, ids, device)
                    full_lp = F.log_softmax(logits, dim=-1)
                    target = torch.tensor(ids[1:], device=device)
                    ref_nll = -full_lp.gather(1, target[:, None]).flatten()
                    for M in budgets:
                        for method in methods:
                            a.reference_logits = logits
                            print(f"model={label} domain={domain} T={T} block={block_i} "
                                  f"W={a.window} M={M} method={method}", flush=True)
                            row, curve = evaluate_one(model, ids, method, a.window, M,
                                                      a, full_lp, ref_nll)
                            row = {"model": label, "domain": domain, "block": block_i,
                                   "seed": a.seed, **row}
                            append_csv(model_dir / "metrics.csv", row)
                            if a.save_curves:
                                curve_path = model_dir / f"curves_{domain}_T{T}_b{block_i}_M{M}_{method}.csv"
                                for item in curve:
                                    append_csv(curve_path, item)
                            print(f"  deltaPPL_sat={row['delta_ppl_percent_sat']:.3f}% "
                                  f"KL={row['kl_sat']:.6g} elapsed={row['elapsed_seconds']:.1f}s "
                                  f"peak_active={row['peak_active_kv_bytes']/1048576:.2f}MiB "
                                  f"peak_archive={row['peak_archive_kv_bytes']/1048576:.2f}MiB",
                                  flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Finished; results in {out}", flush=True)


if __name__ == "__main__":
    main()
