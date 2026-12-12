#!/usr/bin/env python3
"""Unified Qwen2.5 GQA KV-cache research benchmark (teacher forcing + generation).

Revision: codimension-one eigenvector rule, controlled equivalence tests,
headwise eviction overlap/energy diagnostics, exact memory-accounting and
explicit batch-workspace accounting. This is not official benchmark scoring.
Focused E1-E7 reviewer sweep supported; includes diagnostic-overhead exclusion,
paired selector disagreements, per-call timing, and scalable offline analysis.

IMPORTANT: experimental eager, single-sequence decoder. Not a serving kernel.

Unified Protocol A: matched model, tokens, per-layer aggregate historical budget,
recent window, scoring inputs, and measurement conventions. Method adaptations
are controlled streaming adaptations, NOT native published implementations.
Native published implementations require separate Protocol B experiments.
Implements FULL, sliding, random, streamingllm, H2O-like (per-KV-head),
SnapKV-like (streaming observation votes), attention-topK, weighted-norm,
QDEIM (joint/key-only), AW-HQDEIM (SVD+CPQR), AW-HQDEIM_G (Gram spectral eviction),
CurDKV (projected joint key/value scores), KeyDiff (cosine key diversity),
and adaptive spectral-order QDEIM; independent leverage-score ranking,
centroid-distance ManifoldKV, and Algorithm-1 Ada-KV allocation selectors.

Scores are computed over the *retained* attention context (not oracle full attention).
Every KV head owns distinct retained indices, and GQA query heads are aggregated
into their corresponding KV head. No KV reconstruction or fine-tuning.

Evaluation: nonoverlapping tokenized text blocks, full-reference likelihood,
post-saturation likelihood, optional approximate KL/logit MSE via fp16 disk-backed reference logits,
per-position curves, actual KV tensor bytes vs auxiliary score/index bytes,
GPU/CPU timings and memory, separate SVD/QR/scoring/compaction costs,
selection diagnostics, and free-running retrieval tests.

Limitations: sequential eager decoding (including prefill), no FlashAttention,
no official H2O/SnapKV implementation, no native LongBench/RULER scoring,
no optimized serving. A completed revision still requires strong external
baselines, benchmark datasets, and independent runtime validation.

Tested by static compilation only in this environment; run smoke tests and
--verify_full on the actual GPU/transformers installation before research use.
Dependencies: torch, transformers>=4.45,<5, accelerate, scipy, numpy.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import platform
import sys
import contextlib
import gc
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import qr as scipy_qr
try:
    import psutil
except ImportError:
    psutil = None
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

METHODS = ('full','sliding','random','streamingllm','h2o','snapkv',
           'attention_topk','weighted_norm','qdeim_kv','qdeim_key',
           'aw_hqdeim','aw_hqdeim_g','min_leverage','adaptive_aw_hqdeim','aw_hqdeim_cpqr',
            'curdkv','keydiff',
            'leverage_score','manifoldkv','windowed_manifoldkv','adakv','adakv_proxy','manifold_proxy')


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def dump_json(path, value):
    with open(path, 'w', encoding='utf-8') as fp:
        json.dump(value, fp, indent=2, allow_nan=False)


def append_csv(path, row):
    exists = path.exists()
    with open(path,'a',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not exists: writer.writeheader()
        writer.writerow(row)


def finite(x):
    x=float(x)
    return x if math.isfinite(x) else None


@dataclass
class CacheHead:
    k: torch.Tensor             # [N,d], on layer device
    v: torch.Tensor             # [N,d]
    pos: list[int]
    scores: torch.Tensor        # [N] float32, same device
    votes: torch.Tensor         # [N] float32, same device
    seen: int = 0              # historical arrivals for reservoir sampling


class QwenStreaming:
    """Exact eager Qwen2 decoder path with explicit per-KV-head cache management."""
    def __init__(self, model, method, w, m, gamma=.5, eps=1e-6,
                 adaptive_tol=.01, adaptive_min_rank=1, snap_pool=5,
                 selection_every=1, ablate_shared=False, seed=12,
                 compare_selectors=False, diagnostics_every=1, compare_every=256, compare_max=32,
                 adaptive_min_head=0,
                  energy_diagnostics=False, adakv_alpha=1.0, manifold_window=512,
                   curdkv_proj_dim=20, curdkv_num_sinks=4, keydiff_anchor="raw",
                    amortization_mode="batch"):
        if method not in METHODS: raise ValueError(method)
        if w<1 or m<0: raise ValueError('Require W>=1, M>=0')
        if selection_every<1: raise ValueError('selection_every must be >=1')
        if ablate_shared and selection_every>1 and amortization_mode=='batch':
            raise ValueError('Shared batch selection k>1 not supported; use --amortization_mode sequential')
        if eps<=0: raise ValueError('eps must be >0')
        if gamma<0: raise ValueError('gamma must be >=0')
        if diagnostics_every<1: raise ValueError('diagnostics_every must be >=1')
        self.model=model; self.method=method; self.w=w; self.m=m
        self.gamma=gamma; self.eps=eps; self.tol=adaptive_tol
        self.min_rank=adaptive_min_rank; self.snap_pool=snap_pool
        self.rng=random.Random(seed); self.shared=ablate_shared
        self.selection_every=selection_every
        self.amortization_mode=amortization_mode
        if amortization_mode not in ("batch","sequential"):
            raise ValueError("amortization_mode must be batch or sequential")
        self.compare_selectors=compare_selectors
        self.compare_every=int(compare_every)
        self.compare_max=int(compare_max)
        if self.compare_max<0: raise ValueError("compare_max must be nonnegative")
        if self.compare_every<1: raise ValueError("compare_every must be positive")
        self.diagnostics_every=diagnostics_every
        self.adaptive_min_head=adaptive_min_head
        self.energy_diagnostics=energy_diagnostics
        self.adakv_alpha=adakv_alpha
        self.manifold_window=manifold_window
        self.curdkv_proj_dim=int(curdkv_proj_dim)
        self.curdkv_num_sinks=int(curdkv_num_sinks)
        self.keydiff_anchor=keydiff_anchor
        if self.curdkv_proj_dim<1 or self.curdkv_num_sinks<0:
            raise ValueError('CurDKV projection dimension must be >=1, sink count >=0')
        if keydiff_anchor not in ('raw','normalized'):
            raise ValueError('keydiff_anchor must be raw or normalized')
        if not 0.0<=adakv_alpha<=1.0: raise ValueError("adakv_alpha must be in [0,1]")
        if manifold_window<1: raise ValueError("manifold_window must be >=1")
        if snap_pool%2!=1:raise ValueError('snap_pool must be odd')
        if method in ('adakv','adakv_proxy') and selection_every!=1:
            raise ValueError('adakv_proxy requires selection_every=1 for strict budget')
        cfg=model.config
        assert cfg.model_type=='qwen2', 'This evaluator supports Qwen2 architecture only'
        self.nq=cfg.num_attention_heads; self.nkv=cfg.num_key_value_heads
        assert self.nq%self.nkv==0
        self.groups=self.nq//self.nkv; self.d=cfg.hidden_size//self.nq
        self.layers=model.model.layers
        self.states: list[list[CacheHead]]=[]
        self.t=0
        self.stats=defaultdict(float)
        self.eviction_count=0; self.same_att=0; self.same_norm=0
        self.minlev_fallback=0; self.selector_calls=0
        self.peak_kv=0; self.peak_aux=0
        self.codim_calls=0; self.codim_agree=0; self.codim_mismatch=0
        self.energy_sum=0.; self.energy_n=0; self.energy_excess_sum=0.
        self.eviction_records=[]; self.max_cache_tokens=0; self.peak_precompact_kv=0; self.peak_precompact_aux=0; self.reselection_batch_sizes=[]; self.reselection_rounds=0
        self.peak_rss=0; self.budget_min=None; self.budget_max=None; self.selection_events=0
        self.spectral_assumption_met=0; self.spectral_assumption_failed=0; self.selector_comparisons=0
        self.spectral_eligible=0; self.comparison_candidate_count=0

    def reset(self):
        self.states=[]; self.t=0; self.stats=defaultdict(float)
        self.eviction_count=0; self.same_att=0; self.same_norm=0
        self.minlev_fallback=0; self.selector_calls=0
        self.peak_kv=0; self.peak_aux=0
        self.codim_calls=0; self.codim_agree=0; self.codim_mismatch=0
        self.energy_sum=0.; self.energy_n=0; self.energy_excess_sum=0.
        self.eviction_records=[]; self.max_cache_tokens=0; self.peak_precompact_kv=0; self.peak_precompact_aux=0; self.reselection_batch_sizes=[]; self.reselection_rounds=0
        self.peak_rss=0; self.budget_min=None; self.budget_max=None; self.selection_events=0
        self.spectral_assumption_met=0; self.spectral_assumption_failed=0; self.selector_comparisons=0
        self.spectral_eligible=0; self.comparison_candidate_count=0
        for layer in self.layers:
            device=layer.self_attn.k_proj.weight.device
            dtype=layer.self_attn.k_proj.weight.dtype
            h=[]
            for _ in range(self.nkv):
                h.append(CacheHead(torch.empty((0,self.d),device=device,dtype=dtype),
                    torch.empty((0,self.d),device=device,dtype=dtype),[],
                    torch.empty((0,),device=device,dtype=torch.float32),
                    torch.empty((0,),device=device,dtype=torch.float32)))
            self.states.append(h)

    @contextlib.contextmanager
    def _timed(self, label):
        # Nested timer regions are inclusive; do NOT add nested durations.
        sync()
        begin=time.perf_counter()
        self.stats[label+'_calls']+=1
        try:
            yield
        finally:
            sync()
            self.stats[label+'_seconds']+=time.perf_counter()-begin

    def _rss_bytes(self):
        return psutil.Process().memory_info().rss if psutil is not None else None

    def _select_qdeim(self, x, budget, weights=None, keyonly=False):
        """Reference Q-DEIM: numerical rank truncation and pivoted QR.

        IMPORTANT: the rank-deficient fallback is a heuristic, separately counted.
        The full rank, n=M+1 case is tested against the Gram rule.
        """
        y=x[:,:self.d] if keyonly else x
        if weights is not None:
            y=y*((weights+self.eps).pow(self.gamma)).unsqueeze(-1)
        yf=y.float()
        # SVD gives stable left singular vectors; GPU or CPU depending on x.
        with self._timed('svd'):
            u, sing, _ = torch.linalg.svd(yf, full_matrices=False)
        effective=min(budget,int((sing>max(float(sing[0])*1e-6,1e-7)).sum().item()))
        if effective==0:
            order=torch.argsort(weights if weights is not None else yf.norm(dim=1),descending=True)
            return order[:budget].tolist()
        dominant=u[:,:effective]
        with self._timed('qr'):
            # Explicitly includes device-to-host transfer for SciPy pivoted QR.
            _,_,pivot=scipy_qr(dominant.detach().cpu().numpy().T,pivoting=True,mode='economic')
        chosen=list(map(int,pivot[:effective]))
        if effective<budget:
            self.minlev_fallback+=1
            rem=[j for j in range(len(y)) if j not in chosen]
            imp=weights if weights is not None else yf.norm(dim=1)
            rem.sort(key=lambda j:float(imp[j]),reverse=True)
            chosen+=rem[:budget-effective]
        return chosen

    def _codim_victim(self, weighted_x):
        """Select |smallest left-singular-vector entry| maximum.

        For n=M+1 <= feature dimension and full row rank, this is the
        codimension-one max-volume Q-DEIM discard decision. Smallest Gram
        eigenvector is used; near-degenerate eigenvalues invalidate unique
        singular-vector interpretation, but deterministic tie-breaking holds.
        """
        y=weighted_x.float()
        if y.shape[0]>y.shape[1]: return None
        # eigvalsh of Gram may lose rank at extreme dynamic range; scale first.
        scale=y.abs().max()
        if float(scale)==0: return None
        z=y/scale
        gram=z@z.T
        with self._timed('eigh'):
            eig,vec=torch.linalg.eigh(gram)
        # Numerical rank diagnostics; use a conservative tolerance.
        tol=max(float(eig[-1])*1e-6,1e-9)
        if float(eig[0])<=tol: return None
        if len(eig)>1 and float(eig[1]-eig[0])<=tol: return None
        return int(torch.argmax(vec[:,0].abs()).item())

    def _allocate_layer_budgets(self, layer_idx):
        """Paper Ada-KV Alg. 1: global top-B across heads; optional safeguard.

        Input scores are *observed cumulative attention on retained cache*.
        We do not have access to scores of previously evicted entries or to
        the paper's native observation-window/prefill schedule. Thus this is
        a mathematical-rule-faithful, streaming-input adaptation.

        Alpha=1 gives literal Algorithm 1. Alpha<1 uses the paper's
        safeguard concept but integer rounding is specified here to maintain
        exact budgets; default is 1 for direct Algorithm-1 testing.
        """
        states=self.states[layer_idx]
        available=[[i for i,pos in enumerate(st.pos) if pos<=self.t-self.w]
                   for st in states]
        if self.method not in ('adakv','adakv_proxy'):
            return [self.m]*len(states)
        capacities=[len(x) for x in available]
        total=min(self.m*self.nkv,sum(capacities))
        if total==0:return [0]*self.nkv
        # GQA: attention from grouped query heads is averaged onto its KV head.
        # Every candidate corresponds to ONE stored KV pair in that KV head.
        triples=[]
        for g,(st,indices) in enumerate(zip(states,available)):
            vals=st.scores[torch.tensor(indices,device=st.k.device)].float()
            for j,val in enumerate(vals.detach().cpu().tolist()):
                triples.append((float(val),g,j))
        # Stable deterministic tie breaking across heads and absolute positions.
        triples.sort(key=lambda item:(-item[0],item[1],item[2]))
        counts=[0]*self.nkv
        for _,g,_ in triples[:total]:counts[g]+=1
        if self.method=='adakv_proxy':
            # Compatibility alias, same algorithm as 'adakv'.
            pass
        if self.adakv_alpha<1.0:
            # Paper's convex safeguard B'=alpha*B*+(1-alpha)*B/H.
            # Largest remainder integer projection with availability caps.
            target=[self.adakv_alpha*counts[g]+(1-self.adakv_alpha)*total/self.nkv
                    for g in range(self.nkv)]
            counts=self._integer_project(target,capacities,total)
        if self.adaptive_min_head>0:
            # Optional non-paper experimental constraint; off by default.
            floors=[min(self.adaptive_min_head,c) for c in capacities]
            if sum(floors)<=total:
                caps=[c-f for c,f in zip(capacities,floors)]
                desired=[max(0,counts[g]-floors[g]) for g in range(self.nkv)]
                extra=self._integer_project(desired,caps,total-sum(floors))
                counts=[floors[g]+extra[g] for g in range(self.nkv)]
        assert sum(counts)==total and all(0<=a<=c for a,c in zip(counts,capacities))
        self.stats['allocation_events']+=1
        self.stats['allocation_nonuniform_events']+=int(len(set(counts))>1)
        self.stats['allocation_absolute_deviation']+=sum(abs(x-total/self.nkv) for x in counts)
        return counts

    @staticmethod
    def _integer_project(target, capacity, total):
        """Capacity-constrained largest-remainder-style integer projection."""
        out=[min(c,max(0,int(math.floor(t)))) for t,c in zip(target,capacity)]
        # If target floors exceed total, remove from most over-allocated first.
        while sum(out)>total:
            g=min((i for i in range(len(out)) if out[i]>0),
                  key=lambda i:(target[i]-out[i],i))
            out[g]-=1
        while sum(out)<total:
            g=max((i for i in range(len(out)) if out[i]<capacity[i]),
                  key=lambda i:(target[i]-out[i],-i))
            out[g]+=1
        return out

    def _select_manifold(self, st, historical, budget, windowed=False):
        """ManifoldKV centroid L2 ranking, on online retained candidates.

        Global: centroid from all currently retained historical candidate keys.
        Windowed: centroid from last manifold_window historical candidates.
        Scores are evaluated for ALL candidates against that centroid.
        No cosine normalization, no greedy landmark selection, no values.
        """
        if budget<=0:return []
        h=torch.as_tensor(historical,device=st.k.device,dtype=torch.long)
        keys=st.k.index_select(0,h).float()
        centroid_keys=keys[-self.manifold_window:] if windowed else keys
        centroid=centroid_keys.mean(dim=0,keepdim=True)
        distances=torch.linalg.vector_norm(keys-centroid,ord=2,dim=-1)
        order=sorted(range(len(historical)),key=lambda i:(-float(distances[i]),st.pos[historical[i]]))
        return [historical[i] for i in order[:budget]]

    def _select_curdkv(self, st, historical, budget):
        """Paper CurDKV Algorithm 1 score and top-k, adapted to online candidates.

        Uses ONE common Gaussian G ~ N(0,1/r) for K and V in each selection
        call, per KV head; combines squared projected row norms by product;
        retains up to curdkv_num_sinks of absolute earliest tokens. This is
        NOT a native prompt-prefill CurDKV implementation. A fixed recent window
        is handled outside the selector by the common evaluation protocol.
        """
        if budget <= 0: return []
        ix=torch.as_tensor(historical,device=st.k.device,dtype=torch.long)
        keys=st.k.index_select(0,ix).float()
        values=st.v.index_select(0,ix).float()
        r=self.curdkv_proj_dim
        with self._timed('projection'):
            # CPU RNG is seeded by seed_all; sampling is part of measured overhead.
            G=torch.randn((self.d,r),dtype=torch.float32,device='cpu') / math.sqrt(r)
            G=G.to(keys.device)
            projected_k=keys@G
            projected_v=values@G
            keyscore=projected_k.square().sum(-1)
            valscore=projected_v.square().sum(-1)
            scores=keyscore*valscore
            # A sum-normalization multiplies every score by a common constant;
            # omit it for rank ordering, preventing underflow/overflow.
        # Sinks are absolute beginning-of-sequence tokens, not earliest surviving
        # arbitrary candidates. They are pinned only if still present.
        sink=[i for i in historical if st.pos[i]<self.curdkv_num_sinks]
        sink=sorted(sink,key=lambda i:st.pos[i])[:budget]
        sinkset=set(sink)
        rest=[j for j,i in enumerate(historical) if i not in sinkset]
        ranked=sorted(rest,key=lambda j:(-float(scores[j]),st.pos[historical[j]]))
        return sink+[historical[j] for j in ranked[:budget-len(sink)]]

    def _select_keydiff(self, st, historical, budget):
        """KeyDiff Eq. (8), cosine distance to the mean-key anchor.

        Paper's evaluated efficient variant uses the mean of RAW keys as the
        anchor (default). The alternate normalized-key mean is optional.
        Unlike ManifoldKV this uses cosine similarity, not Euclidean distance.
        """
        if budget<=0:return []
        h=torch.as_tensor(historical,device=st.k.device,dtype=torch.long)
        keys=st.k.index_select(0,h).float()
        if self.keydiff_anchor=='normalized':
            anchor=F.normalize(keys,dim=-1,eps=1e-12).mean(0)
        else:
            anchor=keys.mean(0)
        with self._timed('cosine'):
            sim=F.cosine_similarity(keys,anchor[None,:],dim=-1,eps=1e-12)
        # Equation (8): TopK of NEGATIVE cosine similarity.
        ranked=sorted(range(len(historical)),
                      key=lambda j:(float(sim[j]),st.pos[historical[j]]))
        return [historical[j] for j in ranked[:budget]]

    def _evict(self, st, historical, curpos, budget=None):
        """Select historical indices without discarding protected recent tokens."""
        m=self.m if budget is None else int(budget)
        if len(historical)<=m and self.method!='adaptive_aw_hqdeim':return historical
        self.selector_calls+=1
        with self._timed('scoring'):
            h=torch.as_tensor(historical,device=st.k.device)
            a=st.scores[h].float()
            x=torch.cat((st.k[h],st.v[h]),dim=-1)
            norm=(a+self.eps)*x.float().square().sum(-1)
            least_att=int(torch.argmin(a).item())
            least_norm=int(torch.argmin(norm).item())
            candidate_count=len(historical)
        # SVD energy diagnostics are intentionally optional, NOT a hidden
        # extra cost assigned to unrelated baseline methods.
        if self.energy_diagnostics and candidate_count==m+1 and m>0:
            with self._timed('diagnostics'):
                weighted=x.float()*(a+self.eps).pow(self.gamma).unsqueeze(-1)
                spectrum=torch.linalg.svdvals(weighted)
                den=float(spectrum.square().sum())
                if den>0:
                    eta=float(spectrum[:m].square().sum())/den
                    self.energy_sum+=eta;self.energy_n+=1
                    self.energy_excess_sum+=eta-m/(m+1)
        chosen=[]
        with self._timed('selector_policy'):
            if m==0:chosen=[]
            elif self.method=='random':
                st.seen=max(st.seen,m)+1
                prev=historical[:-1]; entering=historical[-1]
                if len(prev)<m:chosen=historical
                else:
                    j=self.rng.randrange(st.seen)
                    chosen=prev if j>=m else prev[:j]+[entering]+prev[j+1:]
            elif self.method=='streamingllm':
                chosen=sorted(historical,key=lambda i:st.pos[i])[:m]
            elif self.method in ('h2o','attention_topk','adakv','adakv_proxy'):
                order=torch.argsort(a,descending=True).tolist()
                chosen=[historical[i] for i in order[:m]]
            elif self.method=='snapkv':
                votes=st.votes[h].float().view(1,1,-1)
                # Odd kernel ensures output length remains identical to input.
                pooled=F.max_pool1d(votes,self.snap_pool,stride=1,
                                    padding=self.snap_pool//2).flatten()
                order=torch.argsort(pooled[:candidate_count],descending=True).tolist()
                chosen=[historical[i] for i in order[:m]]
            elif self.method=='weighted_norm':
                order=torch.argsort(norm,descending=True)[:m].tolist()
                chosen=[historical[i] for i in order]
            elif self.method in ('manifoldkv','windowed_manifoldkv','manifold_proxy'):
                chosen=self._select_manifold(st,historical,m,windowed=self.method=='windowed_manifoldkv')
            elif self.method=='leverage_score':
                # Independent row-leverage-score ranking on joint KV (no CPQR).
                with self._timed('svd'):
                    U,S,_=torch.linalg.svd(x.float(),full_matrices=False)
                rank=max(1,min(m,U.shape[1]))
                lev=U[:,:rank].square().sum(dim=1)
                order=sorted(range(len(historical)),
                             key=lambda j:(-float(lev[j]),st.pos[historical[j]]))
                chosen=[historical[i] for i in order[:m]]
            elif self.method=='curdkv':
                chosen=self._select_curdkv(st,historical,m)
            elif self.method=='keydiff':
                chosen=self._select_keydiff(st,historical,m)
            elif self.method in ('min_leverage','aw_hqdeim_g'):
                # Gram spectral eviction is Proposition 1's *alternative* to
                # the ORIGINAL AW-HQDEIM SVD+CPQR policy.
                weighted=x.float()*(a+self.eps).pow(self.gamma).unsqueeze(-1)
                if candidate_count==m+1: self.spectral_eligible+=1
                victim=self._codim_victim(weighted) if candidate_count==m+1 else None
                if victim is None:
                    self.spectral_assumption_failed+=1
                    self.minlev_fallback+=1
                    idx=self._select_qdeim(x,m,a)
                    chosen=[historical[i] for i in idx]
                else:
                    self.spectral_assumption_met+=1
                    self.codim_calls+=1
                    chosen=[v for i,v in enumerate(historical) if i!=victim]
                    if (self.compare_selectors and self.codim_calls%self.compare_every==0
                            and self.selector_comparisons<self.compare_max):
                        # This is optional E6 instrumentation, NOT policy overhead.
                        with self._timed('comparison_diagnostic'):
                            svd_before=self.stats['svd_seconds']
                            qr_before=self.stats['qr_seconds']
                            svd_calls_before=self.stats['svd_calls']
                            qr_calls_before=self.stats['qr_calls']
                            idx=self._select_qdeim(x,m,a)
                            self.stats['comparison_svd_seconds'] += self.stats['svd_seconds']-svd_before
                            self.stats['comparison_qr_seconds'] += self.stats['qr_seconds']-qr_before
                            self.stats['comparison_svd_calls'] += self.stats['svd_calls']-svd_calls_before
                            self.stats['comparison_qr_calls'] += self.stats['qr_calls']-qr_calls_before
                        removed=list(set(range(candidate_count))-set(idx))
                        agree=(len(removed)==1 and removed[0]==victim)
                        self.selector_comparisons+=1
                        self.codim_agree+=int(agree)
                        self.codim_mismatch+=int(not agree)
                        # CPQR is a greedy heuristic, not guaranteed equivalent
                        # to codimension-one maximum-volume Gram deletion.
            elif self.method in ('qdeim_kv','qdeim_key','aw_hqdeim','aw_hqdeim_cpqr'):
                weights=a if self.method in ('aw_hqdeim','aw_hqdeim_cpqr') else None
                idx=self._select_qdeim(x,m,weights,keyonly=self.method=='qdeim_key')
                chosen=[historical[i] for i in idx]
            elif self.method=='adaptive_aw_hqdeim':
                weighted=x.float()*(a+self.eps).pow(self.gamma).unsqueeze(-1)
                with self._timed('svd'):
                    spectrum=torch.linalg.svdvals(weighted)
                energy=spectrum.square();total=energy.sum().clamp_min(1e-12)
                rank=int(torch.searchsorted((energy.cumsum(0)/total).contiguous(),
                                          torch.tensor(1-self.tol,device=x.device)).item())+1
                rank=min(len(historical),m,max(self.min_rank,rank))
                idx=self._select_qdeim(x,rank,a)
                chosen=[historical[i] for i in idx]
            else:raise RuntimeError(self.method)
        discarded=list(set(historical)-set(chosen))
        if len(discarded)==1:
            victim=historical.index(discarded[0]);self.eviction_count+=1
            self.same_att+=int(victim==least_att)
            self.same_norm+=int(victim==least_norm)
            if self.eviction_count%self.diagnostics_every==0:
                self.eviction_records.append({
                    'position':curpos,'evicted_absolute_position':st.pos[discarded[0]],
                    'least_attention_absolute_position':st.pos[historical[least_att]],
                    'least_weighted_norm_absolute_position':st.pos[historical[least_norm]],
                    'agreement_attention':int(victim==least_att),
                    'agreement_weighted_norm':int(victim==least_norm),
                    'candidate_count':candidate_count,
                    'attention_evicted':float(a[victim]),
                    'weighted_norm_evicted':float(norm[victim])})
        return chosen

    def _retain_historical(self, st, old, budget, current_pos):
        """Amortized k-step scheduling with repeated (M+1)->M evictions.

        Selection occurs once per k arrivals, but a burst of k single-victim
        selections is performed. This preserves the codimension-one meaning of
        the spectral methods. It does NOT mean only one eigendecomposition per
        k arrivals; report all component costs explicitly.
        """
        if len(old) <= budget:
            return old
        if self.amortization_mode=='batch' and len(old)>budget+1:
            return self._batch_retain(st,old,budget,current_pos)
        self.reselection_batch_sizes.append(len(old)-budget)
        self.reselection_rounds += 1
        while len(old) > budget:
            # Remove one oldest-overflow candidate per step in temporal order.
            # For k>1 the candidates still contain the same retained pool,
            # but a complete historical revisit occurs at the batch boundary.
            candidate = old[:budget+1]
            if len(candidate) != budget+1:
                raise AssertionError('Invalid eviction candidate size')
            keep = self._evict(st, candidate, current_pos, budget=budget)
            # Keep not-yet-processed arrivals for later micro-evictions.
            old = sorted(keep + old[budget+1:], key=lambda i: st.pos[i])
        return old

    def _batch_retain(self, st, old, budget, current_pos):
        """One M+k -> M selection pass (the genuine amortized schedule).

        For k>1, Gram and SVD methods use the leading-M subspace of all
        M+k candidates and pivoted QR to pick M representatives. The
        codimension-one smallest-eigenvector rule is NOT applicable for k>1.
        Thus, the Gram batch selector is a new multi-eviction generalization,
        not a proof of equivalence to sequential codimension-one eviction.
        """
        self.reselection_rounds+=1
        self.reselection_batch_sizes.append(len(old)-budget)
        h=torch.as_tensor(old,device=st.k.device,dtype=torch.long)
        a=st.scores[h].float()
        x=torch.cat((st.k[h],st.v[h]),dim=-1).float()
        with self._timed('batch_selector'):
            if budget<=0:
                selected=[]
            elif self.method in ('attention_topk','h2o','adakv','adakv_proxy'):
                ix=torch.argsort(a,descending=True)[:budget].tolist()
                selected=[old[i] for i in ix]
            elif self.method=='weighted_norm':
                norm=(a+self.eps)*x.square().sum(-1)
                ix=torch.argsort(norm,descending=True)[:budget].tolist()
                selected=[old[i] for i in ix]
            elif self.method=='aw_hqdeim_g':
                y=x*(a+self.eps).pow(self.gamma).unsqueeze(-1)
                with self._timed('eigh'):
                    scale=y.abs().max().clamp_min(1e-12)
                    gram=(y/scale)@(y/scale).T
                    eig,u=torch.linalg.eigh(gram)
                    dominant=u[:,-budget:]
                with self._timed('qr'):
                    _,_,piv=scipy_qr(dominant.detach().cpu().numpy().T,
                                     pivoting=True,mode='economic')
                selected=[old[int(j)] for j in piv[:budget]]
            elif self.method in ('aw_hqdeim','aw_hqdeim_cpqr','qdeim_kv','qdeim_key'):
                weights=a if self.method in ('aw_hqdeim','aw_hqdeim_cpqr') else None
                rank=self._select_qdeim(x,budget,weights,keyonly=self.method=='qdeim_key')
                selected=[old[j] for j in rank]
            else:
                # Other methods keep their documented controlled streaming rule:
                # their one-call subset selector receives M+k candidates.
                selected=self._evict(st,old,current_pos,budget=budget)
        self.selector_calls+=int(self.method in ('aw_hqdeim_g','aw_hqdeim','aw_hqdeim_cpqr','qdeim_kv','qdeim_key','attention_topk','h2o','weighted_norm'))
        if len(selected)!=budget or len(set(selected))!=budget:
            raise AssertionError('Batch selector failed to retain exactly M unique positions')
        return selected

    def _capture_live_storage(self, precompact=False):
        kv = self.kv_bytes()
        aux = self.aux_bytes()
        self.peak_kv=max(self.peak_kv,kv)
        self.peak_aux=max(self.peak_aux,aux)
        if precompact:
            self.peak_precompact_kv=max(self.peak_precompact_kv,kv)
            self.peak_precompact_aux=max(self.peak_precompact_aux,aux)

    def _compact(self, st, budget=None):
        m=self.m if budget is None else int(budget)
        recent=[i for i,p in enumerate(st.pos) if p>self.t-self.w]
        old=[i for i,p in enumerate(st.pos) if p<=self.t-self.w]
        if self.method=='full':chosen=list(range(len(st.pos)))
        elif self.method=='sliding' or m==0:chosen=recent
        else:
            if len(old)>m+self.selection_every-1 or (old and self.method=='adaptive_aw_hqdeim'):
                old=self._retain_historical(st,old,m,self.t)
            chosen=sorted(set(old+recent),key=lambda j:st.pos[j])
        if len(chosen)!=len(st.pos):
            with self._timed('compaction'):
                ix=torch.tensor(chosen,device=st.k.device,dtype=torch.long)
                st.k=st.k.index_select(0,ix).contiguous()
                st.v=st.v.index_select(0,ix).contiguous()
                st.scores=st.scores.index_select(0,ix)
                st.votes=st.votes.index_select(0,ix)
                st.pos=[st.pos[i] for i in chosen]
        if self.method!='full':
            assert len(st.pos)<=self.w+m+self.selection_every-1, (self.method,len(st.pos),m)
        self.max_cache_tokens=max(self.max_cache_tokens,len(st.pos))

    def _attention(self, layer_idx, x, cos, sin):
        layer=self.layers[layer_idx]; att=layer.self_attn
        q=att.q_proj(x).view(1,1,self.nq,self.d).transpose(1,2)[0,:,0,:]
        k=att.k_proj(x).view(1,1,self.nkv,self.d).transpose(1,2)[0,:,0,:]
        v=att.v_proj(x).view(1,1,self.nkv,self.d).transpose(1,2)[0,:,0,:]
        # Transformer Qwen2 apply_rotary_pos_emb accepts [B,H,seq,d].
        q4=q[None,:,None,:]; k4=k[None,:,None,:]
        qr,kr=apply_rotary_pos_emb(q4,k4,cos,sin,unsqueeze_dim=1)
        q=qr[0,:,0,:]; k=kr[0,:,0,:]
        outputs=[]
        for g,st in enumerate(self.states[layer_idx]):
            st.k=torch.cat((st.k,k[g:g+1]),0)
            st.v=torch.cat((st.v,v[g:g+1]),0)
            st.pos.append(self.t)
            st.scores=torch.cat((st.scores,torch.zeros(1,device=st.k.device)))
            st.votes=torch.cat((st.votes,torch.zeros(1,device=st.k.device)))
            Q=q[g*self.groups:(g+1)*self.groups]
            scores=(Q@st.k.T)/math.sqrt(self.d)
            probabilities=F.softmax(scores.float(),dim=-1)
            att_group=probabilities.to(st.v.dtype)@st.v
            outputs.append(att_group)
            relevance=probabilities.mean(dim=0).detach()
            st.scores+=relevance
            # Observation-window vote statistic: attention received while locally recent.
            recent_mask=torch.tensor([p>self.t-self.w for p in st.pos],device=st.k.device)
            st.votes+=relevance*recent_mask
        # H2O-style shared-token-set analogue: the historical importance is
        # aggregated across all KV heads in the layer. The more diagnostic
        # attention_topk uses a separate importance ranking for every KV head.
        if self.method=='h2o':
            all_states=self.states[layer_idx]
            positions=all_states[0].pos
            if not all(st.pos==positions for st in all_states):
                raise AssertionError('Shared H2O policy lost aligned positions')
            avg=torch.stack([st.scores for st in all_states]).mean(0)
            for st in all_states: st.scores=avg.clone()
        if self.method in ('adakv','adakv_proxy'):
            sync();ta=time.perf_counter()
            limits=self._allocate_layer_budgets(layer_idx)
            sync();elapsed_allocation=time.perf_counter()-ta
            self.stats['allocation_seconds']+=elapsed_allocation
            self.stats['selection_seconds']+=elapsed_allocation
        else:
            limits=[self.m]*self.nkv
        low=min(limits); high=max(limits)
        self.budget_min=low if self.budget_min is None else min(self.budget_min,low)
        self.budget_max=high if self.budget_max is None else max(self.budget_max,high)
        if self.shared:
            if self.method not in ('attention_topk','weighted_norm','aw_hqdeim','aw_hqdeim_g'):
                raise ValueError('shared applies only to attention_topk, weighted_norm, aw_hqdeim, aw_hqdeim_g')
            layer_states=self.states[layer_idx]
            positions=layer_states[0].pos
            if not all(st.pos==positions for st in layer_states):
                raise AssertionError('Shared head-set requires synchronized indices')
            old=[i for i,p in enumerate(positions) if p<=self.t-self.w]
            recent=[i for i,p in enumerate(positions) if p>self.t-self.w]
            if len(old)>self.m+self.selection_every-1:
                # Build pooled joint representations. Each KV head contributes K and V,
                # so shared spectral selector models cross-head geometry explicitly.
                joint=torch.cat([torch.cat((st.k,st.v),dim=-1) for st in layer_states],dim=-1)
                importance=torch.stack([st.scores for st in layer_states]).mean(0)
                with self._timed('shared_selector'):
                    remaining=old[:]
                    self.reselection_rounds+=1
                    self.reselection_batch_sizes.append(len(old)-self.m)
                    while len(remaining)>self.m:
                        c=remaining[:self.m+1]
                        X=joint[c].float()
                        a=importance[c].float()
                        if self.method=='attention_topk':
                            victim=int(torch.argmin(a).item())
                        elif self.method=='weighted_norm':
                            victim=int(torch.argmin((a+self.eps)*X.square().sum(-1)).item())
                        elif self.method=='aw_hqdeim':
                            ix=self._select_qdeim(X,self.m,a)
                            victim=next(i for i in range(len(c)) if i not in ix)
                        else:
                            Y=X*(a+self.eps).pow(self.gamma).unsqueeze(-1)
                            victim=self._codim_victim(Y)
                            if victim is None:
                                self.minlev_fallback+=1
                                ix=self._select_qdeim(X,self.m,a)
                                victim=next(i for i in range(len(c)) if i not in ix)
                        self.selector_calls+=1
                        self.eviction_count+=1
                        a_min=int(torch.argmin(a).item())
                        norm_min=int(torch.argmin((a+self.eps)*X.square().sum(-1)).item())
                        self.same_att+=int(victim==a_min)
                        self.same_norm+=int(victim==norm_min)
                        remaining=sorted([v for j,v in enumerate(c) if j!=victim]+remaining[self.m+1:],key=lambda j:positions[j])
                selected=sorted(remaining+recent,key=lambda j:positions[j])
                self._capture_live_storage(precompact=True)
                with self._timed('compaction'):
                    for st in layer_states:
                        idx=torch.as_tensor(selected,device=st.k.device,dtype=torch.long)
                        st.k=st.k.index_select(0,idx).contiguous()
                        st.v=st.v.index_select(0,idx).contiguous()
                        st.scores=st.scores.index_select(0,idx)
                        st.votes=st.votes.index_select(0,idx)
                        st.pos=[st.pos[j] for j in selected]
                self.selection_events+=1
                self.stats['selection_seconds']+=self.stats['shared_selector_seconds']-self.stats.get('shared_selector_accounted_seconds',0.0)
                self.stats['shared_selector_accounted_seconds']=self.stats['shared_selector_seconds']
                # compaction time is also selection overhead, and is nonoverlapping
                self.stats['selection_seconds']+=self.stats['compaction_seconds']-self.stats.get('shared_compaction_accounted_seconds',0.0)
                self.stats['shared_compaction_accounted_seconds']=self.stats['compaction_seconds']
            self._capture_live_storage()
            att_out=torch.cat(outputs,dim=0).reshape(1,1,self.nq*self.d)
            return att.o_proj(att_out)
        for g,st in enumerate(self.states[layer_idx]):
            m=limits[g]
            old_count=sum(p<=self.t-self.w for p in st.pos)
            due=(self.method not in ('full','sliding') and
                 (old_count>m+self.selection_every-1 or
                  (self.method=='adaptive_aw_hqdeim' and old_count>0)))
            if due:
                self._capture_live_storage(precompact=True)
                sync(); t0=time.perf_counter()
                self._compact(st,m)
                sync(); self.stats['selection_seconds']+=time.perf_counter()-t0
                self.selection_events+=1
            else:
                self._compact(st,m)
        if self.method in ('adakv','adakv_proxy') and self.selection_every==1:
            actual=sum(sum(p<=self.t-self.w for p in st.pos)
                       for st in self.states[layer_idx])
            assert actual<=self.m*self.nkv,(actual,self.m*self.nkv)
        att_out=torch.cat(outputs,dim=0).reshape(1,1,self.nq*self.d)
        return att.o_proj(att_out)

    def kv_bytes(self):
        return sum((st.k.numel()*st.k.element_size()+st.v.numel()*st.v.element_size())
                   for layer in self.states for st in layer)

    def aux_bytes(self):
        # Actual tensor storage for scores/votes + int64 token-index estimate.
        return sum(st.scores.numel()*st.scores.element_size()+
                   st.votes.numel()*st.votes.element_size()+8*len(st.pos)
                   for layer in self.states for st in layer)

    @torch.inference_mode()
    def step(self, token):
        # Absolute position ids are essential after eviction (RoPE correctness).
        embdev=self.model.model.embed_tokens.weight.device
        ids=torch.tensor([[int(token)]],device=embdev,dtype=torch.long)
        hidden=self.model.model.embed_tokens(ids)
        # Current Qwen2 API: rotary_emb(hidden_states, position_ids)
        pos=torch.tensor([[self.t]],device=hidden.device)
        cos,sin=self.model.model.rotary_emb(hidden,pos)
        for l,layer in enumerate(self.layers):
            # Assumes model on a single device; no accelerate device_map sharding.
            residual=hidden
            normed=layer.input_layernorm(hidden)
            out=self._attention(l,normed,cos,sin)
            hidden=residual+out
            residual=hidden
            hidden=residual+layer.mlp(layer.post_attention_layernorm(hidden))
        hidden=self.model.model.norm(hidden)
        logits=self.model.lm_head(hidden)[0,0].float()
        self.peak_kv=max(self.peak_kv,self.kv_bytes())
        self.peak_aux=max(self.peak_aux,self.aux_bytes())
        if psutil is not None:
            self.peak_rss=max(self.peak_rss,self._rss_bytes())
        self.t+=1
        return logits


def load_model(args):
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    dtype=torch.bfloat16 if args.dtype=='bf16' else (torch.float16 if args.dtype=='fp16' else torch.float32)
    model=AutoModelForCausalLM.from_pretrained(
        args.model,torch_dtype=dtype,attn_implementation='eager',low_cpu_mem_usage=True,
        trust_remote_code=False)
    model=model.to(args.device).eval()
    if model.config.model_type!='qwen2': raise ValueError('Only Qwen2 architecture supported')
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=False)
    return model,tok


def verify_full(model,tok,args):
    """Compare single-step custom Full-KV logits with native HF full forward."""
    ids=tok.encode('The quick brown fox jumps over the lazy dog.',add_special_tokens=False)[:24]
    policy=QwenStreaming(model,'full',args.w,args.m)
    policy.reset(); result=[]
    for token in ids: result.append(policy.step(token))
    x=torch.tensor([ids],device=args.device)
    with torch.inference_mode():
        standard=model(input_ids=x,use_cache=False).logits[0].float()
    got=torch.stack(result)
    abs_err=(got-standard).abs()
    cos=F.cosine_similarity(got,standard,dim=-1)
    data={'max_abs_logit_error':float(abs_err.max()),'mean_abs_logit_error':float(abs_err.mean()),
          'min_cosine_similarity':float(cos.min())}
    print('Full-KV adapter validation:',data,flush=True)
    if (data['min_cosine_similarity']<args.verify_min_cos or
            data['max_abs_logit_error']>args.verify_max_abs):
        raise AssertionError('Full-KV implementation diverges from native HF forward')
    return data


def verify_selectors(args):
    """Random and heavy-tailed tests at M in {8,16,32,128}.

    Check exact *discard identity*, not pivot sequence; also check interpolation
    identity and eta's trivial floor. Test runs entirely in CPU FP64 for stability.
    """
    rng=np.random.default_rng(args.seed)
    results=[]
    for m in (8,16,32,128):
        n=m+1;d=max(2*128,n)
        for distribution in ('normal','heavy_tail','weighted'):
            passed=0; skipped=0; mismatches=0; max_interpolation_error=0.;min_eta=1.
            for trial in range(args.selector_trials):
                X=rng.normal(size=(n,d))
                if distribution=='heavy_tail':
                    X=X*np.exp(rng.uniform(-2,2,size=(n,1)))
                if distribution=='weighted':
                    X=X*np.sqrt(np.exp(rng.uniform(-2,2,size=(n,1))))
                u,s,_=np.linalg.svd(X,full_matrices=False)
                if s[-1]/s[0]<1e-8:skipped+=1;continue
                z=u[:,-1];victim=int(np.argmax(abs(z)))
                piv=scipy_qr(u[:,:m].T,pivoting=True,mode='economic')[2]
                removed=int(set(range(n)).difference(set(piv[:m])).pop())
                # Greedy CPQR and max-volume codimension-one selection need not
                # agree; record discrepancies rather than discarding those trials.
                if removed!=victim: mismatches+=1
                kept=[j for j in range(n) if j!=victim]
                U=u[:,:m];interpolator=U@np.linalg.solve(U[kept,:],X[kept,:])
                actual=np.linalg.norm(X-interpolator)
                expected=s[-1]/abs(z[victim])
                relative=abs(actual-expected)/max(expected,1e-12)
                max_interpolation_error=max(max_interpolation_error,relative)
                if relative>1e-5:
                    raise AssertionError(f'Interpolation identity mismatch: {relative}')
                eta=np.sum(s[:m]**2)/np.sum(s**2)
                if eta+1e-12<m/n:raise AssertionError('Trivial eta floor violated')
                min_eta=min(min_eta,eta)
                passed+=1
            results.append({'M':m,'distribution':distribution,'passed':passed,
                            'skipped_ill_conditioned':skipped,'cpqr_vs_gram_mismatches':mismatches,
                             'cpqr_vs_gram_agreement_fraction':(passed-mismatches)/passed if passed else None,
                             'min_eta':min_eta,
                            'max_relative_interpolation_identity_error':max_interpolation_error})
    return {'tests':results,'note':'Near-ties/rank deficiency require careful interpretation.'}


def verify_new_selectors(args):
    """Synthetic checks on selection rules independent of pretrained model."""
    seed_all(args.seed)
    class Dummy: pass
    obj=Dummy(); obj.d=4; obj.curdkv_proj_dim=20; obj.curdkv_num_sinks=1
    obj.keydiff_anchor='raw'; obj.stats=defaultdict(float)
    obj._timed=QwenStreaming._timed.__get__(obj)
    obj._select_curdkv=QwenStreaming._select_curdkv.__get__(obj)
    obj._select_keydiff=QwenStreaming._select_keydiff.__get__(obj)
    st=CacheHead(torch.tensor([[1.,0,0,0],[1.,0,0,0],[-1.,0,0,0],[0,1.,0,0]]),
                 torch.ones(4,4),[0,1,2,3],torch.zeros(4),torch.zeros(4))
    # KeyDiff raw centroid = [0.25,0.25,0,0]; antipodal key is most distinctive.
    keydiff=obj._select_keydiff(st,[0,1,2,3],1)
    assert keydiff==[2],keydiff
    curdkv=obj._select_curdkv(st,[0,1,2,3],2)
    assert len(curdkv)==2 and 0 in curdkv and len(set(curdkv))==2,curdkv
    # Anchor and sink policies must not select outside the candidate set.
    assert all(i in [0,1,2,3] for i in curdkv+keydiff)
    return {'pass':True,'curdkv_selected':curdkv,'keydiff_selected':keydiff,
            'note':'Synthetic selector checks only; no HF model correctness claim.'}


def load_blocks(tok,files,lengths,max_blocks,skip_tokens=0,stride=0):
    """Non-overlapping blocks in token space. Must supply enough held-out text."""
    for file in files:
        path=Path(file)
        data=path.read_text(encoding='utf-8')
        token_ids=tok.encode(data,add_special_tokens=False)
        for T in lengths:
            step=stride or T
            if step<T: raise ValueError('Stride < T violates non-overlap')
            start=skip_tokens; n=0
            while start+T<=len(token_ids) and n<max_blocks:
                yield {'domain':path.stem,'length':T,'block':n,'start_offset':start,'tokens':token_ids[start:start+T]}
                n+=1;start+=step
            if n==0:
                print(f'WARNING: {path} has too few tokens for T={T}',flush=True)


def make_policy(model,args,method,seed):
    return QwenStreaming(model,method,args.w,args.m,args.gamma,args.eps,
                         args.adaptive_tol,args.adaptive_min_rank,args.snap_pool,
                         args.selection_every,(args.shared and method!='full'),seed,
                         args.compare_selectors,args.diagnostics_every,
                          args.compare_every,args.compare_max,args.adaptive_min_head,args.energy_diagnostics,
                          args.adakv_alpha,args.manifold_window,
                           args.curdkv_proj_dim,args.curdkv_num_sinks,args.keydiff_anchor,
                           amortization_mode=args.amortization_mode)


def reference_pass(model,args,tokens,refpath=None):
    """Reference outputs per *position*, memory-mapped only if KL is requested."""
    policy=make_policy(model,args,'full',args.seed)
    policy.reset()
    target_logp=[]; full_lse=[]
    mm=None
    if refpath is not None:
        mm=np.memmap(refpath,mode='w+',dtype='float16',shape=(len(tokens)-1,model.config.vocab_size))
    sync();start=time.perf_counter()
    for j in range(len(tokens)-1):
        z=policy.step(tokens[j]); lp=F.log_softmax(z,dim=-1)
        target_logp.append(float(lp[tokens[j+1]]))
        if mm is not None: mm[j]=z.detach().cpu().numpy().astype('float16')
    sync();secs=time.perf_counter()-start
    if mm is not None: mm.flush(); del mm
    return np.array(target_logp),secs,policy.peak_kv,policy.peak_aux


def evaluate(model,args,sample,method,full_logp,refpath=None):
    ids=sample['tokens']; n=len(ids)-1
    policy=make_policy(model,args,method,args.seed); policy.reset()
    nll=np.empty(n,dtype=np.float64)
    kl=np.empty(n,dtype=np.float64) if refpath else None
    logit_mse=np.empty(n,dtype=np.float64) if refpath else None
    ref=None
    if refpath:
        ref=np.memmap(refpath,mode='r',dtype='float16',shape=(n,model.config.vocab_size))
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    sync();start=time.perf_counter()
    for j in range(n):
        logits=policy.step(ids[j]); lp=F.log_softmax(logits,dim=-1)
        nll[j]=-float(lp[ids[j+1]])
        if ref is not None:
            f=torch.from_numpy(np.asarray(ref[j],dtype=np.float32).copy()).to(logits.device)
            flp=F.log_softmax(f,dim=-1)
            kl[j]=float(torch.sum(flp.exp()*(flp-lp)))
            logit_mse[j]=float(torch.mean((f-logits)**2))
    sync();elapsed=time.perf_counter()-start
    peak_gpu=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    if ref is not None: del ref
    cut=args.w+args.m
    # Logit for position t predicts token t+1. t=cut is definitely saturated.
    sat=np.arange(n)>=cut
    result={
        'model':args.model,'domain':sample['domain'],'length':sample['length'],
        'block':sample['block'],'start_offset':sample.get('start_offset'),
        'method':method,'seed':args.seed,
        'W':args.w,'M':args.m,'gamma':args.gamma,'eps':args.eps,
        'eval_positions':n,'saturated_positions':int(sat.sum()),
        'ppl_all':finite(np.exp(nll.mean())),
        'ppl_sat':finite(np.exp(nll[sat].mean())) if sat.any() else None,
        'delta_ppl_percent_all':finite(100*(np.exp(nll.mean()+full_logp.mean())-1)),
        'delta_ppl_percent_sat':finite(100*(np.exp(nll[sat].mean()+full_logp[sat].mean())-1)) if sat.any() else None,
        'mean_nll_all':finite(nll.mean()),'mean_nll_sat':finite(nll[sat].mean()) if sat.any() else None,
        'kl_all':finite(kl.mean()) if kl is not None else None,
        'kl_sat':finite(kl[sat].mean()) if kl is not None and sat.any() else None,
        'logit_mse_all':finite(logit_mse.mean()) if logit_mse is not None else None,
        'elapsed_seconds':finite(elapsed), 'tokens_per_second':finite(n/elapsed),
        'elapsed_seconds_excluding_comparison':finite(max(0.,elapsed-policy.stats['comparison_diagnostic_seconds'])),
        'tokens_per_second_excluding_comparison':finite(n/max(1e-12,elapsed-policy.stats['comparison_diagnostic_seconds'])),
        'selection_seconds':finite(policy.stats['selection_seconds']),
        'comparison_diagnostic_seconds':finite(policy.stats['comparison_diagnostic_seconds']),
        'selection_seconds_excluding_diagnostics':finite(max(0.,policy.stats['selection_seconds']-policy.stats['comparison_diagnostic_seconds'])),
        'selection_seconds_per_call_excluding_diagnostics':finite(max(0.,policy.stats['selection_seconds']-policy.stats['comparison_diagnostic_seconds'])/policy.selector_calls) if policy.selector_calls else None,
        'svd_seconds_excluding_comparison':finite(max(0.,policy.stats['svd_seconds']-policy.stats['comparison_svd_seconds'])),
        'qr_seconds_excluding_comparison':finite(max(0.,policy.stats['qr_seconds']-policy.stats['comparison_qr_seconds'])),
        'svd_seconds_per_call_excluding_comparison':finite(max(0.,policy.stats['svd_seconds']-policy.stats['comparison_svd_seconds'])/max(1,policy.stats['svd_calls']-policy.stats['comparison_svd_calls'])) if policy.stats['svd_calls']>policy.stats['comparison_svd_calls'] else None,
        'qr_seconds_per_call_excluding_comparison':finite(max(0.,policy.stats['qr_seconds']-policy.stats['comparison_qr_seconds'])/max(1,policy.stats['qr_calls']-policy.stats['comparison_qr_calls'])) if policy.stats['qr_calls']>policy.stats['comparison_qr_calls'] else None,
        'eigh_seconds_per_call':finite(policy.stats['eigh_seconds']/policy.stats['eigh_calls']) if policy.stats['eigh_calls'] else None,
        'eigh_calls':int(policy.stats['eigh_calls']),
        'svd_calls_excluding_comparison':int(policy.stats['svd_calls']-policy.stats['comparison_svd_calls']),
        'qr_calls_excluding_comparison':int(policy.stats['qr_calls']-policy.stats['comparison_qr_calls']),
        'svd_seconds':finite(policy.stats['svd_seconds']),
        'allocation_seconds':finite(policy.stats['allocation_seconds']),
        'allocation_nonuniform_events':int(policy.stats['allocation_nonuniform_events']),
        'allocation_events':int(policy.stats['allocation_events']),
        'allocation_absolute_deviation':finite(policy.stats['allocation_absolute_deviation']),
        'qr_seconds':finite(policy.stats['qr_seconds']),
        'eigh_seconds':finite(policy.stats['eigh_seconds']),
        'scoring_seconds':finite(policy.stats['scoring_seconds']),
        'selector_policy_seconds_inclusive':finite(policy.stats['selector_policy_seconds']),
        'compaction_seconds':finite(policy.stats['compaction_seconds']),
        'diagnostics_seconds':finite(policy.stats['diagnostics_seconds']),
        'model_and_other_seconds':finite(max(0,elapsed-policy.stats['selection_seconds'])),
        'selection_time_fraction':finite(policy.stats['selection_seconds']/elapsed) if elapsed>0 else None,
        'selection_time_fraction_excluding_diagnostics':finite(max(0.,policy.stats['selection_seconds']-policy.stats['comparison_diagnostic_seconds'])/elapsed) if elapsed>0 else None,
        'selection_events':policy.selection_events,
        'reselection_rounds':policy.reselection_rounds,
        'mean_evictions_per_reselection':finite(np.mean(policy.reselection_batch_sizes)) if policy.reselection_batch_sizes else None,
        'peak_precompact_kv_bytes':policy.peak_precompact_kv,
        'peak_precompact_aux_bytes':policy.peak_precompact_aux,
        'shared_historical_indices':bool(args.shared),
        'gamma_power_convention':'weight=(attention+eps)^gamma',
        'peak_process_rss_bytes':policy.peak_rss or None,
        'protocol':'A_standardized_streaming_adaptation',
        'implementation_status':('published_selection_rule_streaming_schedule_adaptation'
            if method in ('curdkv','keydiff','manifoldkv','windowed_manifoldkv','adakv','adakv_proxy','manifold_proxy')
            else 'controlled_streaming_research_baseline'),
        'device':args.device,'dtype':args.dtype,
        'token_ids_sha256':hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest(),
        'mean_historical_tokens_per_kv_head':finite(np.mean([sum(p<policy.t-policy.w for p in st.pos)
            for layer in policy.states for st in layer])) if policy.states else None,
        'head_budget_min':policy.budget_min,
        'head_budget_max':policy.budget_max,
        'peak_gpu_allocated_bytes':peak_gpu,
        'peak_active_kv_bytes':policy.peak_kv,
        'end_active_kv_bytes':policy.kv_bytes(),
        'peak_aux_bytes':policy.peak_aux,
        'end_aux_bytes':policy.aux_bytes(),
        'selection_calls':policy.selector_calls,
        'single_eviction_count':policy.eviction_count,
        'eviction_agreement_attention':finite(policy.same_att/policy.eviction_count) if policy.eviction_count else None,
        'eviction_agreement_weighted_norm':finite(policy.same_norm/policy.eviction_count) if policy.eviction_count else None,
        'rank_deficiency_or_batch_fallbacks':policy.minlev_fallback,
        'is_strict_budget':args.selection_every==1,
        'historical_reselection_policy':args.amortization_mode,
        'batch_policy_caveat':'At k>1 Gram uses top-M Gram eigenspace plus CPQR, not the codimension-one eviction rule',
        'codimension_one_calls':policy.codim_calls,
        'codimension_one_cpqr_agreements':policy.codim_agree,
        'codimension_one_cpqr_mismatches':policy.codim_mismatch,
        'spectral_assumption_met_calls':policy.spectral_assumption_met,
        'spectral_fallback_calls':policy.spectral_assumption_failed,
        'codimension_one_comparisons':policy.selector_comparisons,
        'codimension_one_cpqr_agreement_fraction':finite(policy.codim_agree/policy.selector_comparisons) if policy.selector_comparisons else None,
        'spectral_eligible_calls':policy.spectral_eligible,
        'spectral_fallback_fraction':finite(policy.spectral_assumption_failed/policy.spectral_eligible) if policy.spectral_eligible else None,
        'comparison_sampling_stride':args.compare_every,
        'comparison_max_per_run':args.compare_max,
        'comparison_scope':'gram valid codim decisions sampled; not a universal equivalence proof',
        'projection_seconds':finite(policy.stats['projection_seconds']),
        'cosine_seconds':finite(policy.stats['cosine_seconds']),
        'mean_energy_fraction_eta_M':finite(policy.energy_sum/policy.energy_n) if policy.energy_n else None,
        'mean_eta_M_excess_over_trivial_bound':finite(policy.energy_excess_sum/policy.energy_n) if policy.energy_n else None,
        'max_cached_tokens_per_head':policy.max_cache_tokens,
        'advertised_historical_budget':args.m,
        'total_historical_budget_per_layer':args.m*policy.nkv,
        'adakv_alpha':args.adakv_alpha,
        'manifold_window':args.manifold_window,
        'curdkv_proj_dim':args.curdkv_proj_dim,
        'curdkv_num_sinks':args.curdkv_num_sinks,
        'keydiff_anchor':args.keydiff_anchor,
        'staging_tokens_extra_per_head':args.selection_every-1,
        'amortization_mode':args.amortization_mode,
        'peak_staging_token_capacity_per_head':args.w+args.m+args.selection_every-1,
        'post_saturation_fidelity_flag':bool(sat.any()),
    }
    curves={'position':list(range(n)),'nll':nll.tolist(),'full_nll':(-full_logp).tolist()}
    if kl is not None:curves['kl_full_to_compressed']=kl.tolist()
    return result,curves,policy.eviction_records


def generation(model,tok,args,task,method):
    """Free-running generation and exact-string retrieval scoring from JSONL tasks."""
    prompt=str(task['prompt']); answer=str(task.get('answer',''))
    ids=tok.encode(prompt,add_special_tokens=False)
    if len(ids)>args.max_prompt: ids=ids[-args.max_prompt:]
    policy=make_policy(model,args,method,args.seed);policy.reset()
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    sync();t0=time.perf_counter()
    logits=None
    for token in ids:logits=policy.step(token)
    sync();ttft_prefill=time.perf_counter()-t0
    decoded=[];sync();begin=time.perf_counter()
    for _ in range(args.max_new_tokens):
        token=int(torch.argmax(logits).item())
        if token==tok.eos_token_id:break
        decoded.append(token)
        logits=policy.step(token)
    sync();gen_time=time.perf_counter()-begin
    txt=tok.decode(decoded,skip_special_tokens=True)
    # An exact-substring proxy; official datasets need their own task scorer.
    success=answer.strip().lower() in txt.lower() if answer.strip() else None
    return {'task_id':task.get('id',''), 'method':method,'prompt_tokens':len(ids),
            'generated_tokens':len(decoded),'answer':answer,'output':txt,
            'substring_match':success,'serial_prefill_seconds':ttft_prefill,
            'decode_seconds':gen_time,'decode_tokens_per_second':finite(len(decoded)/gen_time) if gen_time else None,
            'peak_active_kv_bytes':policy.peak_kv,
        'end_active_kv_bytes':policy.kv_bytes(),'peak_aux_bytes':policy.peak_aux,
            'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}


def analyze_metrics(csv_path, output_path, baseline='aw_hqdeim', bootstrap=2000):
    """Paired inference across distinct text blocks within each domain/length.

    Each domain/length is separate to prevent reusing overlapping prefixes
    across context lengths as nominally independent observations.
    """
    from scipy.stats import wilcoxon
    with open(csv_path, newline='',encoding='utf-8') as fh:
        records=list(csv.DictReader(fh))
    grouped=defaultdict(dict)
    for r in records:
        key=(r['domain'],int(r['length']),int(r['block']),r.get('start_offset',''))
        grouped[key][r['method']]=r
    results=[]
    rng=np.random.default_rng(20261109)
    for domain,length in sorted(set((k[0],k[1]) for k in grouped)):
        keys=[k for k in grouped if k[0]==domain and k[1]==length]
        other_methods=sorted(set(name for k in keys for name in grouped[k]))
        for method in other_methods:
            if method==baseline:continue
            for metric in ('mean_nll_sat','elapsed_seconds','peak_active_kv_bytes',
                           'selection_seconds','ppl_sat'):
                paired=[]
                for k in keys:
                    r=grouped[k]
                    if baseline not in r or method not in r:continue
                    a=r[baseline].get(metric); b=r[method].get(metric)
                    if a in ('',None) or b in ('',None):continue
                    paired.append((float(a),float(b)))
                if not paired:continue
                arr=np.array(paired)
                differences=arr[:,0]-arr[:,1]
                n=len(differences)
                boot=np.mean(rng.choice(differences,size=(bootstrap,n),replace=True),axis=1)
                ci=np.quantile(boot,[.025,.975])
                pval=None
                if n>=2 and np.any(differences!=0):
                    pval=float(wilcoxon(differences).pvalue)
                results.append({'domain':domain,'length':length,'baseline':baseline,
                    'competitor':method,'metric':metric,'n_distinct_blocks':n,
                    'mean_paired_difference_baseline_minus_competitor':float(differences.mean()),
                    'bootstrap_ci_95_low':float(ci[0]),'bootstrap_ci_95_high':float(ci[1]),
                    'wilcoxon_unadjusted_p':pval,
                    'note':'Exploratory; adjust p-values for multiple tests before significance claims.'})
    dump_json(output_path,{'comparisons':results,'resampling_unit':'distinct (domain,length,block,start_offset)',
        'warning':'Identical blocks with different seeds are NOT independent; ensure one deterministic run per key.'})
    print(f'Analyzed {len(results)} paired metric comparisons -> {output_path}',flush=True)


def analyze_sweep(csv_path, dest, bootstrap=1000):
    """Paired block-level contrasts *within* a fixed experimental configuration.

    Deterministic repeated seeds on the same token block are deduplicated.
    A Wilcoxon test is not reported for fewer than six distinct blocks; the
    resulting bootstrap intervals are descriptive and not independent across
    different context-length experiments on overlapping texts.
    """
    from scipy.stats import wilcoxon
    import collections
    rng=np.random.default_rng(20261112)
    with open(csv_path,newline='',encoding='utf-8') as handle:
        rows=list(csv.DictReader(handle))
    cells=collections.defaultdict(dict)
    for r in rows:
        # Ignore seed for deterministic selectors; each block is one sample.
        cfg=(r.get('study','main'),r['domain'],int(r['length']),
             int(r['W']),int(r['M']),r['gamma'],r['eps'],
             r.get('staging_tokens_extra_per_head','0'),r.get('shared_historical_indices','False'))
        block=(int(r['block']),int(r.get('start_offset') or 0))
        cells[cfg][(block,r['method'])]=r
    contrasts=[]
    for cfg,observations in cells.items():
        methods=sorted(set(m for _,m in observations))
        comparisons=[]
        for a,b in [('aw_hqdeim_g','aw_hqdeim'),('aw_hqdeim_g','attention_topk'),
                    ('aw_hqdeim_g','weighted_norm'),('aw_hqdeim','attention_topk')]:
            if a in methods and b in methods:comparisons.append((a,b))
        for a,b in comparisons:
            for metric in ('mean_nll_sat','elapsed_seconds','selection_seconds',
                           'peak_active_kv_bytes','peak_precompact_kv_bytes'):
                distinct_blocks=sorted(set(blk for blk,_ in observations))
                differences=[]
                for blk in distinct_blocks:
                    ra=observations.get((blk,a));rb=observations.get((blk,b))
                    if ra is None or rb is None:continue
                    va=ra.get(metric);vb=rb.get(metric)
                    if va in ('',None) or vb in ('',None):continue
                    differences.append(float(va)-float(vb))
                if not differences:continue
                dif=np.array(differences,dtype=float)
                ci=np.quantile(rng.choice(dif,size=(bootstrap,len(dif)),replace=True).mean(1),[.025,.975])
                p=None
                if len(dif)>=6 and np.any(np.abs(dif)>1e-12):
                    p=float(wilcoxon(dif).pvalue)
                contrasts.append({'configuration':cfg,'method_a':a,'method_b':b,
                                  'metric':metric,'n_blocks':len(dif),
                                  'mean_a_minus_b':float(dif.mean()),
                                  'median_a_minus_b':float(np.median(dif)),
                                  'bootstrap_ci_low':float(ci[0]),
                                  'bootstrap_ci_high':float(ci[1]),
                                  'wilcoxon_p':p})
    # Family-wise adjustment within each study/domain/length/metric.
    families=collections.defaultdict(list)
    for i,r in enumerate(contrasts):
        if r['wilcoxon_p'] is not None:
            cfg=r['configuration']
            families[(cfg[0],cfg[1],cfg[2],r['metric'])].append(i)
    for indices in families.values():
        order=sorted(indices,key=lambda i:contrasts[i]['wilcoxon_p'])
        adj=0.
        for j,i in enumerate(order):
            adj=max(adj,min(1.,(len(order)-j)*contrasts[i]['wilcoxon_p']))
            contrasts[i]['holm_p']=adj
    dump_json(dest,{'contrasts':contrasts,
                    'independent_unit':'one nonoverlapping token block within a domain and context length',
                    'warning':'No GPU inference claims; no cross-length pooling; bootstrap intervals are exploratory.'})


def analyze_reviewer_campaign(csv_path, dest):
    """Generate honest E1-E7 descriptive statistics, no fake replication.

    Across context lengths source blocks may overlap; report each domain/length
    separately. Summaries here are descriptive, not significance tests.
    """
    from collections import defaultdict
    with open(csv_path, newline='', encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError('Empty metrics input')
    def val(r, name):
        try:
            x=float(r.get(name, ''))
            return x if math.isfinite(x) else None
        except (TypeError,ValueError):
            return None
    cells=defaultdict(list)
    for r in rows:
        cfg=(r.get('study'),r.get('domain'),r.get('length'),r.get('method'),
             r.get('M'),r.get('gamma'),r.get('eps'),
             r.get('staging_tokens_extra_per_head'),r.get('shared_historical_indices'))
        cells[cfg].append(r)
    metrics=('delta_ppl_percent_sat','mean_nll_sat','selection_seconds_excluding_diagnostics',
             'selection_seconds_per_call_excluding_diagnostics','svd_seconds_excluding_comparison',
             'qr_seconds_excluding_comparison','eigh_seconds',
             'eigh_seconds_per_call','svd_seconds_per_call_excluding_comparison',
             'qr_seconds_per_call_excluding_comparison',
             'peak_active_kv_bytes','peak_precompact_kv_bytes','peak_process_rss_bytes',
             'selection_calls','codimension_one_comparisons',
             'codimension_one_cpqr_agreement_fraction','spectral_fallback_fraction',
             'mean_evictions_per_reselection','tokens_per_second')
    summaries=[]
    for cfg, rs in sorted(cells.items(), key=lambda z:str(z[0])):
        seen=set()
        for r in rs:
            block=(r.get('domain'),r.get('length'),r.get('start_offset'),r.get('token_ids_sha256'))
            if block in seen:
                raise ValueError(f'Duplicate sample/variant: {cfg}, {block}')
            seen.add(block)
        d={'study':cfg[0],'domain':cfg[1],'length':cfg[2],'method':cfg[3],
           'M':cfg[4],'gamma':cfg[5],'eps':cfg[6],
           'staging_tokens_extra_per_head':cfg[7],
           'shared_historical_indices':cfg[8],'n_distinct_blocks':len(rs)}
        for key in metrics:
            values=[val(r,key) for r in rs]
            values=[v for v in values if v is not None]
            d[key+'_mean']=float(np.mean(values)) if values else None
            d[key+'_median']=float(np.median(values)) if values else None
        # Exact aggregate counts instead of averaging per-run agreement rates.
        ncomp=sum(val(r,'codimension_one_comparisons') or 0 for r in rs)
        nagree=sum(val(r,'codimension_one_cpqr_agreements') or 0 for r in rs)
        d['pooled_comparisons']=int(ncomp)
        d['pooled_agreement_fraction']=nagree/ncomp if ncomp else None
        summaries.append(d)
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    out=dest/'reviewer_E1_E7_summary.csv'
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    by_study=defaultdict(int)
    for r in rows:by_study[r['study']]+=1
    dump_json(dest/'reviewer_E1_E7_manifest.json',{
        'rows':len(rows),'rows_by_study':dict(by_study),
        'groups':len(summaries),'summary_csv':str(out),
        'caveats':['No cross-length independent-sample assumption',
                   'CPU serial eager timing is not serving throughput',
                   'Comparison instrumentation is tracked separately',
                   'Gram codimension-one and greedy CPQR are not universally equivalent',
                   'Batch k>1 uses a different multi-eviction policy and staging slots',
                   'Small block count per domain/length; descriptive rather than confirmatory inference']})
    print(f'Wrote {out} ({len(summaries)} groups; {len(rows)} rows)',flush=True)


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model',default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--device',default='cpu');p.add_argument('--dtype',choices=('bf16','fp16','fp32'),default='fp32')
    p.add_argument('--text_files',nargs='*',default=[])
    p.add_argument('--lengths',default='2048,4096,8192')
    p.add_argument('--max_blocks',type=int,default=10)
    p.add_argument('--skip_tokens',type=int,default=0)
    p.add_argument('--stride',type=int,default=0)
    p.add_argument('--methods',default='full,h2o,attention_topk,weighted_norm,leverage_score,aw_hqdeim,aw_hqdeim_g')
    p.add_argument('--w',type=int,default=256);p.add_argument('--m',type=int,default=128)
    p.add_argument('--gamma',type=float,default=.5)
    p.add_argument('--eps',type=float,default=1e-6)
    p.add_argument('--adaptive_tol',type=float,default=.01)
    p.add_argument('--adaptive_min_rank',type=int,default=1)
    p.add_argument('--adaptive_min_head',type=int,default=0,
                   help='Optional extra minimum quota, not part of Ada-KV Algorithm 1; default 0')
    p.add_argument('--adakv_alpha',type=float,default=1.0,
                   help='1 = exact Ada-KV Algorithm 1; <1 = safeguard blending with uniform allocation')
    p.add_argument('--curdkv_proj_dim',type=int,default=20,
                   help='CurDKV Gaussian projection dimension (paper r=20)')
    p.add_argument('--curdkv_num_sinks',type=int,default=4,
                   help='Absolute initial-token sink quota for CurDKV within historical M; 0 disables')
    p.add_argument('--keydiff_anchor',choices=('raw','normalized'),default='raw',
                   help='KeyDiff paper evaluated efficient variant: mean RAW keys')
    p.add_argument('--verify_new_selectors',action='store_true',
                   help='Run synthetic functional checks on CurDKV and KeyDiff before model load')
    p.add_argument('--selector_tests_only',action='store_true',
                   help='Validate new selectors without downloading/loading Qwen')
    p.add_argument('--manifold_window',type=int,default=512,
                   help='Centroid reference window size for streaming windowed ManifoldKV')
    p.add_argument('--energy_diagnostics',action='store_true',
                   help='Enable SVD energy diagnostic, timed separately; off for fair runtime comparisons')
    p.add_argument('--snap_pool',type=int,default=5)
    p.add_argument('--amortization_mode',choices=('batch','sequential'),default='batch',
                   help='batch: one M+k->M selection; sequential: k successive M+1->M decisions')
    p.add_argument('--selection_every',type=int,default=1,
                   help='1=strict W+M; B>1 uses explicitly extra B-1 KV staging slots')
    p.add_argument('--compare_selectors',action='store_true',
                   help='Sampled numerical cross-check of Gram vs SVD-CPQR decisions')
    p.add_argument('--compare_every',type=int,default=256,
                   help='Compare every N eligible Gram codimension-one decisions; costs separately tracked')
    p.add_argument('--compare_max',type=int,default=32,
                   help='Upper limit on additional CPQR comparisons per evaluation (runtime safety)')
    p.add_argument('--diagnostics_every',type=int,default=10,
                   help='Subsample per-eviction JSONL diagnostics; overlap rates always use all evictions')
    p.add_argument('--verify_selectors',action='store_true')
    p.add_argument('--selector_trials',type=int,default=30)
    p.add_argument('--shared',action='store_true',help='One identical retained historical index set for all KV heads per layer')
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--compute_kl',action='store_true',help='Approximate KL (fp16 disk reference logits): 2*T*vocab bytes')
    p.add_argument('--tasks_jsonl',default='',help='Generation retrieval tasks, JSONL with prompt/answer/id')
    p.add_argument('--max_prompt',type=int,default=8192)
    p.add_argument('--max_new_tokens',type=int,default=64)
    p.add_argument('--verify_full',action='store_true')
    p.add_argument('--verify_min_cos',type=float,default=.999)
    p.add_argument('--verify_max_abs',type=float,default=.25,
                   help='Absolute logit error tolerance in chosen model dtype')
    p.add_argument('--save_dir',default='results_qwen25_unified')
    p.add_argument('--analyze_only',default='',help='Analyze an existing metrics CSV; no model loaded')
    p.add_argument('--reviewer_analyze_only',default='',
                   help='Produce E1-E7 grouped descriptive CSV from aggregate; no model loaded')
    p.add_argument('--analyze_baseline',default='aw_hqdeim')
    p.add_argument('--sweep',choices=('none','gamma','epsilon','amortization','budget','headsets','all'),default='none',
                   help='Run a targeted reviewer sensitivity campaign on matched blocks')
    p.add_argument('--gamma_grid',default='0,0.25,0.5,1')
    p.add_argument('--eps_grid',default='1e-8,1e-6,1e-4,1e-2')
    p.add_argument('--k_grid',default='1,2,4,8')
    p.add_argument('--m_grid',default='32,64,128,256')
    p.add_argument('--save_curves',action='store_true',help='Save per-position NLL and KL curves for every run')
    return p.parse_args()


def main():
    args=arguments()
    if args.reviewer_analyze_only:
        analyze_reviewer_campaign(args.reviewer_analyze_only,args.save_dir)
        return
    if args.analyze_only:
        dest=Path(args.save_dir);dest.mkdir(parents=True,exist_ok=True)
        analyze_metrics(Path(args.analyze_only),dest/'paired_analysis.json',args.analyze_baseline)
        return
    if args.selector_tests_only:
        out=Path(args.save_dir);out.mkdir(parents=True,exist_ok=True)
        checks=verify_new_selectors(args)
        dump_json(out/'new_selector_checks.json',checks)
        print('New selector tests:',checks,flush=True)
        return
    if args.shared and any(x.strip() not in ('attention_topk','weighted_norm','aw_hqdeim','aw_hqdeim_g','full') for x in args.methods.split(',')):
        raise ValueError('Shared sets supported only for attention_topk, weighted_norm, aw_hqdeim, aw_hqdeim_g, full')
    if args.w<1 or args.m<0:raise ValueError('W>=1 and M>=0 required')
    if args.snap_pool%2!=1:raise ValueError('--snap_pool must be odd')
    if args.selection_every!=1 and any(x in args.methods.split(',') for x in ('adakv','adakv_proxy')):
        raise ValueError('adakv_proxy needs selection_every=1')
    methods=[m.strip() for m in args.methods.split(',') if m.strip()]
    if any(m not in METHODS for m in methods):raise ValueError(f'Unknown methods: {methods}')
    if not (args.text_files or args.tasks_jsonl or args.verify_full or args.verify_selectors or args.verify_new_selectors):
        raise ValueError('Supply --text_files or --tasks_jsonl or --verify_full')
    if args.device.startswith('cuda') and args.dtype=='fp32':
        print('WARNING: FP32 7B model requires substantial VRAM',flush=True)
    seed_all(args.seed)
    out=Path(args.save_dir);out.mkdir(parents=True,exist_ok=True)
    dump_json(out/'args.json',vars(args))
    dump_json(out/'protocol.json',{
        'name':'Protocol A - standardized eager streaming',
        'model':args.model,'device':args.device,'precision':args.dtype,
        'methods':[x.strip() for x in args.methods.split(',') if x.strip()],
        'candidate_policy':'all retained historical entries plus newly aged-out token',
        'protected_recent_window_per_head':args.w,
        'historical_budget_per_head_fixed':args.m,
        'adaptive_aggregate_historical_budget_per_layer':'M * number_of_kv_heads',
        'adaptive_total_per_layer':'M * number_of_kv_heads',
        'selection_frequency_tokens':args.selection_every,
        'sweep':args.sweep,
        'amortization_semantics':args.amortization_mode+'; temporary up to k-1 historical positions',
        'shared_variant':'identical historical positions across KV heads, averaged attention and concatenated K/V features',
        'new_methods_status':'CurDKV Algorithm 1 and KeyDiff Eq. 8 on retained historical candidates; streaming schedule adapted, NOT official native implementations',
        'curdkv_rule':'Gaussian r-dimensional projection shared K/V within head, product of projected squared norms; absolute sinks pinned within M',
        'keydiff_rule':'negative cosine similarity to raw-key mean anchor, historical candidates only',
        'aw_hqdeim_rule':'original weighted joint-KV SVD+CPQR',
        'aw_hqdeim_g_rule':'Gram smallest-eigenvector maximum-absolute-entry eviction when numerical assumptions hold; SVD+CPQR fallback',
        'adaptive_method':'Ada-KV Algorithm 1 global top-B head allocation on retained historical candidates; paper input/schedule adapted',
        'adakv_alpha':args.adakv_alpha,
        'geometric_method':'ManifoldKV Euclidean distance to centroid of retained history; optional windowed centroid',
        'manifold_window':args.manifold_window,
        'curdkv_proj_dim':args.curdkv_proj_dim,
        'curdkv_num_sinks':args.curdkv_num_sinks,
        'keydiff_anchor':args.keydiff_anchor,
        'h2o_snapkv':'online approximations, NOT native published reproduction',
        'performance_caveat':'serial eager single-token prefill, not production flash attention',
        'timings':'synchronized wall-clock, inclusive selection, nested components not additive; optional comparator work excluded in separate net columns',
        'comparator_every':args.compare_every,'comparator_max':args.compare_max,
        'equivalence_note':'Gram max-volume deletion and greedy SVD-CPQR need not choose same evicted token',
        'memory':'persistent actual K/V tensor bytes; aux tensor/index estimated; process RSS optional',
        'statistical_unit':'distinct nonoverlapping tokenized blocks, not repeated deterministic seeds',
        'python':sys.version,'pytorch':torch.__version__,
        'transformers':__import__('transformers').__version__,
        'platform':platform.platform()})
    model,tok=load_model(args)
    print('Loaded model:',model.config.model_type,'query heads=',model.config.num_attention_heads,
          'KV heads=',model.config.num_key_value_heads,flush=True)
    if args.verify_full:dump_json(out/'full_adapter_check.json',verify_full(model,tok,args))
    if args.verify_selectors:
        dump_json(out/'selector_equivalence.json',verify_selectors(args))
    if args.verify_new_selectors:
        dump_json(out/'new_selector_checks.json',verify_new_selectors(args))
    if args.text_files:
        lengths=[int(s.strip()) for s in args.lengths.split(',')]
        from types import SimpleNamespace
        variants=[]
        if args.sweep=='none':
            variants=[('main',args.m,args.gamma,args.eps,args.selection_every,args.shared,methods)]
        else:
            if args.sweep in ('gamma','all'):
                variants += [('gamma',args.m,float(g),args.eps,1,False,['aw_hqdeim','aw_hqdeim_g'])
                             for g in args.gamma_grid.split(',')]
            if args.sweep in ('epsilon','all'):
                variants += [('epsilon',args.m,args.gamma,float(e),1,False,['aw_hqdeim','aw_hqdeim_g'])
                             for e in args.eps_grid.split(',')]
            if args.sweep in ('amortization','all'):
                variants += [('amortization',args.m,args.gamma,args.eps,int(k),False,
                              ['attention_topk','weighted_norm','aw_hqdeim','aw_hqdeim_g'])
                             for k in args.k_grid.split(',')]
            if args.sweep in ('budget','all'):
                variants += [('budget',int(m),args.gamma,args.eps,1,False,
                              ['attention_topk','weighted_norm','aw_hqdeim','aw_hqdeim_g'])
                             for m in args.m_grid.split(',')]
            if args.sweep in ('headsets','all'):
                variants += [('headsets',args.m,args.gamma,args.eps,1,share,
                              ['attention_topk','weighted_norm','aw_hqdeim','aw_hqdeim_g'])
                             for share in (False,True)]
        # Avoid identical duplicate points and ensure one Full-KV reference per sample.
        seen=set(); unique=[]
        for entry in variants:
            key=entry[1:]
            key=(entry[1],entry[2],entry[3],entry[4],entry[5],tuple(entry[6]))
            if key not in seen: seen.add(key);unique.append(entry)
        variants=unique
        for sample in load_blocks(tok,args.text_files,lengths,args.max_blocks,args.skip_tokens,args.stride):
            tag=f"{sample['domain']}_T{sample['length']}_b{sample['block']}"
            refpath=str(out/(tag+'_reference_fp16.memmap')) if args.compute_kl else None
            ref,reference_time,full_kv,full_aux=reference_pass(model,args,sample['tokens'],refpath)
            full_ppl=finite(np.exp(-ref.mean()))
            print(f'{tag}: full PPL={full_ppl}; variants={len(variants)}',flush=True)
            for study,m,g,e,k,shared,run_methods in variants:
                va=SimpleNamespace(**vars(args))
                va.m=m;va.gamma=g;va.eps=e;va.selection_every=k;va.shared=shared
                full_sat=finite(np.exp(-ref[va.w+va.m:].mean())) if len(ref)>va.w+va.m else None
                for method in run_methods:
                    row,curves,evictions=evaluate(model,va,sample,method,ref,refpath)
                    row.update({'study':study,'full_ppl_all':full_ppl,'full_ppl_sat':full_sat,
                        'full_reference_seconds':finite(reference_time),
                        'full_reference_peak_kv_bytes':full_kv,
                        'physical_kv_saving_percent':finite(100*(1-row['peak_active_kv_bytes']/full_kv)) if full_kv else None})
                    append_csv(out/'metrics.csv',row)
                    runid=f"{tag}_{study}_{method}_M{m}_g{g}_eps{e}_k{k}_shared{int(shared)}"
                    if args.save_curves:dump_json(out/f'{runid}_curve.json',curves)
                    if evictions:
                        with open(out/'evictions.jsonl','a',encoding='utf-8') as diag:
                            for record in evictions:
                                record.update({'domain':sample['domain'],'length':sample['length'],
                                    'block':sample['block'],'seed':args.seed,'method':method,
                                    'study':study,'M':m,'gamma':g,'eps':e,'k':k,'shared':shared})
                                diag.write(json.dumps(record)+'\n')
                    print(f"  {study}/{method} M={m} gamma={g} eps={e} k={k} shared={shared} "
                          f"DeltaPPL_sat={row['delta_ppl_percent_sat']} "
                          f"KV_peak={row['peak_active_kv_bytes']} "
                          f"tok/s={row['tokens_per_second']:.3f}",flush=True)
            if refpath:os.unlink(refpath)
            gc.collect()
    if args.tasks_jsonl:
        with open(args.tasks_jsonl,encoding='utf-8') as f:
            for j,line in enumerate(f):
                if not line.strip():continue
                task=json.loads(line);task.setdefault('id',str(j))
                for method in methods:
                    row=generation(model,tok,args,task,method)
                    with open(out/'generation.jsonl','a',encoding='utf-8') as dst:
                        dst.write(json.dumps(row,ensure_ascii=False)+'\n')
                    print('Generation:',row['task_id'],method,row['substring_match'],flush=True)

    if args.text_files and args.sweep=='none' and (out/'metrics.csv').exists():
        analyze_metrics(out/'metrics.csv',out/'paired_analysis.json',args.analyze_baseline)
    elif args.text_files:
        analyze_sweep(out/'metrics.csv',out/'sweep_paired_analysis.json')
        print('Sweep completed: within-task descriptive comparisons saved; '
              'aggregate distinct blocks across tasks for uncertainty estimates.',flush=True)

if __name__=='__main__':main()