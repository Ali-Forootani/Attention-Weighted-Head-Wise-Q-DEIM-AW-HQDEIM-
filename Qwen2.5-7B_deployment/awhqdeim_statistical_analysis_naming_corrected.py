#!/usr/bin/env python3
"""Publication-oriented, paired statistical analysis of two Qwen KV benchmark roots.

Dependencies: numpy, pandas, scipy, matplotlib (optional for plots).
Run in project root:
 python awhqdeim_statistical_analysis.py
 python awhqdeim_statistical_analysis.py --bootstrap 5000 --plots

Experimental unit for accuracy: unique (domain, length, start_offset, token hash)
text block, NOT the three runs with different timing seeds.
The two input roots are read-only. Incomplete tasks are skipped by default.
"""
from __future__ import annotations
import argparse
import json
import logging
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

LOG = logging.getLogger('awhq_statistics')
DOMAIN_ORDER = ['novel', 'scientific', 'wikipedia', 'news', 'code']
SEED_ORDER = [12, 122, 1254]
# Different raw method identifiers may be the same implementation. Preserve them
# in raw data, but map known algorithmic duplicates to one canonical method.
ALIASES = {
    'aw_hqdeim_cpqr': 'aw_hqdeim',
    'min_leverage': 'aw_hqdeim_g',  # Gram spectral-eviction implementation
    'adakv_proxy': 'adakv',
    'manifold_proxy': 'manifoldkv',
}
NAMES = {
    'full': 'Full',
    'sliding': 'Sliding Window',
    'random': 'Random',
    'streamingllm': 'StreamingLLM',
    'h2o': 'H2O',
    'snapkv': 'SnapKV',
    'attention_topk': 'Attention Top-K',
    'weighted_norm': 'Weighted Norm',
    'qdeim_kv': 'HQ-DEIM (KV)',
    'qdeim_key': 'HQ-DEIM (Key)',
    'aw_hqdeim': 'AW-HQDEIM',
    'aw_hqdeim_g': r'AW-HQDEIM$_{G}$',
    'adaptive_aw_hqdeim': 'Adaptive AW-HQDEIM',
    'leverage_score': 'Leverage Score',
    'manifoldkv': 'ManifoldKV',
    'windowed_manifoldkv': 'Windowed ManifoldKV',
    'adakv': 'Ada-KV',
    'curdkv': 'CurDKV',
    'keydiff': 'KeyDiff',
}
ORDER = ['full','sliding','random','streamingllm','h2o','snapkv',
         'attention_topk','weighted_norm','qdeim_kv','qdeim_key',
         'aw_hqdeim','aw_hqdeim_g','adaptive_aw_hqdeim',
         'leverage_score','manifoldkv','windowed_manifoldkv','adakv',
         'curdkv','keydiff']
# Metrics are all lower-is-better except throughput.
METRICS = {
    'mean_nll_sat': ('Post-saturation NLL', 'min'),
    'delta_ppl_percent_sat': ('Post-saturation ΔPPL (%)', 'min'),
    'ppl_sat': ('Post-saturation PPL', 'min'),
    'mean_nll_all': ('Full-sequence NLL', 'min'),
    'elapsed_seconds': ('Elapsed time (s)', 'min'),
    'tokens_per_second': ('Tokens/s', 'max'),
    'selection_seconds': ('Selection time (s)', 'min'),
    'svd_seconds': ('SVD time (s)', 'min'),
    'qr_seconds': ('CPQR time (s)', 'min'),
    'eigh_seconds': ('Eigendecomposition time (s)', 'min'),
    'peak_active_kv_bytes': ('Peak active KV (bytes)', 'min'),
    'peak_aux_bytes': ('Peak auxiliary memory (bytes)', 'min'),
    'peak_process_rss_bytes': ('Peak process RSS (bytes)', 'min'),
    'selection_time_fraction': ('Selection time fraction', 'min'),
    'kl_sat': ('Post-saturation KL', 'min'),
}
TIMING = {'elapsed_seconds','tokens_per_second','selection_seconds',
          'svd_seconds','qr_seconds','eigh_seconds','scoring_seconds',
          'selector_policy_seconds_inclusive','compaction_seconds',
          'allocation_seconds','diagnostics_seconds','model_and_other_seconds',
          'selection_time_fraction','peak_process_rss_bytes'}
KEY = ['domain', 'length', 'start_offset']


def arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--dir1', default='results_unified_manifold_adakv')
    p.add_argument('--dir2', default='results_awhqdeim_E1_E4')
    p.add_argument('--output', default='statistical_analysis')
    p.add_argument('--bootstrap', type=int, default=3000)
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=20261112)
    p.add_argument('--plots', action='store_true')
    p.add_argument('--require-complete', action='store_true', help='Fail if any task directory incomplete')
    p.add_argument('--strict-duplicates', action='store_true', help='Fail on conflicting same-method duplicate measurements')
    return p


def safe_float(col):
    return pd.to_numeric(col, errors='coerce')


def read_root(root, label, require_complete):
    if not root.is_dir():
        raise FileNotFoundError(f'Input results directory not found: {root}')
    task_dirs = sorted(p for p in root.glob('task_*') if p.is_dir())
    rows = []
    incomplete = []
    # Prefer individual task outputs. Aggregates are an alternative, not an additional source.
    if task_dirs:
        for task in task_dirs:
            path = task / 'metrics.csv'
            if not path.is_file() or not (task / 'completed.txt').is_file():
                incomplete.append(task.name)
                continue
            try:
                dat = pd.read_csv(path, low_memory=False)
            except Exception as exc:
                incomplete.append(f'{task.name}: {exc}')
                continue
            if dat.empty or not {'method','domain','length','seed'}.issubset(dat):
                incomplete.append(f'{task.name}: invalid/empty CSV')
                continue
            # Task offset is explicitly passed in shell. Earlier Python scripts can
            # write local block=0 for every task, so never use CSV block alone.
            task_id = int(task.name.split('_')[-1])
            expected_block = task_id % 10
            exp_offset = expected_block * int(dat['length'].iloc[0])
            if 'start_offset' in dat:
                offsets = safe_float(dat['start_offset'])
                if offsets.notna().any() and (offsets.dropna() != exp_offset).any():
                    raise ValueError(f'Incorrect offset in {path} (expected {exp_offset})')
            else:
                dat['start_offset'] = exp_offset
            dat['start_offset'] = exp_offset
            dat['task_id'] = task_id
            dat['source_dir'] = label
            rows.append(dat)
    else:
        for fn in ('metrics_all_seeds.csv', 'metrics_distinct_blocks.csv'):
            path = root / fn
            if path.is_file():
                dat = pd.read_csv(path, low_memory=False)
                dat['source_dir'] = label
                rows.append(dat)
                LOG.warning('%s: individual tasks not found, using %s', label, fn)
                break
    if incomplete:
        LOG.warning('%s: skipping %d incomplete tasks (first ten: %s)', label,
                    len(incomplete), incomplete[:10])
        if require_complete:
            raise RuntimeError(f'{label}: incomplete task directories: {incomplete[:20]}')
    if not rows:
        raise ValueError(f'No completed benchmark data in {root}')
    df = pd.concat(rows, ignore_index=True, sort=False)
    LOG.info('%s: %d rows, %d tasks', label, len(df), df.get('task_id',pd.Series(dtype=int)).nunique())
    return df, incomplete


def canonicalise(raw, strict_duplicates):
    df = raw.copy()
    for c in ('domain','method'):
        if c not in df:
            raise ValueError(f'Input lacks mandatory column: {c}')
        df[c] = df[c].astype(str).str.strip().str.lower()
    for c in ['length','start_offset','seed','W','M']:
        if c in df:
            df[c] = safe_float(df[c])
    if 'start_offset' not in df or df['start_offset'].isna().any():
        raise ValueError('Cannot recover true nonoverlapping start_offset for all observations')
    if df['length'].isna().any() or df['seed'].isna().any():
        raise ValueError('length/seed missing in benchmark CSV')
    df['length'] = df['length'].astype(int)
    df['start_offset'] = df['start_offset'].astype(int)
    df['seed'] = df['seed'].astype(int)
    df['raw_method'] = df['method']
    # IMPORTANT: the two source campaigns used different method identifiers.
    # In the original unified benchmark, aw_hqdeim denotes Gram eviction,
    # while aw_hqdeim_cpqr denotes the original SVD+CPQR algorithm.
    # In the newer E1-E4 benchmark, aw_hqdeim denotes SVD+CPQR and
    # aw_hqdeim_g denotes Gram eviction. min_leverage is Gram in both.
    # Canonical names are based on the ACTUAL implementation, not the label.
    old_unified = df['source_dir'].eq('unified')
    old_gram = old_unified & df['raw_method'].eq('aw_hqdeim')
    df['method'] = df['method'].replace(ALIASES)
    df.loc[old_gram, 'method'] = 'aw_hqdeim_g'
    df['Method'] = df['method'].map(NAMES).fillna(df['method'])
    for c in set(METRICS) | TIMING | {'eval_positions','saturated_positions','full_ppl_sat','full_ppl_all'}:
        if c in df:
            df[c] = safe_float(df[c])
    if 'token_ids_sha256' in df:
        # Reject pairings when both known hashes disagree, rather than averaging
        # results from unrelated evaluation texts with coinciding offsets.
        hashes = df.groupby(KEY)['token_ids_sha256'].agg(
            lambda s: set(str(x) for x in s.dropna() if str(x).strip()))
        bad = hashes[hashes.map(len) > 1]
        if len(bad):
            raise ValueError(f'Cross-run token hash mismatch for {len(bad)} blocks: {bad.index[:5].tolist()}')
    for c in ('model','dtype','W','M'):
        if c in df:
            counts = df.groupby(KEY)[c].nunique(dropna=True)
            if (counts > 1).any():
                raise ValueError(f'Conflicting {c} for same paired block; do not mix protocols')
    # Raw aliases may be separately executed with different RNG trajectories;
    # do not silently select the favorable result. Report conflicts explicitly.
    dkey = KEY + ['seed','method']
    dup = df.duplicated(dkey, keep=False)
    collisions = []
    if dup.any():
        for k, group in df.loc[dup].groupby(dkey, dropna=False):
            if len(group) <= 1:
                continue
            critical = ['mean_nll_sat','delta_ppl_percent_sat','elapsed_seconds']
            differences = {}
            for col in critical:
                if col in group:
                    v = group[col].dropna().to_numpy(dtype=float)
                    if len(v)>1 and not np.allclose(v, v[0], rtol=1e-6, atol=1e-8):
                        differences[col] = [float(v.min()), float(v.max())]
            collisions.append({'key':str(k),'sources':group['source_dir'].tolist(),
                               'raw_methods':group['raw_method'].tolist(),
                               'differences':differences})
        if strict_duplicates and any(x['differences'] for x in collisions):
            raise ValueError('Conflicting duplicate results; inspect duplicate_audit.json')
        # Preference is canonical raw identifier first, then unified campaign;
        # selection does not depend on performance.
        df['_canonical_name'] = (df['raw_method']==df['method']).astype(int)
        df['_root_preference'] = (df['source_dir']=='unified').astype(int)
        df = df.sort_values(['_canonical_name','_root_preference'], ascending=False,
                            kind='stable').drop_duplicates(dkey, keep='first')
        df = df.drop(columns=['_canonical_name','_root_preference'])
    return df.reset_index(drop=True), collisions


def collapse_seeds(df):
    """One accuracy row per text block; median timing over seeds.

    Prefer seed 12 for deterministic accuracy (as specified by the submitted
    SLURM aggregate commands). Other seeds can change randomized selectors;
    we additionally export seed-sensitivity results separately.
    """
    units=[]
    for _, g in df.groupby(KEY+['method'], sort=False):
        g = g.sort_values('seed')
        row = g.loc[g['seed'].eq(12)].iloc[0].copy() if (g['seed']==12).any() else g.iloc[0].copy()
        row['n_seeds_available'] = int(g['seed'].nunique())
        row['seeds_available'] = ','.join(map(str,sorted(g['seed'].unique())))
        row['accuracy_seed'] = int(row['seed'])
        for col in TIMING:
            if col in g:
                vals = safe_float(g[col]).dropna()
                if len(vals):
                    row[col] = float(vals.median())
        units.append(row)
    return pd.DataFrame(units).reset_index(drop=True)


def paired_arrays(df, metric, base, contender):
    a = df.loc[df.method==base, KEY+[metric]].rename(columns={metric:'baseline'})
    b = df.loc[df.method==contender, KEY+[metric]].rename(columns={metric:'candidate'})
    pair = a.merge(b, on=KEY, how='inner', validate='one_to_one')
    pair = pair.replace([np.inf,-np.inf],np.nan).dropna(subset=['baseline','candidate'])
    return pair


def holm(pvals):
    result=np.full(len(pvals),np.nan)
    valid=[i for i,x in enumerate(pvals) if np.isfinite(x)]
    order=sorted(valid,key=lambda i:pvals[i]); highest=0.0
    for rank, idx in enumerate(order):
        highest=max(highest,min(1.0,(len(order)-rank)*pvals[idx]))
        result[idx]=highest
    return result


def bootstrap_stratified(pair, values, rng, nboot):
    """Stratified block bootstrap: resample independent blocks within domain×length.
    Returns percentile CI for the mean paired difference. No cross-seed pseudoreplication.
    """
    if not len(values): return (np.nan,np.nan)
    strata=[np.flatnonzero(np.asarray(pair['domain'].astype(str)+'|'+pair['length'].astype(str))==s)
            for s in (pair['domain'].astype(str)+'|'+pair['length'].astype(str)).unique()]
    out=np.empty(nboot,dtype=float)
    for i in range(nboot):
        samples=np.concatenate([rng.choice(idx,size=len(idx),replace=True) for idx in strata])
        out[i]=values[samples].mean()
    return tuple(np.percentile(out,[2.5,97.5]))


def compare(df, metric, direction, base, contender, rng, nboot):
    pair=paired_arrays(df,metric,base,contender)
    if len(pair)<2: return None
    x=pair['baseline'].to_numpy(float); y=pair['candidate'].to_numpy(float)
    # Positive improvement: baseline error minus candidate error for minimizing.
    improved=(x-y) if direction=='min' else (y-x)
    nonzero=improved[~np.isclose(improved,0,atol=1e-12)]
    if len(nonzero):
        try: p=float(stats.wilcoxon(nonzero,alternative='two-sided',zero_method='wilcox').pvalue)
        except ValueError: p=np.nan
    else: p=1.0
    lo,hi=bootstrap_stratified(pair,improved,rng,nboot)
    denom=x[np.abs(x)>1e-12]
    relative=(100*np.mean(improved)/np.mean(x)) if abs(np.mean(x))>1e-12 else np.nan
    return {'metric':metric,'baseline':NAMES.get(base,base),
            'comparison':NAMES.get(contender,contender),'n_paired_blocks':len(pair),
            'mean_baseline':float(x.mean()),'mean_comparison':float(y.mean()),
            'mean_improvement':float(improved.mean()),
            'median_improvement':float(np.median(improved)),
            'relative_mean_improvement_percent':float(relative),
            'improvement_ci_low':float(lo),'improvement_ci_high':float(hi),
            'win_fraction':float(np.mean(improved>1e-12)),
            'tie_fraction':float(np.mean(np.abs(improved)<=1e-12)),
            'wilcoxon_p':p}


def csv(df, path):
    df.to_csv(path,index=False,float_format='%.10g')


def summaries(df):
    available=[m for m in ORDER if m in set(df.method)]
    metrics=[m for m in METRICS if m in df and df[m].notna().any()]
    result=[]
    for metric in metrics:
        for dims in [[],['domain'],['length'],['domain','length']]:
            group=dims+['method','Method']
            for keys,g in df.groupby(group, dropna=False):
                vals=g[metric].replace([np.inf,-np.inf],np.nan).dropna().to_numpy(float)
                if not len(vals): continue
                record=dict(zip(group,keys if isinstance(keys,tuple) else (keys,)))
                record.update(metric=metric,scope='overall' if not dims else '+'.join(dims),
                              n_blocks=len(vals),mean=float(np.mean(vals)),
                              sd=float(np.std(vals,ddof=1)) if len(vals)>1 else np.nan,
                              median=float(np.median(vals)),
                              q25=float(np.quantile(vals,.25)),q75=float(np.quantile(vals,.75)),
                              minimum=float(np.min(vals)),maximum=float(np.max(vals)))
                result.append(record)
    return pd.DataFrame(result),metrics


def publication_tables(summary, out):
    for scope in ['overall','domain','length','domain+length']:
        ss=summary[summary.scope.eq(scope)]
        if ss.empty: continue
        for metric in ['mean_nll_sat','delta_ppl_percent_sat','ppl_sat',
                       'elapsed_seconds','peak_active_kv_bytes','selection_seconds']:
            s=ss[ss.metric.eq(metric)].copy()
            if s.empty: continue
            cols=['Method','n_blocks','mean','sd','median']
            if scope!='overall': cols=([x for x in ['domain','length'] if x in s and s[x].notna().any()]+cols)
            s=s.sort_values('method',key=lambda x:x.map({k:i for i,k in enumerate(ORDER)}))
            label=re.sub(r'[^a-z0-9]+','_',scope.lower())
            filename=out/f'table_{label}_{metric}.csv'
            csv(s[cols],filename)
            # Caption and escapes handled by pandas; no raw LaTeX interpolation.
            try:
                latex=s[cols].to_latex(index=False,float_format='%.3f',escape=False,
                                       caption=f'{METRICS[metric][0]} ({scope}); mean and sample SD over text blocks.',
                                       label=f'tab:{label}_{metric}')
                filename.with_suffix('.tex').write_text(latex,encoding='utf-8')
            except Exception as e:
                LOG.warning('Could not write LaTeX table %s: %s', filename, e)


def draw_plots(df,out):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        LOG.warning('matplotlib not available: skipping figures')
        return
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    for metric in ['mean_nll_sat','delta_ppl_percent_sat','elapsed_seconds','selection_seconds']:
        if metric not in df:continue
        x=df.groupby('method')[metric].median().reindex(ORDER).dropna()
        if x.empty:continue
        fig,ax=plt.subplots(figsize=(11,max(4,.37*len(x))))
        ax.barh(range(len(x)),x.to_numpy())
        ax.set_yticks(range(len(x)),[NAMES.get(k,k) for k in x.index])
        ax.invert_yaxis();ax.set_xlabel(METRICS[metric][0])
        ax.set_title('Median across distinct text blocks (descriptive)')
        fig.tight_layout();fig.savefig(figdir/f'{metric}.pdf',bbox_inches='tight')
        fig.savefig(figdir/f'{metric}.png',dpi=200,bbox_inches='tight')
        plt.close(fig)


def main():
    args=arg_parser().parse_args()
    if args.bootstrap<100: raise ValueError('--bootstrap must be >=100')
    out=(args.root/args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(levelname)s: %(message)s')
    rawframes=[];incomplete={}
    for dirname,label in ((args.dir1,'unified'),(args.dir2,'e1e4')):
        d, bad=read_root((args.root/dirname).resolve(),label,args.require_complete)
        rawframes.append(d); incomplete[label]=bad
    raw=pd.concat(rawframes,ignore_index=True,sort=False)
    csv(raw,out/'all_raw_measurements.csv')
    df,dups=canonicalise(raw,args.strict_duplicates)
    LOG.info('Canonical AW-HQDEIM IDs by source and raw implementation:\n%s',
             df[df['raw_method'].str.contains('aw_hqdeim|min_leverage', na=False)]
             .groupby(['source_dir','raw_method','method']).size().to_string())
    (out/'duplicate_audit.json').write_text(json.dumps(dups,indent=2),encoding='utf-8')
    csv(df,out/'merged_seed_measurements.csv')
    units=collapse_seeds(df)
    csv(units,out/'merged_distinct_blocks.csv')
    # Detect incomplete coverage, including missing methods at specific blocks.
    coverage=units.pivot_table(index=KEY,columns='method',values='seed',aggfunc='count',fill_value=0)
    coverage=coverage.reindex(columns=[m for m in ORDER if m in coverage],fill_value=0)
    coverage.to_csv(out/'method_coverage_by_block.csv')
    coverage_summary=units.groupby(['method','Method']).agg(
        n_distinct_blocks=('seed','size'),n_domains=('domain','nunique'),
        n_lengths=('length','nunique'),median_seeds_per_block=('n_seeds_available','median')
    ).reset_index().sort_values('n_distinct_blocks',ascending=False)
    csv(coverage_summary,out/'method_coverage_summary.csv')
    ss,metrics=summaries(units)
    csv(ss,out/'descriptive_statistics.csv')
    publication_tables(ss,out)
    rng=np.random.default_rng(args.seed)
    tests=[]
    # AW-HQDEIM compared against all competitors; Full is a useful reference
    # but not a fair compression competitor for timing/memory claims.
    methods=sorted(units.method.unique(),key=lambda m: ORDER.index(m) if m in ORDER else 999)
    if 'aw_hqdeim' not in methods: raise ValueError('AW-HQDEIM missing: cannot run primary paired tests')
    for metric in metrics:
        direction=METRICS[metric][1]
        for comparator in methods:
            # Gram-vs-original is a separate preplanned contrast, not part
            # of the primary family of competitor-vs-AW-HQDEIM tests.
            if comparator in ('aw_hqdeim', 'aw_hqdeim_g'):
                continue
            row=compare(units,metric,direction,comparator,'aw_hqdeim',rng,args.bootstrap)
            if row is not None:
                row['contrast_family']='primary'
                tests.append(row)
        if 'aw_hqdeim_g' in methods:
            row=compare(units,metric,direction,'aw_hqdeim','aw_hqdeim_g',rng,args.bootstrap)
            if row is not None:
                row['contrast_family']='Gram versus original'
                tests.append(row)
    testdf=pd.DataFrame(tests)
    if not testdf.empty:
        # Defensive normalization for future comparison families.
        if 'contrast_family' not in testdf.columns:
            testdf['contrast_family']='primary'
        else:
            testdf['contrast_family']=testdf['contrast_family'].fillna('primary')
        # Per outcome family Holm multiplicity control across ALL primary AW-HQDEIM
        # comparisons. Gram-versus-original is a separate preplanned contrast.
        testdf['holm_adjusted_p']=np.nan
        for (met,family), idx in testdf.groupby(['metric','contrast_family']).groups.items():
            testdf.loc[idx,'holm_adjusted_p']=holm(testdf.loc[idx,'wilcoxon_p'].to_numpy(float))
        testdf['significant_holm']=testdf['holm_adjusted_p']<args.alpha
        csv(testdf,out/'paired_wilcoxon_holm_bootstrap.csv')
    # Seed sensitivity: descriptive only; same texts across seeds not new blocks.
    sens=[]
    for keys,g in df.groupby(KEY+['method']):
        if g.seed.nunique()<2:continue
        for met in ['mean_nll_sat','delta_ppl_percent_sat','elapsed_seconds']:
            if met not in g:continue
            v=g[met].dropna().to_numpy(float)
            if len(v)<2:continue
            rec=dict(zip(KEY+['method'],keys));rec.update(metric=met,n_seeds=len(v),
                min=float(v.min()),max=float(v.max()),sd=float(v.std(ddof=1)))
            sens.append(rec)
    csv(pd.DataFrame(sens),out/'seed_sensitivity.csv')
    if args.plots:draw_plots(units,out)
    present=set(methods)
    report={
        'input_directories':[str((args.root/d).resolve()) for d in (args.dir1,args.dir2)],
        'raw_row_count':int(len(raw)),'deduplicated_seed_rows':int(len(df)),
        'distinct_block_method_rows':int(len(units)),
        'unique_text_blocks':int(units[KEY].drop_duplicates().shape[0]),
        'n_raw_method_ids':int(raw.method.nunique()),
        'n_canonical_algorithms':int(len(present)),
        'available_algorithms':[NAMES.get(k,k) for k in methods],
        'missing_aw_hqdeim_g':'aw_hqdeim_g' not in present,
        'incomplete_tasks':incomplete,'duplicates':int(len(dups)),
        'duplicate_conflicts':int(sum(bool(x['differences']) for x in dups)),
        'bootstrap_replicates':args.bootstrap,'alpha':args.alpha,
        'statistical_unit':'unique domain-length-start_offset text block',
        'accuracy_seed_policy':'seed 12 if present, otherwise smallest available',
        'timing_seed_policy':'median of available repeated runs',
        'caveats':[
            'Confidence intervals are stratified block bootstrap, not seed bootstrap.',
            'Wilcoxon p-values use paired text blocks; domains/lengths may induce dependence.',
            'No claims of hardware-serving speedup from CPU eager-decoder timings.',
            'Post-saturation NLL is preferable for cross-block averaging; pooled PPL is nonlinear.',
            'Method implementations are streaming adaptations, not necessarily official baselines.',
            'Cross-campaign absolute timing may be confounded by node load or run order.',
            'Method aliases are deduplicated and all duplicate decisions are audited.',
        ]}
    (out/'analysis_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# AW-HQDEIM statistical analysis','',
           f"- Distinct text blocks: **{report['unique_text_blocks']}**",
           f"- Canonical methods present: **{len(present)}**",
           f"- Missing AW-HQDEIM_G: **{report['missing_aw_hqdeim_g']}**",
           f"- Conflicting duplicate measurements: **{report['duplicate_conflicts']}**",
           '- Primary statistical unit: independent nonoverlapping text block.',
           '- Accuracy: representative seed 12; timing: median across runs.',
           '- Paired two-sided Wilcoxon signed-rank tests + Holm correction.',
           '- Stratified block-bootstrap 95% confidence intervals for mean paired improvement.',
           '', '## Present methods', '',
           *[f'- {NAMES.get(m,m)} (`{m}`)' for m in methods],
           '', '## Caveats', '',
           *[f'- {v}' for v in report['caveats']]]
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Analysis saved to: {out}')
    print(f"{report['unique_text_blocks']} distinct blocks; {len(present)} canonical algorithms; {len(testdf)} paired comparisons")
    if report['missing_aw_hqdeim_g']:
        print('WARNING: AW-HQDEIM_G was NOT found; verify the submitted E1-E4 METHODS list.')
    if report['duplicate_conflicts']:
        print('WARNING: conflicting duplicate alias results; inspect duplicate_audit.json.')

if __name__=='__main__':
    main()
