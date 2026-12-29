"""Statistical analysis fixed in the protocol, from the summary tables built
from the frozen results (results/summary/*.csv).

    python analysis/analyze.py <summary dir> <output dir>

Unit: the dataset. For each method, ensemble and dataset the outer-fold values
are averaged over the folds where the method finished (EXCLUDE below). RF and GBM separately.
Two-sided Wilcoxon signed-rank tests, Holm at 0.05 within each family.
Families: 1 RCProb vs RC+ (12 outcomes); 2 all methods (Friedman, then RCProb
vs each, Holm across the comparisons of each outcome; 7 methods on the binary
datasets, 6 without SIRUS on all); 3 RCProb raw vs calibrated arms (4
probability outcomes); 4 ablation (52 contrasts)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

SUM, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
KEY = ['dataset', 'ens', 'rep', 'fold']
PROB = ['log_loss', 'brier', 'conf_ece', 'cw_ece']
STRUCT = ['rules', 'total_ant', 'distinct_ant', 'cond_per_rule', 'uniq']
OUTCOMES = PROB + ['macro_f1', 'fidelity'] + STRUCT + ['fit_time']
LOWER_BETTER = set(PROB + ['rules', 'total_ant', 'distinct_ant', 'cond_per_rule', 'fit_time'])

m = pd.read_csv(SUM / 'metrics_long.csv.gz')
fits = pd.read_csv(SUM / 'final_fits.csv')
binary = set(pd.read_csv(SUM / 'job_summary.csv').query("group == 'sirus'").dataset)


def block(group, label, blk, metrics=None):
    d = m[(m.group == group) & (m.label == label) & (m.block == blk)]
    if metrics:
        d = d[d.metric.isin(metrics)]
    return d.pivot_table(index=KEY, columns='metric', values='value').reset_index()


def fit_time(group, step):
    d = fits[(fits.group == group) & (fits.step == step) & (fits.status == 'done')]
    return d.rename(columns={'wall': 'fit_time'})[KEY + ['fit_time']]


def arm(group, label, pkind, struct_label=None, time_step=None, cls_block='class', struct_group=None):
    p = block(group, label, pkind, PROB)
    c = block(group, label, cls_block, ['macro_f1', 'fidelity'])
    s = block(struct_group or group, struct_label or label, 'structure', STRUCT)
    out = p.merge(c, on=KEY, how='outer').merge(s, on=KEY, how='left')
    if time_step:
        out = out.merge(fit_time(struct_group or group, time_step), on=KEY, how='left')
    return out


def sirus():
    rows = []
    for e in ('RF', 'GBM'):
        p = block('sirus', 'sirus_full', 'proba', PROB)
        c = block('sirus', 'sirus_full', f'class_vs_{e}', ['macro_f1', 'fidelity'])
        s = block('sirus', 'sirus_full', 'structure', STRUCT)
        d = p.merge(c, on=KEY).merge(s, on=KEY).merge(fit_time('sirus', 'final/full'), on=KEY)
        d['ens'] = e
        rows.append(d)
    return pd.concat(rows)


ARMS = {
    'RC+': arm('rc_raw', 'exact', 'ensemble', time_step='final/exact'),
    'RCProb': arm('rc_raw', 'hybrid', 'mixture', time_step='final/hybrid'),
    'DT': arm('dt', 'dt_full', 'proba', time_step='final/full'),
    'inTrees': arm('intrees', 'intrees_full', 'fired', time_step='final/full'),
    'DefragTrees': arm('defrag', 'defrag_full', 'fired', time_step='final/full'),
    'SIRUS': sirus(),
    'VA extractor': arm('va_extractor', 'va_extractor_two_thirds+venn_abers', 'proba',
                        struct_label='va_extractor_two_thirds', time_step='final/two_thirds'),
    # calibrated RC arms (family 3)
    'RC+ + TS': arm('rc_cal', 'exact+temperature', 'proba', struct_label='exact'),
    'RC+ + VA': arm('rc_cal', 'exact+venn_abers', 'proba', struct_label='exact'),
    'RCProb + TS': arm('rc_cal', 'hybrid+temperature', 'proba', struct_label='hybrid'),
    'RCProb + VA': arm('rc_cal', 'hybrid+venn_abers', 'proba', struct_label='hybrid'),
}
# ablation cells: search arm x probability kind (structure and time per search arm)
for s_arm in ('exact', 'merge_only', 'gen_only', 'hybrid'):
    for kind in ('ensemble', 'empirical', 'mixture'):
        ARMS[f'{s_arm}|{kind}'] = arm('rc_raw', s_arm, kind, time_step=f'final/{s_arm}')
ARMS['DT']['fidelity'] = np.nan          # not defined for DT (protocol)

fold = pd.concat([d.assign(method=k) for k, d in ARMS.items()], ignore_index=True)
# Decision 2026-11-06 (Josue): methods that did not finish in some folds are
# kept, and their dataset value is the mean over the folds that finished
# (only DefragTrees on MiniBooNE: RF 6 of 15 folds, GBM 13 of 15). The
# alternative, dropping DefragTrees on MiniBooNE, was considered and not used.
EXCLUDE = set()
fold = fold[~fold.apply(lambda r: (r.method, r.dataset) in EXCLUDE, axis=1)]
fold.to_csv(OUT / 'fold_level.csv.gz', index=False)
ds = fold.groupby(['method', 'ens', 'dataset'])[OUTCOMES].mean().reset_index()
nf = fold.groupby(['method', 'ens', 'dataset']).size().rename('n_folds').reset_index()
ds = ds.merge(nf, on=['method', 'ens', 'dataset'])
ds.to_csv(OUT / 'dataset_level.csv', index=False)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def pair(a, b, outcome, ens, datasets=None):
    x = ds[(ds.method == a) & (ds.ens == ens)].set_index('dataset')[outcome]
    y = ds[(ds.method == b) & (ds.ens == ens)].set_index('dataset')[outcome]
    j = pd.concat([x, y], axis=1, keys=['a', 'b']).dropna()
    if datasets is not None:
        j = j[j.index.isin(datasets)]
    if len(j) < 5 or (j.a - j.b).abs().sum() == 0:
        return dict(n=len(j), p=np.nan)
    p = wilcoxon(j.a, j.b, zero_method='wilcox').pvalue
    rel = ((j.a - j.b) / j.b.abs().replace(0, np.nan)).median()
    better = (j.a < j.b) if outcome in LOWER_BETTER else (j.a > j.b)
    worse = (j.a > j.b) if outcome in LOWER_BETTER else (j.a < j.b)
    return dict(n=len(j), med_a=j.a.median(), med_b=j.b.median(), med_rel_change=rel,
                a_better=int(better.sum()), b_better=int(worse.sum()), p=p)


def family(rows, name):
    df = pd.DataFrame(rows)
    for ens in ('RF', 'GBM'):
        sel = (df.ens == ens) & df.p.notna()
        df.loc[sel, 'p_holm'] = holm(df.loc[sel, 'p'])
    df['significant'] = df.p_holm < 0.05
    df.to_csv(OUT / f'{name}.csv', index=False)
    return df


# family 1
rows = [dict(ens=e, outcome=o, a='RCProb', b='RC+', **pair('RCProb', 'RC+', o, e))
        for e in ('RF', 'GBM') for o in OUTCOMES]
f1 = family(rows, 'family1_rcprob_vs_rcplus')

# family 2: Friedman + Wilcoxon RCProb vs each, Holm within outcome
MAIN = ['RCProb', 'RC+', 'DT', 'inTrees', 'DefragTrees', 'SIRUS', 'VA extractor']
rows = []
for setting, methods, dsets in (('binary_7', MAIN, binary), ('all_6', [x for x in MAIN if x != 'SIRUS'], None)):
    for e in ('RF', 'GBM'):
        for o in OUTCOMES:
            meth = [x for x in methods if not (o == 'fidelity' and x == 'DT')]
            t = ds[(ds.ens == e) & ds.method.isin(meth)].pivot(index='dataset', columns='method', values=o)[meth]
            if dsets is not None:
                t = t[t.index.isin(dsets)]
            t = t.dropna()
            fr = friedmanchisquare(*[t[c] for c in meth]).pvalue if len(t) >= 5 else np.nan
            ranks = t.rank(axis=1, ascending=o in LOWER_BETTER).mean()
            sub = []
            for other in meth[1:]:
                r = pair('RCProb', other, o, e, t.index)
                sub.append(dict(setting=setting, ens=e, outcome=o, a='RCProb', b=other,
                                friedman_p=fr, n_complete=len(t), mean_rank_a=ranks['RCProb'],
                                mean_rank_b=ranks[other], **r))
            ps = [s['p'] for s in sub]
            adj = holm([p if np.isfinite(p) else 1 for p in ps])
            for s, a in zip(sub, adj):
                s['p_holm'] = a
                s['significant'] = (a < 0.05) and (fr < 0.05)
            rows += sub
pd.DataFrame(rows).to_csv(OUT / 'family2_all_methods.csv', index=False)

# family 3
CAL = ['RC+ + TS', 'RC+ + VA', 'VA extractor', 'RCProb + TS', 'RCProb + VA']
rows = [dict(ens=e, outcome=o, a='RCProb', b=c, **pair('RCProb', c, o, e))
        for e in ('RF', 'GBM') for c in CAL for o in PROB]
family(rows, 'family3_calibration')

# family 4: ablation
rows = []
for e in ('RF', 'GBM'):
    for s_arm in ('exact', 'hybrid'):
        for other in ('ensemble', 'empirical'):
            for o in PROB:
                rows.append(dict(ens=e, outcome=o, a=f'{s_arm}|mixture', b=f'{s_arm}|{other}',
                                 **pair(f'{s_arm}|mixture', f'{s_arm}|{other}', o, e)))
    for s_arm in ('merge_only', 'gen_only', 'hybrid'):
        for o in OUTCOMES:
            rows.append(dict(ens=e, outcome=o, a=f'{s_arm}|mixture', b='exact|mixture',
                             **pair(f'{s_arm}|mixture', 'exact|mixture', o, e)))
family(rows, 'family4_ablation')
print('done', len(ds))
