"""LaTeX tables and the numbers file for the manuscript, generated from the
analysis outputs (analysis/analyze.py) and the summary tables.

    python analysis/make_tables.py <summary dir> <analysis dir> <output dir>

Writes <output dir>/numbers.tex (one macro per value quoted in the prose) and
<output dir>/tab_*.tex. Values: means over datasets of the dataset-level means
(the 15 outer folds averaged first); median paired relative change and
Holm-adjusted p from the family files."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUM, ANA, OUT = map(Path, sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
ds = pd.read_csv(ANA / 'dataset_level.csv')
f1 = pd.read_csv(ANA / 'family1_rcprob_vs_rcplus.csv')
f2 = pd.read_csv(ANA / 'family2_all_methods.csv')
f3 = pd.read_csv(ANA / 'family3_calibration.csv')
f4 = pd.read_csv(ANA / 'family4_ablation.csv')

LABEL = {'log_loss': r'Log-loss $\downarrow$', 'brier': r'Brier score $\downarrow$',
         'conf_ece': r'Confidence-ECE $\downarrow$', 'cw_ece': r'Classwise-ECE $\downarrow$',
         'macro_f1': r'Macro-F1 $\uparrow$', 'fidelity': r'Fidelity $\uparrow$',
         'rules': r'Rules $\downarrow$', 'total_ant': r'Total antecedents $\downarrow$',
         'distinct_ant': r'Distinct antecedents $\downarrow$',
         'cond_per_rule': r'Conditions/rule $\downarrow$', 'uniq': r'uniq $\uparrow$',
         'fit_time': r'Fit time (s) $\downarrow$'}
OUTCOMES = list(LABEL)
PROB = ['log_loss', 'brier', 'conf_ece', 'cw_ece']
LOWER = set(PROB + ['rules', 'total_ant', 'distinct_ant', 'cond_per_rule', 'fit_time'])


def fmt(o, v):
    if pd.isna(v):
        return '--'
    if o in PROB or o in ('macro_f1', 'fidelity'):
        return f'{v:.4f}'
    if o == 'uniq':
        return f'{v:.3f}'
    return f'{v:.2f}'


def best_flags(o, values):
    """True for the best value(s) of a row at the displayed precision;
    lower is better unless the outcome is higher-is-better."""
    shown = [float(fmt(o, v)) if not pd.isna(v) else None for v in values]
    ok = [x for x in shown if x is not None]
    if len(ok) < 2:
        return [False] * len(values)
    b = min(ok) if o in LOWER else max(ok)
    return [x is not None and x == b for x in shown]


def bf(text, flag):
    return r'\textbf{%s}' % text if flag else text


def fp(p):
    if pd.isna(p):
        return '--'
    return r'$<0.0001$' if p < 1e-4 else f'{p:.4f}'


def mean(method, ens, o, datasets=None):
    d = ds[(ds.method == method) & (ds.ens == ens)]
    if datasets is not None:
        d = d[d.dataset.isin(datasets)]
    return d[o].mean()


def centre(method, ens, o, datasets=None):
    """Value shown in the summary tables: the mean over datasets, except for
    the fit time, which is very skewed across datasets and is shown as the
    median (decision of 2026-12-29)."""
    d = ds[(ds.method == method) & (ds.ens == ens)]
    if datasets is not None:
        d = d[d.dataset.isin(datasets)]
    return d[o].median() if o == 'fit_time' else d[o].mean()


FIT = {'tab_methods_all_6.tex', 'tab_methods_binary_7.tex', 'tab_calibration.tex',
       'tab_ablation_grid.tex', 'tab_ablation_search.tex', 'tab_search_cost.tex',
       'tab_primary.tex'}


def write(name, text):
    """Tables wider than the text block of the journal template are scaled
    down to the text width; narrower ones keep their size."""
    if name in FIT:
        text = text.replace('\\begin{tabular}', '\\resizebox{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}{!}{%\n\\begin{tabular}', 1)
        text = text.replace('\\end{tabular}', '\\end{tabular}}', 1)
    (OUT / name).write_text(text)


# ---- numbers.tex ----
macros = []


def num(name, value):
    macros.append(rf'\newcommand{{\{name}}}{{{value}}}')


def cname(s):
    return ''.join(ch for ch in s.title() if ch.isalpha())


CALNAME = {'RC+ + TS': 'RcplusTs', 'RC+ + VA': 'RcplusVa', 'VA extractor': 'VaExtractor',
           'RCProb + TS': 'RcprobTs', 'RCProb + VA': 'RcprobVa'}
summ = pd.read_csv(SUM / 'job_summary.csv')
fits = pd.read_csv(SUM / 'final_fits.csv')
steps = pd.read_csv(SUM / 'step_summary.csv')
num('nDatasets', ds.dataset.nunique())
num('nBinaryDatasets', ds[ds.method == 'SIRUS'].dataset.nunique())
num('nJobs', f'{len(summ.drop_duplicates(["group","dataset","ens","rep","fold"])):,}'.replace(',', '{,}'))
num('nFits', f'{int(steps.n.sum()):,}'.replace(',', '{,}'))
num('nFinalFits', f'{len(fits):,}'.replace(',', '{,}'))
for e in ('RF', 'GBM'):
    for _, r in f1[f1.ens == e].iterrows():
        o = cname(r.outcome.replace('_', ' '))
        num(f'p{e}{o}RCvsRCP', fp(r.p_holm))
        num(f'chg{e}{o}', f'{abs(100 * r.med_rel_change):.1f}')
        num(f'mean{e}{o}RCP', fmt(r.outcome, mean('RCProb', e, r.outcome)))
        num(f'mean{e}{o}RCplus', fmt(r.outcome, mean('RC+', e, r.outcome)))
        num(f'wins{e}{o}RCP', int(r.a_better))
    for _, r in f3[(f3.ens == e)].iterrows():
        o = cname(r.outcome.replace('_', ' ')); b = CALNAME[r.b]
        num(f'pCal{e}{o}{b}', fp(r.p_holm))

# ---- Table: primary family ----
GROUPS = [('Probabilistic measures', PROB), ('Classification and fidelity', ['macro_f1', 'fidelity']),
          ('Ruleset structure', ['rules', 'total_ant', 'distinct_ant', 'cond_per_rule', 'uniq'])]
# The fit time, the twelfth outcome of the primary family, is reported by dataset
# size in tab_fit_time_size (fit_time_by_size.py) and in the text, not in these tables.
rows = []
for gi, (gname, outs) in enumerate(GROUPS):
    if gi:
        rows.append(r'\addlinespace')
    rows.append(r'\multicolumn{9}{l}{\textit{%s}} \\' % gname)
    for o in outs:
        cells = [LABEL[o]]
        for e in ('RF', 'GBM'):
            r = f1[(f1.ens == e) & (f1.outcome == o)].iloc[0]
            a, b = centre('RC+', e, o), centre('RCProb', e, o)
            fa, fb = best_flags(o, [a, b])
            cells += [bf(fmt(o, a), fa), bf(fmt(o, b), fb), f'{100 * r.med_rel_change:+.1f}', fp(r.p_holm)]
        rows.append(' & '.join(cells) + r' \\')
write('tab_primary.tex', r'''\begin{table}[t]
\centering
\caption{RCProb versus RC+ by base ensemble: means over the %d datasets, median paired relative change (\%%) and Holm-adjusted $p$ of the two-sided Wilcoxon signed-rank test. The adjustment covers the 12 outcomes of the primary family, which include the fit time. Better value in bold.}
\label{tab:primary}
\footnotesize
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{RF} & \multicolumn{4}{c}{GBM} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Measure & RC+ & RCProb & Change & $p_{\mathrm{Holm}}$ & RC+ & RCProb & Change & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (ds.dataset.nunique(), '\n'.join(rows)))

# ---- Tables: all methods (methods as rows, two panels, RF and GBM blocks) ----
MAIN = ['RCProb', 'RC+', 'DT', 'inTrees', 'DefragTrees', 'SIRUS', 'VA extractor']
SHORT = {'VA extractor': 'VA-ext.'}
COL = {'log_loss': r'Log-loss $\downarrow$', 'brier': r'Brier $\downarrow$',
       'conf_ece': r'Conf.-ECE $\downarrow$', 'cw_ece': r'Classw.-ECE $\downarrow$',
       'macro_f1': r'Macro-F1 $\uparrow$', 'fidelity': r'Fidelity $\uparrow$',
       'rules': r'Rules $\downarrow$', 'total_ant': r'Total ant. $\downarrow$',
       'distinct_ant': r'Distinct ant. $\downarrow$', 'cond_per_rule': r'Cond./rule $\downarrow$',
       'uniq': r'uniq $\uparrow$', 'fit_time': r'Fit time (s) $\downarrow$'}
PANELS = [('A. Probability quality, calibration, classification, and fidelity',
           ['log_loss', 'brier', 'conf_ece', 'cw_ece', 'macro_f1', 'fidelity']),
          ('B. Ruleset structure',
           ['rules', 'total_ant', 'distinct_ant', 'cond_per_rule', 'uniq'])]
for setting, methods, cap in (('all_6', [m for m in MAIN if m != 'SIRUS'], 'all %d datasets' % ds.dataset.nunique()),
                              ('binary_7', MAIN, 'the %d binary datasets' % ds[ds.method == 'SIRUS'].dataset.nunique())):
    dsets = None if setting == 'all_6' else set(ds[ds.method == 'SIRUS'].dataset)
    assert f2[f2.setting == setting].friedman_p.max() < 1e-4, 'caption states Friedman p < 0.0001 for every measure'
    body = []
    for pi, (pname, outs) in enumerate(PANELS):
        if pi:
            body.append(r'\midrule')
        body.append(r'\multicolumn{7}{l}{\textit{%s}} \\' % pname)
        body.append('Method & ' + ' & '.join(COL[o] for o in outs) + ' &' * (6 - len(outs)) + r' \\')
        body.append(r'\midrule')
        for e in ('RF', 'GBM'):
            if e == 'GBM':
                body.append(r'\addlinespace')
            body.append(r'\multicolumn{7}{l}{%s} \\' % e)
            col = {}
            for o in outs:
                sub = f2[(f2.setting == setting) & (f2.ens == e) & (f2.outcome == o)]
                vals = [centre(m, e, o, dsets) for m in methods]
                flags = best_flags(o, vals)
                for m, v, fl in zip(methods, vals, flags):
                    mark = ''
                    if m != 'RCProb':
                        r = sub[sub.b == m]
                        if len(r) and bool(r.significant.iloc[0]):
                            # direction of the paired difference (median paired relative change), not a
                            # comparison of the two medians, which can point the other way
                            better = (r.med_rel_change.iloc[0] < 0) == (o in LOWER)
                            mark = r'$^{+}$' if better else r'$^{-}$'
                    col[(m, o)] = bf(fmt(o, v), fl) + mark
            for m in methods:
                body.append(' & '.join([SHORT.get(m, m)] + [col[(m, o)] for o in outs]) + ' &' * (6 - len(outs)) + r' \\')
    write(f'tab_methods_{setting}.tex', r'''\begin{table}[htbp]
\centering
\caption{All methods on %s: means over datasets, best value per measure and ensemble in bold. $^{+}$/$^{-}$: RCProb significantly better/worse than that method (Wilcoxon with Holm across the comparisons of each measure). The Friedman test is significant for every measure ($p<0.0001$).}
\label{tab:methods_%s}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\toprule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (cap, setting, '\n'.join(body)))

# ---- Table: calibration (family 3) ----
# Marks instead of p-values, as in the all-method tables: + / - when RCProb is
# significantly better / worse than the method of the column, no mark otherwise.
# Macro-F1 and the number of rules are added as description; they are not part
# of the family (the calibrated methods are fitted on two thirds of the fold).
CAL = ['RCProb', 'RC+ + TS', 'RC+ + VA', 'VA extractor', 'RCProb + TS', 'RCProb + VA']
DESC = ['macro_f1', 'rules']
body = []
for e in ('RF', 'GBM'):
    if e == 'GBM':
        body.append(r'\addlinespace')
    body.append(r'\multicolumn{7}{l}{\textit{%s}} \\' % e)
    for o in PROB:
        vals = [mean(c, e, o) for c in CAL]
        flags = best_flags(o, vals)
        cells = [LABEL[o], bf(fmt(o, vals[0]), flags[0])]
        for c, v, fl in zip(CAL[1:], vals[1:], flags[1:]):
            r = f3[(f3.ens == e) & (f3.outcome == o) & (f3.b == c)].iloc[0]
            mark = ''
            if bool(r.significant):
                mark = r'$^{+}$' if (r.med_rel_change < 0) == (o in LOWER) else r'$^{-}$'
            cells.append(bf(fmt(o, v), fl) + mark)
        body.append(' & '.join(cells) + r' \\')
    for o in DESC:
        vals = [mean(c, e, o) for c in CAL]
        flags = best_flags(o, vals)
        body.append(' & '.join([LABEL[o] + r'$^{\dagger}$'] + [bf(fmt(o, v), fl) for v, fl in zip(vals, flags)]) + r' \\')
        num(f'cal{e}{cname(o.replace("_", " "))}Rcprob', fmt(o, vals[0]) if o != 'rules' else f'{vals[0]:.1f}')
        for c, v in zip(CAL[1:], vals[1:]):
            num(f'cal{e}{cname(o.replace("_", " "))}{CALNAME[c]}', fmt(o, v) if o != 'rules' else f'{v:.1f}')
write('tab_calibration.tex', r'''\begin{table}[t]
\centering
\caption{RCProb trained on the whole training fold versus the calibrated methods, which are trained on two thirds of the fold and calibrated on the remaining third: means over datasets, best value in bold. $^{+}$/$^{-}$: RCProb significantly better/worse than that method (Wilcoxon with Holm, 20 tests per ensemble); no mark: no significant difference. $^{\dagger}$: reported as a description and not tested.}
\label{tab:calibration}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrr}
\toprule
Measure & RCProb & RC+ + TS & RC+ + VA & VA-ext. & RCProb + TS & RCProb + VA \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(body))

# ---- Table: ablation ----
SEARCH = [('exact', 'Exact'), ('merge_only', 'Merge-only'), ('gen_only', 'Generalization-only'), ('hybrid', 'Hybrid')]
KINDS = [('ensemble', 'Ensemble'), ('empirical', 'Empirical'), ('mixture', 'Mixture')]
body = []
for e in ('RF', 'GBM'):
    body.append(r'\multicolumn{7}{l}{\textit{%s}} \\' % e)
    best = {}
    for o in ('log_loss', 'conf_ece'):
        allv = [mean(f'{s_}|{k}', e, o) for s_, _ in SEARCH for k, _ in KINDS]
        best[o] = min(float(fmt(o, v)) for v in allv)
    for s, sl in SEARCH:
        cells = [sl]
        for o in ('log_loss', 'conf_ece'):
            for k, _ in KINDS:
                v = fmt(o, mean(f'{s}|{k}', e, o))
                cells.append(bf(v, float(v) == best[o]))
        body.append(' & '.join(cells) + r' \\')
write('tab_ablation_grid.tex', r'''\begin{table}[t]
\centering
\caption{Ablation: search configuration by probability kind, means over datasets. Exact search with ensemble probabilities is RC+; hybrid search with the mixture is RCProb; lowest value per measure and ensemble in bold.}
\label{tab:ablation_grid}
\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Log-loss} & \multicolumn{3}{c}{Confidence-ECE} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Search & %s & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (' & '.join(k for _, k in KINDS), ' & '.join(k for _, k in KINDS), '\n'.join(body)))
body = []
for e in ('RF', 'GBM'):
    body.append(r'\multicolumn{7}{l}{\textit{%s}} \\' % e)
    for o in OUTCOMES:
        cells = [LABEL[o]]
        for s, _ in SEARCH[1:]:
            r = f4[(f4.ens == e) & (f4.outcome == o) & (f4.a == f'{s}|mixture') & (f4.b == 'exact|mixture')].iloc[0]
            cells += [f'{100 * r.med_rel_change:+.1f}', fp(r.p_holm)]
        body.append(' & '.join(cells) + r' \\')
write('tab_ablation_search.tex', r'''\begin{table}[t]
\centering
\caption{Ablation, search configurations against exact search with mixture probabilities fixed: median paired relative change (\%%) and Holm-adjusted $p$ (52 contrasts per ensemble with the probability-kind contrasts).}
\label{tab:ablation_search}
\footnotesize
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{2}{c}{Merge-only} & \multicolumn{2}{c}{Generalization-only} & \multicolumn{2}{c}{Hybrid} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Measure & Change & $p_{\mathrm{Holm}}$ & Change & $p_{\mathrm{Holm}}$ & Change & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(body))
for e in ('RF', 'GBM'):
    for s in ('exact', 'hybrid'):
        for k in ('ensemble', 'empirical'):
            for o in PROB:
                r = f4[(f4.ens == e) & (f4.outcome == o) & (f4.a == f'{s}|mixture') & (f4.b == f'{s}|{k}')].iloc[0]
                num(f'pAbl{e}{cname(s.replace("_"," "))}MixVs{k.title()}{cname(o.replace("_"," "))}', fp(r.p_holm))

# ---- Table: did not finish ----
st = steps.copy()
gl = {'rc_raw': 'RC+, RCProb and ablation, full fold', 'rc_cal': 'RC+ and RCProb, two thirds', 'intrees': 'inTrees', 'defrag': 'DefragTrees'}
DSHOW = {'miniboone': 'MiniBooNE'}
fail = st[(st.status == 'failed') & (st.stage == 'hpo')].groupby(['group', 'dataset', 'reason']).n.sum().unstack('reason').fillna(0)
tot = st[st.stage == 'hpo'].groupby(['group', 'dataset']).n.sum()
miss = summ[summ.status != 'done'].groupby(['group', 'dataset', 'ens']).size()
body = []
for (g, d), r in fail.iterrows():
    n = tot[(g, d)]
    t, mm = int(r.get('timeout', 0)), int(r.get('memory', 0))
    mis = ', '.join(f'{e} {int(v)}' for (gg, dd, e), v in miss.items() if gg == g and dd == d) or '0'
    c = lambda x: f'{x:,}'.replace(',', '{,}')
    body.append(f'{gl.get(g, g)} & {DSHOW.get(d, d)} & {c(n)} & {c(t)} & {c(mm)} & {100 * (t + mm) / n:.1f} & {mis} \\\\')
write('tab_dnf.tex', r'''\begin{table}[t]
\centering
\caption{Search fits that reached the limits (10 min, 16 GB) and final outputs without a result, by method and dataset (outputs: final fits on the full training fold and on two thirds, per ensemble). All other method--dataset pairs finished every fit.}
\label{tab:dnf}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrl}
\toprule
Method & Dataset & Search & \multicolumn{2}{c}{Limit reached} & Failed & Outputs \\
 & & fits & time & memory & (\%%) & missing \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % '\n'.join(body))

# ---- cost: paired search fits ----
s = pd.read_csv(SUM / 'rc_search_fits.csv.gz', low_memory=False)
s = s[s.group == 'rc_raw']
k = ['dataset', 'ens', 'rep', 'fold', 'cfg', 'inner']
j = s[s.arm == 'exact'].set_index(k)[['status', 'wall']].join(
    s[s.arm == 'hybrid'].set_index(k)[['status', 'wall']], lsuffix='_x', rsuffix='_h', how='inner')
num('nPairedSearchFits', f'{len(j):,}'.replace(',', '{,}'))
num('nOnlyHybridDone', int(((j.status_h == 'done') & (j.status_x != 'done')).sum()))
num('nOnlyExactDone', int(((j.status_x == 'done') & (j.status_h != 'done')).sum()))
d = j[(j.status_x == 'done') & (j.status_h == 'done')]
for e in ('RF', 'GBM'):
    x = d.xs(e, level='ens')
    num(f'searchTimeRatio{e}', f'{x.wall_h.sum() / x.wall_x.sum():.2f}')
# ---- Table: search cost on identical configurations ----
d = d.reset_index()
nrows = {}
for line in (SUM / 'DATA_CHECK.txt').read_text().splitlines():
    parts = line.split()
    if len(parts) >= 4 and parts[2] == 'x':
        nrows[parts[0]] = int(parts[1])
body, tot = [], {}
for ds_name in sorted(d.dataset.unique(), key=lambda n: nrows.get(n, 0)):
    cells = [DSHOW.get(ds_name, ds_name), f'{nrows.get(ds_name, 0):,}'.replace(',', '{,}')]
    for e in ('RF', 'GBM'):
        x = d[(d.dataset == ds_name) & (d.ens == e)]
        ex, hy = x.wall_x.sum() / 3600, x.wall_h.sum() / 3600
        cells += [bf(f'{ex:.2f}', f'{ex:.2f}' <= f'{hy:.2f}' and float(f'{ex:.2f}') <= float(f'{hy:.2f}')),
                  bf(f'{hy:.2f}', float(f'{hy:.2f}') <= float(f'{ex:.2f}')), f'{hy / ex:.2f}']
    body.append(' & '.join(cells) + r' \\')
cells = [r'\midrule All', '']
for e in ('RF', 'GBM'):
    x = d[d.ens == e]
    ex, hy = x.wall_x.sum() / 3600, x.wall_h.sum() / 3600
    cells += [f'{ex:.1f}', f'{hy:.1f}', f'{hy / ex:.2f}']
    g = x.groupby('dataset')[['wall_x', 'wall_h']].sum()
    num(f'nDatasetsHybridFaster{e}', int((g.wall_h < g.wall_x).sum()))
    x2 = j.reset_index(); x2 = x2[x2.ens == e]
    num(f'nOnlyHybridDone{e}', int(((x2.status_h == 'done') & (x2.status_x != 'done')).sum()))
    num(f'nOnlyExactDone{e}', int(((x2.status_x == 'done') & (x2.status_h != 'done')).sum()))
body.append(' & '.join(cells) + r' \\')
stt = pd.read_csv(SUM / 'rc_search_stats.csv')
stt = stt[stt.group == 'rc_raw'].pivot_table(index=['dataset', 'ens', 'rep', 'fold'], columns='arm',
                                             values=['stats_computed', 'into_seq_cov', 't_seq_cov', 't_total'])
for e in ('RF', 'GBM'):
    q = stt.xs(e, level='ens')
    for v, nm in (('stats_computed', 'Stats'), ('into_seq_cov', 'IntoSeqCov')):
        num(f'ratio{nm}{e}', f'{(q[(v, "hybrid")] / q[(v, "exact")]).groupby(level="dataset").median().median():.2f}')
    num(f'shareSeqCovExact{e}', f'{100 * q[("t_seq_cov", "exact")].sum() / q[("t_total", "exact")].sum():.0f}')
    num(f'shareSeqCovHybrid{e}', f'{100 * q[("t_seq_cov", "hybrid")].sum() / q[("t_total", "hybrid")].sum():.0f}')
write('tab_search_cost.tex', r"""\begin{table}[t]
\centering
\caption{Search time of RC+ (exact) and RCProb (hybrid) on identical configurations: total wall time in hours of the search fits that both finished, and the hybrid-to-exact ratio, by dataset (ordered by size); shorter time in bold.}
\label{tab:search_cost}
\footnotesize
\begin{tabular}{lrrrrrrr}
\toprule
 & & \multicolumn{3}{c}{RF} & \multicolumn{3}{c}{GBM} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Dataset & Records & Exact & Hybrid & Ratio & Exact & Hybrid & Ratio \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % '\n'.join(body))
# ---- Supplement: per-dataset means, one table per ensemble and outcome ----
SUPP = [('log_loss', 'log-loss'), ('conf_ece', 'confidence-ECE'), ('cw_ece', 'classwise-ECE'),
        ('brier', 'Brier score'), ('macro_f1', 'macro-F1'), ('fidelity', 'fidelity'),
        ('rules', 'number of rules'), ('total_ant', 'total antecedent conditions'),
        ('fit_time', 'final fit time (s)')]
order = sorted(ds.dataset.unique(), key=lambda n: nrows.get(n, 0))
for e in ('RF', 'GBM'):
    for o, oname in SUPP:
        meth = [m for m in MAIN if not (o == 'fidelity' and m == 'DT')]
        body = []
        for name in order:
            cells = [DSHOW.get(name, name)]
            rowv = []
            for mth in meth:
                r = ds[(ds.method == mth) & (ds.ens == e) & (ds.dataset == name)]
                rowv.append(r[o].iloc[0] if len(r) else np.nan)
            flags = best_flags(o, rowv)
            for mth, fl in zip(meth, flags):
                r = ds[(ds.method == mth) & (ds.ens == e) & (ds.dataset == name)]
                if len(r) == 0:
                    cells.append('--')
                    continue
                v = bf(fmt(o, r[o].iloc[0]), fl)
                if int(r.n_folds.iloc[0]) < 15:
                    v += r'$^{\dagger}$'
                cells.append(v)
            body.append(' & '.join(cells) + r' \\')
        note = (r' $^{\dagger}$: mean over the folds that finished (DefragTrees on MiniBooNE).'
                if (ds[(ds.ens == e) & (ds.n_folds < 15)].shape[0]) else '')
        write(f'tabS_{e}_{o}.tex', r"""\begin{table}[p]
\centering
\caption{%s, %s: mean over the 15 outer folds per dataset (datasets ordered by size; SIRUS on binary datasets only; best per dataset in bold).%s}
\label{tab:S_%s_%s}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{l%s}
\toprule
Dataset & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (e, oname[0].upper() + oname[1:], note, e, o, 'r' * len(meth),
       ' & '.join(SHORT.get(m, m) for m in meth), '\n'.join(body)))
write('numbers.tex', '% generated by analysis/make_tables.py; do not edit by hand\n' + '\n'.join(macros) + '\n')
print(len(macros), 'macros;', sorted(p.name for p in OUT.glob('*.tex')))
