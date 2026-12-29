"""Fit time by dataset size (descriptive): mean wall time of the final fit of
each extractor evaluated on all datasets, in three groups of datasets by
number of records (< 1,000; 1,000 to 5,000; > 5,000, the thresholds used for
the calibration analysis by size). Dataset-level means over the 15 outer
folds (analysis/dataset_level.csv), as in tab_methods_all_6.

    python analysis/fit_time_by_size.py <summary dir> <analysis dir> <output dir>

Writes tab_fit_time_size.tex and numbers_fitsize.tex."""
import sys
from pathlib import Path
import pandas as pd

SUM, ANA, OUT = map(Path, sys.argv[1:4])
n = {}
for line in (SUM / 'DATA_CHECK.txt').read_text().splitlines():
    p = line.split()
    if len(p) >= 4 and p[2] == 'x':
        n[p[0]] = int(p[1])
M = ['RCProb', 'RC+', 'DT', 'inTrees', 'DefragTrees', 'VA extractor']
SHORT = {'VA extractor': 'VA-ext.'}
G = [('Small', r'$<$ 1{,}000', lambda v: v < 1000),
     ('Mid', r'1{,}000--5{,}000', lambda v: 1000 <= v <= 5000),
     ('Large', r'$>$ 5{,}000', lambda v: v > 5000)]
d = pd.read_csv(ANA / 'dataset_level.csv')
d = d[d.method.isin(M)]
macros, body = [], []


def num(name, v):
    macros.append(rf'\newcommand{{\{name}}}{{{v}}}')


def fmt(v):
    return f'{v:.2f}' if v < 1 else f'{v:.1f}'


for e in ('RF', 'GBM'):
    w = d[d.ens == e].pivot(index='dataset', columns='method', values='fit_time')
    body.append(r'\multicolumn{8}{l}{%s} \\' % e)
    body.append(r'\midrule')
    for key, lab, f in G:
        x = w[[f(n[k]) for k in w.index]]
        mean = x[M].mean()
        body.append(' & '.join([lab, str(len(x))] + [fmt(mean[m]) for m in M]) + r' \\')
        faster = int((x['RCProb'] < x['RC+']).sum())
        num(f'fitN{key}', len(x))
        num(f'fit{key}{e}RCP', fmt(mean['RCProb']))
        num(f'fit{key}{e}RCplus', fmt(mean['RC+']))
        num(f'fitFaster{key}{e}', faster)
        if key == 'Large':
            r = [mean[m] / mean['RCProb'] for m in ('inTrees', 'DefragTrees')]
            num(f'fitLarge{e}OthersRatioMin', f'{min(r):.1f}')
            num(f'fitLarge{e}OthersRatioMax', f'{max(r):.1f}')
    if e == 'RF':
        body.append(r'\midrule')
macros = list(dict.fromkeys(macros))
(OUT / 'tab_fit_time_size.tex').write_text(r'''\begin{table}[htbp]
\centering
\caption{Mean fit time (s) of the extractors by dataset size. Datasets are grouped by their number of records, and each value is the mean over the datasets of the group. DefragTrees did not finish every fit on MiniBooNE, so its value for the largest group uses the folds that finished.}
\label{tab:fit_time_size}
\footnotesize
\begin{tabular}{lrrrrrrr}
\toprule
Records & Datasets & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
''' % (' & '.join(SHORT.get(m, m) for m in M), '\n'.join(body)))
(OUT / 'numbers_fitsize.tex').write_text('% fit time by dataset size (analysis/fit_time_by_size.py)\n' + '\n'.join(macros) + '\n')
print('\n'.join(macros))
