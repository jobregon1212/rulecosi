"""Dataset table for the manuscript, computed from the prepared data files.

    python analysis/datasets_table.py <data dir> <output dir>

Writes <output dir>/tab_datasets.tex: classes (encoded label of the smallest
and largest class), number of classes, imbalance ratio (largest over smallest
class), records and attributes, binary datasets first, each group ordered by
number of records."""
import sys
from pathlib import Path

import pandas as pd

DATA, OUT = map(Path, sys.argv[1:3])
OUT.mkdir(parents=True, exist_ok=True)
SHOW = {'miniboone': 'MiniBooNE'}
rows = []
for f in sorted(DATA.glob('*.csv')):
    d = pd.read_csv(f)
    vc = d.iloc[:, -1].value_counts()
    rows.append(dict(name=f.stem, minor=vc.idxmin(), major=vc.idxmax(), k=len(vc),
                     ir=vc.max() / vc.min(), n=len(d), m=d.shape[1] - 1))
t = pd.DataFrame(rows)
body = []
for title, sel in (('Binary', t.k == 2), ('Multiclass', t.k > 2)):
    body += [r'\multicolumn{6}{l}{\textit{%s}} \\' % title, r'\midrule']
    for _, r in t[sel].sort_values('n').iterrows():
        body.append(r'%s & (%s; %s) & %d & %.2f & %s & %d \\' % (
            SHOW.get(r['name'], r['name']), r.minor, r.major, r.k, r.ir, f'{r.n:,}'.replace(',', '{,}'), r.m))
    body.append(r'\midrule')
body = body[:-1]
nb, nm = int((t.k == 2).sum()), int((t.k > 2).sum())
text = r"""\begin{table}[htbp]
\centering
\caption{Characteristics of the %d benchmark datasets (%d binary, %d multiclass) after preprocessing. IR is the ratio of the largest to the smallest class; for multiclass datasets, the listed classes are the smallest and largest classes.}
\label{tab:datasets}
\small
\begin{tabular}{llcrrr}
\toprule
Dataset & Class (minor; major) & \#cls & IR & \#inst. & \#atts. \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (len(t), nb, nm, '\n'.join(body))
(OUT / 'tab_datasets.tex').write_text(text)
print(t.sort_values(['k', 'n']).to_string())
