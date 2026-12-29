"""Case-study tables: the RC+ and RCProb rulesets of one outer fold, with the
probability each rule states for its class and the held-out precision of the
records it answers for under decision-list inference.

    python analysis/case_study.py <rule_level.csv.gz> <rules.json> <output dir> \
        <dataset> <ens> <rXfY> [label0,label1]

rules.json: conditions per rule, keyed 'dataset|ens|rXfY|arm' (arm exact or
hybrid), as extracted from the run's ruleset.json files. RC+ = exact search
with ensemble probabilities; RCProb = hybrid search with the mixture."""
import json
import sys
from pathlib import Path

import pandas as pd

RL, RULES, OUT, DS, ENS, FOLD = sys.argv[1:7]
LABELS = sys.argv[7].split(',') if len(sys.argv) > 7 else None
OUT = Path(OUT)
OUT.mkdir(parents=True, exist_ok=True)
rep, fold = int(FOLD[1:FOLD.index('f')]), int(FOLD[FOLD.index('f') + 1:])
rl = pd.read_csv(RL)
rules = json.load(open(RULES))
OPS = {'le': r'\le', 'lt': '<', 'gt': '>', 'ge': r'\ge'}
ARMS = [('exact', 'ensemble', 'RC+'), ('hybrid', 'mixture', 'RCProb')]


def tex(s):
    return str(s).replace('_', r'\_').replace('&', r'\&').replace('%', r'\%')


def cond_text(conds):
    if not conds:
        return 'otherwise'
    return r' $\wedge$ '.join(r'%s $%s$ %s' % (tex(a), OPS[o], f'{v:g}') for a, o, v in conds)


def block(arm, kind, name):
    key = f'{DS}|{ENS}|{FOLD}|{arm}'
    rs = rules[key]
    st = rl[(rl.dataset == DS) & (rl.ens == ENS) & (rl.rep == rep) & (rl.fold == fold)
            & (rl.arm == arm) & (rl.kind == kind)].set_index('rule')
    rows, tot_n, tot_gap = [], 0, 0.0
    for i, r in enumerate(rs):
        y = LABELS[r['y']] if LABELS else str(r['y'])
        s = st.loc[i] if i in st.index else None
        n = int(s.n_test) if s is not None else 0
        stated = f'{s.stated:.3f}' if s is not None and pd.notna(s.stated) else '--'
        prec = f'{s.n_correct / n:.3f}' if n else '--'
        if n and pd.notna(s.stated):
            tot_n += n
            tot_gap += n * abs(s.stated - s.n_correct / n)
        rows.append(r'%d & %s & %s & %s & %d & %s \\' % (i + 1, cond_text(r['c']), tex(y),
                                                        stated, n, prec))
    head = (r'\multicolumn{6}{l}{%s: %d rules; held-out mean $|$stated $-$ precision$|$ '
            r'weighted by records: %.3f} \\' % (name, len(rs), tot_gap / tot_n))
    return [r'\midrule', head, r'\midrule'] + rows


body = []
for arm, kind, name in ARMS:
    body += block(arm, kind, name)
name = {'miniboone': 'MiniBooNE'}.get(DS, DS)
text = r"""\begin{table}[htbp]
\centering\scriptsize
\caption{%s, %s, repeat %d fold %d: rulesets of RC+ and RCProb read as decision lists. Stated: probability the rule gives its class; Test: held-out records for which the rule fires; Precision: share of them in the rule's class.}
\label{tab:case_%s_%s}
\begin{tabular}{rp{0.52\linewidth}lrrr}
\toprule
\# & Rule & Class & Stated & Test & Precision \\
%s
\bottomrule
\end{tabular}
\end{table}
""" % (tex(name), ENS, rep, fold, DS, ENS, '\n'.join(body))
(OUT / f'tab_case_{DS}_{ENS}_{FOLD}.tex').write_text(text)
print('written', OUT / f'tab_case_{DS}_{ENS}_{FOLD}.tex')
