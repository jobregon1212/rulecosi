"""Hyperparameter tables. tab_hpo.tex (main text): the search space and
distribution of every parameter, the usual report for random search.
tab_hpo_selected.tex (optional supplement): the search space of every method (protocol.yaml) and
a summary of the values selected in the 390 outer folds per ensemble
(26 datasets x 3 repeats x 5 folds; SIRUS on the 21 binary datasets).

    python analysis/hpo_table.py <protocol.yaml> <selected_configs.csv> <output dir>

selected_configs.csv is written by the collector run over the archive (one
row per method, ensemble, dataset, fold and parameter). The search is random,
so selected values are summarised: numeric parameters as median [first
quartile, third quartile] over folds, with the share of folds at the point
mass where the space has one (0 or None); categorical parameters as the most
frequent value and its share. RC+ uses ensemble-derived rule probabilities,
so nb_alpha, tau and n0 do not change its output and are not reported for it."""
import sys
from pathlib import Path

import pandas as pd
import yaml

PROTO, SEL, OUT = sys.argv[1:4]
OUT = Path(OUT)
OUT.mkdir(parents=True, exist_ok=True)
proto = yaml.safe_load(open(PROTO))
sel = pd.read_csv(SEL)
SP = proto['spaces']

NAME = {'conf_threshold': r'Confidence threshold', 'cov_threshold': r'Coverage threshold',
        'c': r'Generalization confidence $c$', 'nb_alpha': r'Naive Bayes smoothing $\eta$',
        'tau': r'm-estimate strength $\tau$', 'mix_n0': r'Mixture support $n_0$',
        'max_depth': 'max\\_depth', 'min_samples_leaf': 'min\\_samples\\_leaf',
        'ccp_alpha': 'ccp\\_alpha', 'criterion': 'criterion', 'n_estimators': 'n\\_estimators',
        'max_decay': 'maxDecay', 'type_decay': 'typeDecay', 'min_freq': 'minFreq',
        'max_length': 'maxLength', 'kmax': 'Kmax', 'maxitr': 'maxitr',
        'num_rule': 'num.rule', 'q': 'q'}
METHODS = [
    ('Ensemble', 'ensemble', ['n_estimators', 'max_depth']),
    ('RC+', 'rc', ['conf_threshold', 'cov_threshold', 'c']),
    ('RCProb', 'rc', ['conf_threshold', 'cov_threshold', 'c', 'nb_alpha', 'tau', 'mix_n0']),
    ('DT', 'dt', ['max_depth', 'min_samples_leaf', 'ccp_alpha', 'criterion']),
    ('VA extractor', 'dt', ['max_depth', 'min_samples_leaf', 'ccp_alpha', 'criterion']),
    ('inTrees', 'intrees', ['max_decay', 'type_decay', 'min_freq', 'max_length']),
    ('DefragTrees', 'defrag', ['kmax', 'maxitr']),
    ('SIRUS', 'sirus', ['num_rule', 'q']),
]


def g(v):
    """Number for the table: 3 significant digits, no exponent below 1e-3."""
    v = float(v)
    if v == int(v) and abs(v) < 1e5:
        return f'{int(v)}'
    if 0 < abs(v) < 1e-2:
        m, e = f'{v:.2e}'.split('e')
        return r'$%s\times10^{%d}$' % (f'{float(m):.2g}', int(e))
    return f'{v:.3g}'


def space_text(method, p):
    if method == 'Ensemble':
        return '\\{' + ', '.join(str(x) for x in proto['ensembles']['grid'][p]) + '\\}'
    key = 'rc_stage2' if p in ('tau', 'mix_n0') else SP_KEY
    s = SP[key][p]
    dist = s['dist']
    if dist == 'choice':
        txt = '\\{' + ', '.join(str(x) for x in s['values']) + '\\}'
    else:
        kind = {'uniform': 'U', 'loguniform': 'log-U', 'int_uniform': 'int U',
                'int_loguniform': 'int log-U'}[dist]
        txt = f"{kind}[{g(s['low'])}, {g(s['high'])}]"
    if s.get('zero_prob'):
        txt += f"; 0 w.p. {g(s['zero_prob'])}"
    if s.get('none_prob'):
        txt += f"; None w.p. {g(s['none_prob'])}"
    return txt


def summary(vals, p, space):
    if not space.get('none_prob'):
        vals = vals.dropna()
    if space.get('dist') == 'choice' or p in ('n_estimators', 'max_depth') and not space:
        vc = vals.astype(str).str.replace(r'\.0$', '', regex=True).value_counts(normalize=True)
        return f'{vc.index[0]} ({100 * vc.iloc[0]:.0f}\\%)'
    extra = ''
    if space.get('none_prob'):
        none = vals.isna().mean()
        vals = vals.dropna()
        extra = f'; None: {100 * none:.0f}\\%'
    v = vals.astype(float)
    if space.get('zero_prob'):
        extra = f'; 0: {100 * (v == 0).mean():.0f}\\%'
    interp = 'nearest' if space.get('dist', '').startswith('int') else 'linear'
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75], interpolation=interp)
    return f'{g(med)} [{g(q1)}, {g(q3)}]{extra}'


rows = []
for method, SP_KEY, params in METHODS:
    first = True
    for p in params:
        if method == 'Ensemble':
            space = {}
        else:
            space = SP['rc_stage2' if p in ('tau', 'mix_n0') else SP_KEY][p]
        cells = []
        for e in (('RF', 'GBM') if method != 'SIRUS' else ('own',)):
            x = sel[(sel.method == method) & (sel.ens == e) & (sel.param == p)].value
            x = pd.to_numeric(x, errors='coerce') if space.get('dist') != 'choice' else x
            cells.append(summary(x, p, space) if len(x) else '--')
        if method == 'SIRUS':
            cells = [r'\multicolumn{2}{c}{%s}' % cells[0]]
        rows.append('%s & %s & %s & %s \\\\' % (method if first else '', NAME[p],
                                               space_text(method, p), ' & '.join(cells)))
        first = False
    rows.append(r'\addlinespace')
rows = rows[:-1]

text = r"""\begin{table}[htbp]
\centering\scriptsize
\caption{Hyperparameter search spaces and selected values, given as the median [first, third quartile] over the 390 outer folds per ensemble or as the most frequent value and its share. SIRUS fits its own forest (315 folds, binary datasets). U: uniform; log-U: log-uniform; w.p.: with probability.}
\label{tab:hpo}
\begin{tabular}{@{}llp{0.2\linewidth}p{0.23\linewidth}p{0.23\linewidth}@{}}
\toprule
Method & Parameter & Search space & Selected, RF & Selected, GBM \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % '\n'.join(rows)
(OUT / 'tab_hpo_selected.tex').write_text(text.replace(r'\label{tab:hpo}', r'\label{tab:hpo-selected}'))

# Main table, reported as is usual for random search (search space and
# distribution per parameter; Grinsztajn et al., 2022, App. A.3). The
# configuration selected in each outer fold is released as data
# (selected_configs.csv); Bischl et al. (2023, Sec. 4.4) treat those
# per-fold selections as temporary objects of the nested resampling.
rows = []
for method, SP_KEY, params in METHODS:
    first = True
    for p in params:
        stage = '2' if p in ('tau', 'mix_n0') else '1'
        rows.append('%s & %s & %s & %s \\\\' % (method if first else '', NAME[p],
                                             space_text(method, p),
                                             '--' if method == 'Ensemble' else stage))
        first = False
    rows.append(r'\addlinespace')
rows = rows[:-1]
main = r"""\begin{table}[htbp]
\centering\scriptsize
\caption{Hyperparameter search spaces. The ensemble searches its full grid (12 configurations); every other method draws 30 configurations at random from the distributions shown, in each outer training fold, and selects on inner three-fold cross-validation (stage 1: macro-F1; stage 2: log-loss of the stage-1 rulesets). RC+ uses ensemble-derived rule probabilities, so $\eta$, $\tau$ and $n_0$ do not apply to it. U: uniform; log-U: log-uniform; w.p.: with probability.}
\label{tab:hpo}
\begin{tabular}{@{}lllc@{}}
\toprule
Method & Parameter & Distribution & Stage \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % '\n'.join(rows)
(OUT / 'tab_hpo.tex').write_text(main)
print('written', OUT / 'tab_hpo.tex', OUT / 'tab_hpo_selected.tex')
