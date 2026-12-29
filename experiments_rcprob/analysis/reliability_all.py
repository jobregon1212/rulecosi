"""Prediction-level reliability bins for every extractor in the main comparison,
from the test predictions of the frozen results.

    python analysis/reliability_all.py <extracted rcprob-results dir> <summary dir>

Confidence = largest stated class probability; correct = its class equals the
true class. Ten equal-width bins. Same convention as build_rule_level.py.
Writes reliability_bins_all.csv (ens, method, bin, n, sum_conf, n_correct,
n_conf999 = records whose confidence is 0.999 or more).
SIRUS is fitted once per fold, independently of the ensemble; its bins are
written under both ensembles."""
import csv, glob, gzip, os, sys
R, OUT = sys.argv[1], sys.argv[2]
SRC = {'RC+': ('rc_raw', 'exact', 'ensemble_p'), 'RCProb': ('rc_raw', 'hybrid', 'mixture_p'),
       'DT': ('dt', 'dt_full', 'p'), 'inTrees': ('intrees', 'intrees_full', 'fired_p'),
       'DefragTrees': ('defrag', 'defrag_full', 'fired_p'), 'SIRUS': ('sirus', 'sirus_full', 'p'),
       'VA extractor': ('va_extractor', 'va_extractor_two_thirds+venn_abers', 'p')}
rel = {}
for m, (g, lab, pre) in SRC.items():
    for f in sorted(glob.glob(f'{R}/{g}/*/*/r*f*/outputs/{lab}/predictions.csv.gz')):
        ens = f[len(R) + 1:].split('/')[2]
        enss = ['RF', 'GBM'] if ens == 'own' else [ens]
        rd = csv.DictReader(gzip.open(f, 'rt'))
        cols = [c for c in rd.fieldnames if c.startswith(pre) and c[len(pre):].isdigit()]
        cols.sort(key=lambda c: int(c[len(pre):]))
        for r in rd:
            p = [float(r[c]) for c in cols]
            conf = max(p); pred = p.index(conf)
            b = min(9, int(conf * 10))
            for e in enss:
                a = rel.setdefault((e, m, b), [0, 0.0, 0, 0])
                a[0] += 1; a[1] += conf; a[2] += int(int(r['y_true']) == pred); a[3] += int(conf >= 0.999)
with open(os.path.join(OUT, 'reliability_bins_all.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['ens', 'method', 'bin', 'n', 'sum_conf', 'n_correct', 'n_conf999'])
    for k, v in sorted(rel.items()): w.writerow(list(k) + v)
print(len(rel))
