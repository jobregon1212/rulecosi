import json, glob, gzip, csv, os
R = os.path.expanduser('~/rcw/rcprob-results/rc_raw')
out = os.path.expanduser('~/mnt/rcprob-experiments/results/summary')
KINDS = {'exact': ['ensemble', 'empirical', 'mixture'], 'hybrid': ['mixture', 'ensemble', 'empirical']}
fr = gzip.open(f'{out}/rule_level.csv.gz', 'wt', newline=''); w = csv.writer(fr)
w.writerow(['dataset','ens','rep','fold','arm','kind','rule','is_default','n_conditions','n_train','stated','n_test','n_correct'])
rel = {}
ns = 0
for d in sorted(glob.glob(f'{R}/*/*/r*f*/outputs/*/predictions.csv.gz')):
    parts = d[len(R)+1:].split('/'); ds, ens, rf, _, arm = parts[:5]
    rep, fold = rf[1:].split('f')
    rs = json.load(open(os.path.dirname(d) + '/ruleset.json'))['rules']
    rows = list(csv.DictReader(gzip.open(d, 'rt')))
    K = len(rs[0]['class_dist'])
    by = {}
    for r in rows:
        by.setdefault(int(r['fired_rule']), []).append(r)
    for kind in KINDS[arm]:
        for i, rule in enumerate(rs):
            c = rule['class_index']
            hit = by.get(i, [])
            pr = rule.get('proba') or {}
            if kind in pr:
                stated = pr[kind][c]
            elif hit:
                stated = float(hit[0][f'{kind}_p{c}'])   # default rule: vector not in ruleset.json
            else:
                stated = ''
            w.writerow([ds, ens, rep, fold, arm, kind, i, int(len(rule['conditions']) == 0), len(rule['conditions']),
                        sum(rule['n_samples']), stated, len(hit), sum(1 for r in hit if int(r['y_true']) == c)])
        for r in rows:
            p = [float(r[f'{kind}_p{k}']) for k in range(K)]
            conf = max(p); pred = p.index(conf)
            b = min(9, int(conf * 10))
            a = rel.setdefault((ens, arm, kind, b), [0, 0.0, 0])
            a[0] += 1; a[1] += conf; a[2] += int(int(r['y_true']) == pred)
    ns += 1
fr.close()
with open(f'{out}/reliability_bins.csv', 'w', newline='') as f:
    w2 = csv.writer(f); w2.writerow(['ens','arm','kind','bin','n','sum_conf','n_correct'])
    for k, v in sorted(rel.items()): w2.writerow(list(k) + v)
print('outputs', ns)
