import json, glob, os, csv, gzip, sys
R = os.path.expanduser('~/rcw/rcprob-results')
out = os.path.expanduser('~/mnt/rcprob-experiments/results/summary')
os.makedirs(out, exist_ok=True)
met = gzip.open(f'{out}/metrics_long.csv.gz', 'wt', newline=''); wm = csv.writer(met)
wm.writerow(['group','dataset','ens','rep','fold','label','block','metric','value'])
fin = open(f'{out}/final_fits.csv', 'w', newline=''); wf = csv.writer(fin)
wf.writerow(['group','dataset','ens','rep','fold','step','status','reason','wall','cpu','peak_rss_mb','limit_s','limit_gb','node_code_repo'])
agg = open(f'{out}/step_summary.csv', 'w', newline=''); wa = csv.writer(agg)
wa.writerow(['group','dataset','ens','rep','fold','stage','arm','status','reason','n','wall_sum','wall_max','rss_max'])
pairs = gzip.open(f'{out}/rc_search_fits.csv.gz', 'wt', newline=''); wp = csv.writer(pairs)
wp.writerow(['group','dataset','ens','rep','fold','arm','cfg','inner','status','reason','wall','cpu','peak_rss_mb'])
ss = open(f'{out}/rc_search_stats.csv', 'w', newline=''); ws = csv.writer(ss)
ws.writerow(['group','dataset','ens','rep','fold','arm','pairs','stats_computed','accepted','into_seq_cov','n_combinations','t_combine','t_seq_cov','t_generalization','t_total','iterations','stop_reason'])
summ = open(f'{out}/job_summary.csv', 'w', newline=''); wj = csv.writer(summ)
wj.writerow(['group','dataset','ens','rep','fold','part','status','reason'])
n = 0
def W(i, k):
    return ((i.get(k) or {}).get('wall') or 0)
for f in sorted(glob.glob(f'{R}/*/*/*/r*f*/state.json')):
    rel = f[len(R)+1:].split('/'); g, d, e, rf = rel[:4]
    rep, fold = rf[1:].split('f')
    key = [g, d, e, rep, fold]
    s = json.load(open(f))
    sm = s.get('summary', {})
    for part, v in list((sm.get('arms') or {}).items()) + list((sm.get('parts') or {}).items()):
        if isinstance(v, dict) and 'status' in v:
            wj.writerow(key + [part, v['status'], v.get('reason','')])
    if not (sm.get('arms') or sm.get('parts')):
        wj.writerow(key + ['', sm.get('status'), sm.get('reason','')])
    acc = {}
    for k, v in s['steps'].items():
        parts = k.split('/'); stage = parts[0]
        arm = parts[1] if stage in ('hpo','stage2','final') and len(parts) > 1 else ''
        if stage == 'hpo' and g in ('intrees','defrag','dt','va_extractor','sirus'): arm = parts[1]
        lim = v.get('limits') or {}
        if stage == 'final':
            wf.writerow(key + [k, v['status'], v.get('reason',''), v.get('wall'), v.get('cpu'), v.get('peak_rss_mb'), lim.get('seconds'), lim.get('memory_gb'), (v.get('code') or {}).get('repo')])
        if g in ('rc_raw','rc_cal') and stage == 'hpo':
            wp.writerow(key + [parts[1], parts[2], parts[3], v['status'], v.get('reason',''), v.get('wall'), v.get('cpu'), v.get('peak_rss_mb')])
        a = acc.setdefault((stage, arm, v['status'], v.get('reason','')), [0, 0.0, 0.0, 0.0])
        a[0] += 1; w = v.get('wall') or 0; a[1] += w; a[2] = max(a[2], w); a[3] = max(a[3], v.get('peak_rss_mb') or 0)
    for (stage, arm, st, rs), a in acc.items():
        wa.writerow(key + [stage, arm, st, rs] + a)
    od = os.path.dirname(f) + '/outputs'
    if os.path.isdir(od):
        for label in sorted(os.listdir(od)):
            p = f'{od}/{label}/result.json'
            if not os.path.exists(p): continue
            r = json.load(open(p))
            for block, vals in (r.get('metrics') or {}).items():
                if isinstance(vals, dict):
                    for m, x in vals.items():
                        if isinstance(x, (int, float)): wm.writerow(key + [label, block, m, x])
            if 'selection' in r:
                wm.writerow(key + [label, 'selection', 'config_index', r['selection'].get('config_index')])
                for pk, pv in (r['selection'].get('config') or {}).items():
                    if isinstance(pv, (int, float)): wm.writerow(key + [label, 'config', pk, pv])
                for pk in ('pair_index',):
                    if pk in r['selection']: wm.writerow(key + [label, 'selection', pk, r['selection'][pk]])
            st = r.get('search_stats')
            if st:
                t = st['totals']; it = st['iterations']
                ws.writerow(key + [label, t['pairs'], t['pairs'] - t['empty_antecedent'] - t['bad_cache_hits'], t['accepted'],
                    sum(i['n_rules_combined'] for i in it), r.get('n_combinations'),
                    sum(W(i,'time_combine') + W(i,'time_evaluation') for i in it),
                    sum(W(i,'time_seq_covering') for i in it), sum(W(i,'time_generalization') for i in it),
                    sum(v['wall'] for v in st['stages'].values()), len(it), st.get('stop_reason')])
    n += 1
for h in (met, fin, agg, pairs, ss, summ): h.close()
print('jobs', n)
