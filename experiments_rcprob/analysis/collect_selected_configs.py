"""Selected hyperparameter configurations of every method and outer fold, from
the extracted results folder (RCPROB_RESULTS, default ~/rcw/rcprob-results);
writes results/analysis/selected_configs.csv (input of hpo_table.py).
flat_stage1 = 1 when all search configurations tied on inner macro-F1."""
import json,glob,os,csv,math
B=os.environ.get('RCPROB_RESULTS',os.path.expanduser('~/rcw/rcprob-results'))
SRC={'RC+':('rc_raw','exact'),'RCProb':('rc_raw','hybrid'),'DT':('dt','dt_full'),'inTrees':('intrees','intrees_full'),
     'DefragTrees':('defrag','defrag_full'),'SIRUS':('sirus','sirus_full'),'VA extractor':('va_extractor','va_extractor_two_thirds')}
out=csv.writer(open(os.path.expanduser('~/mnt/rcprob-experiments/results/analysis/selected_configs.csv'),'w',newline=''))
out.writerow(['method','ens','dataset','rep','fold','param','value','flat_stage1'])
miss=0
for m,(g,a) in SRC.items():
    for f in glob.glob(f'{B}/{g}/*/*/r*f*/outputs/{a}/result.json'):
        p=f.split('/'); ds,ens,rf=p[-6],p[-5],p[-4]; rep,fold=rf[1:].split('f')
        s=json.load(open(f)).get('selection')
        if not s: miss+=1; continue
        sc=[x for x in s.get('stage1_scores',[]) if x is not None and x!=-math.inf and x==x]
        flat=int(len(sc)>1 and max(sc)-min(sc)<1e-12)
        cfg=dict(s['config']); cfg.update(s.get('pair',{}))
        for k,v in cfg.items(): out.writerow([m,ens,ds,rep,fold,k,v,flat])
for f in glob.glob(f'{B}/ensemble_full/*/*/r*f*/state.json'):
    p=f.split('/'); ds,ens,rf=p[-4],p[-3],p[-2]; rep,fold=rf[1:].split('f')
    s=json.load(open(f))['summary'].get('selected')
    if not s: miss+=1; continue
    for k,v in s.items(): out.writerow(['Ensemble',ens,ds,rep,fold,k,v,0])
print('missing',miss)
