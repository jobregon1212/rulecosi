"""Maintenance check: per-class F1, precision, recall and rule counts of the
four search arms on maintenance, over the 15 outer folds. Reads the extracted
results folder (RCPROB_RESULTS, default ~/rcw/rcprob-results); writes
results/analysis/maintenance_check.csv."""
import json,glob,os,pandas as pd,numpy as np
def prf(t,p,labels,zero_division=0):
    import numpy as np
    t=np.asarray(t);p=np.asarray(p);P=[];R=[];F=[]
    for c in labels:
        tp=((t==c)&(p==c)).sum();pp=(p==c).sum();tt=(t==c).sum()
        pr=tp/pp if pp else 0;rc=tp/tt if tt else 0
        P.append(pr);R.append(rc);F.append(2*pr*rc/(pr+rc) if pr+rc else 0)
    return P,R,F,None
base=os.path.join(os.environ.get('RCPROB_RESULTS',os.path.expanduser('~/rcw/rcprob-results')),'rc_raw','maintenance')
rows=[]
for ens in ['RF','GBM']:
  for fd in sorted(glob.glob(f'{base}/{ens}/r*f*')):
    for arm in ['exact','merge_only','gen_only','hybrid']:
      r=json.load(open(f'{fd}/outputs/{arm}/result.json'))
      d=dict(ens=ens,fold=os.path.basename(fd),arm=arm,f1=r['metrics']['class']['macro_f1'],rules=r['metrics']['structure']['rules'],cpr=r['metrics']['structure']['cond_per_rule'])
      p=f'{fd}/outputs/{arm}/predictions.csv.gz'
      if os.path.exists(p):
        q=pd.read_csv(p); pr,rc,f,s=prf(q.y_true,q.y_pred,labels=[0,1],zero_division=0)
        d.update(prec1=pr[1],rec1=rc[1],f1_1=f[1],f1_0=f[0],npred1=(q.y_pred==1).sum(),ntrue1=(q.y_true==1).sum(),fid_ens1=((q.ens_p1>0.5)==1).sum())
        rs=json.load(open(f'{fd}/outputs/{arm}/ruleset.json'))
        R=rs.get('rules',rs)
        d['rules_cls1']=sum(1 for x in R if x['class_index']==1)
        d['cls1_default_only']=int([i for i,x in enumerate(R) if x['class_index']==1]==[len(R)-1])
      rows.append(d)
df=pd.DataFrame(rows); df.to_csv(os.path.expanduser('~/mnt/rcprob-experiments/results/analysis/maintenance_check.csv'),index=False)
pd.set_option('display.width',200)
print(df.groupby(['ens','arm']).mean(numeric_only=True).round(3))
