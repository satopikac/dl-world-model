"""Generate single-seed, across-seed, and same-seed budget comparisons."""
import numpy as np,csv,json
from pathlib import Path
from analyze import root,fig,tab,plt,save,kinds,write
def read(name):
 with (tab/(name+'.csv')).open() as f:return list(csv.DictReader(f))
rows=read('scores')
def calc(study,a,k,s):
 out={}
 for split,hit,prefix in [('id','1','id'),('fast','1','fast'),('fast','0','miss')]:
    sub=[z for z in rows if (z['study'],z['arch'],z['model'],z['seed'],z['split'],z['hit'])==(study,a,k,str(s),split,hit)]
    if not sub:return {}
    assert len(sub)==2
    for m in ['fde','ade','velocity','loc','pred_speed']:
        out[prefix+'_'+m]=np.mean([float(z[m]) for z in sub])
    for u in sub:out[prefix+'_'+u['bg']]=float(u['fde'])
 return out
def report():
 seeds=[];pairs=[];summary=[]
 for a in ['gru','transformer']:
    for k in kinds:
        small=[calc('scale50',a,k,n) for n in (17,29,43)]
        if not all(small):continue
        big=calc('scale100',a,k,17)
        for n,r in zip([17,29,43],small):seeds.append(dict(arch=a,model=k,seed=n,**r))
        for m in big:
            v=[x[m] for x in small]
            summary.append(dict(arch=a,model=k,metric=m,seed17=v[0],seed29=v[1],seed43=v[2],mean=np.mean(v),sample_sd=np.std(v,ddof=1)))
        pairs.append(dict(arch=a,model=k,small=small[0]['fast_fde'],large=big['fast_fde'],delta=big['fast_fde']-small[0]['fast_fde']))
 write('small_seeds',seeds);write('small_stats',summary);write('budget17',pairs)
 if pairs:
    f,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
    for ax,a in zip(axes,['gru','transformer']):
        pick=[q for q in summary if q['arch']==a and q['metric']=='fast_fde']
        for i,(title,c) in enumerate([('seed17','#087768'),('seed29','#d37e28'),('seed43','#4658a4')]):
            ax.scatter(np.arange(len(pick))+(i-1)*.12,[r[title] for r in pick],label=title.replace('seed','Seed '),c=c,s=32,marker=['o','s','^'][i])
        ax.set_xticks(range(len(pick)),[r['model'].replace('plus','+') for r in pick]);ax.set_ylim(0,21);ax.grid(axis='y',alpha=.18);ax.legend(loc='upper center',frameon=False,ncol=3,fontsize=8);ax.set_title(a.upper() if a=='gru' else 'Transformer')
    axes[0].set_ylabel('High-speed collision FDE (px)');save(f,'seeds')
 extra=[]
 for r in read('resources'):
    if not r['study'].startswith('E'):continue
    q=calc(r['study'],r['arch'],r['model'],17)
    extra.append({**r,**q})
 write('ablations',extra)
 if len(extra)==12:
    f,ax=plt.subplots(figsize=(6.4,3.5),layout='constrained')
    for k,c in [('P','#9a4f22'),('J','#4258af'),('W','#087768')]:
        rr=sorted([x for x in extra if x['study'].startswith('E5') and x['model']==k],key=lambda r:int(r['n']))
        ax.plot([int(v['n']) for v in rr],[v['fast_fde'] for v in rr],marker='o',label=k,color=c)
    ax.set_xticks([2000,10000,20000],['2,000','10,000','20,000']);ax.set_xlabel('Distinct training trajectories');ax.set_ylabel('High-speed collision FDE (px)');ax.legend(frameon=False,ncol=3);ax.set_ylim(0,21);ax.grid(axis='y',alpha=.2);save(f,'fixed_updates')
if __name__=='__main__':report()
