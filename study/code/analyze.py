"""Recompute all summary metrics from evaluation records, including paired contrasts."""
from pathlib import Path
import csv,gzip,json,numpy as np,hashlib,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
fig=root/'figures';tab=root/'tables'
fig.mkdir(exist_ok=True);tab.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afbac1','axes.titleweight':'bold','axes.labelcolor':'#263947','text.color':'#163043','axes.titlelocation':'left','figure.dpi':130,'svg.fonttype':'none','svg.hashsalt':'seed17'})
palette=['#9a4f22','#087768','#5963b1','#c05d92','#26749a']
kinds=['P','W','A','J','Jplus']
def save(f,label):
 f.savefig(fig/(label+'.png'),dpi=210,bbox_inches='tight')
 f.savefig(fig/(label+'.svg'),bbox_inches='tight',metadata={'Date':None});plt.close(f)
def write(f,rows):
 if not rows:return
 with (tab/(f+'.csv')).open('w',newline='') as fp:
    w=csv.DictWriter(fp,list(rows[0]));w.writeheader();w.writerows(rows)
def auc(h,p,w):
 _,i=np.unique(p,return_inverse=True)
 a=np.bincount(i,w*h);b=np.bincount(i,w*~h)
 return a@(b.cumsum()-.5*b)/(a.sum()*b.sum())
def matched(xy,h):
 x=xy[:,5].astype(float)
 b=np.c_[np.linalg.norm(x[:,0]-x[:,1],axis=1)//2,x.mean(1)//4]
 _,idx=np.unique(b,axis=0,return_inverse=True);idx=idx.ravel()
 count=np.array([np.bincount(idx[h==z],minlength=idx.max()+1) for z in [False,True]])
 return count.min(0)[idx]/count[h.astype(int),idx]
def boot(x,n=10000):
 rng=np.random.default_rng(17)
 v=np.concatenate([x[rng.integers(0,len(x),(min(200,n-i),len(x)))].mean(1) for i in range(0,n,200)])
 return [float(z) for z in np.percentile(v,[2.5,97.5])]
def run():
 metrics=[];cost=[];aucrows=[];shifts=[];aligned={};effects=[];lines=[];per={};truth={};ref={};coverage={}
 for path in sorted((root/'data').glob('**/config.json')):
    d=path.parent;cfg=json.loads(path.read_text());m=json.loads((d/'probe.json').read_text())
    a=cfg['architecture'];k=cfg['kind'];seed=cfg['seed'];budget=d.relative_to(root/'data').parts[0]
    study=budget if budget!='ablation' else d.name
    record=dict(study=study,arch=a,model=k,seed=seed)
    assert (k,seed)==(m['kind'],m['seed'])
    log=[json.loads(z) for z in (d/'train.jsonl').read_text().splitlines()]
    assert [x['epoch'] for x in log]==list(range(1,1+cfg['epochs']))
    best=min((r for r in log if 'val_hit_fde' in r),key=lambda r:r['val_hit_fde'])
    rp=json.loads((d/'replay.json').read_text()) if (d/'replay.json').exists() else {}
    if rp:assert rp['sha256']==m['checkpoint_sha256']
    cost.append(dict(**record,n=cfg['n'],epochs=len(log),updates=len(log)*math.ceil((20000 if study.startswith('E5') else cfg['n'])/cfg['batch']),best_epoch=best['epoch'],validation_hit_fde=best['val_hit_fde'],training_hours=sum(x['seconds'] for x in log)/3600,peak_MiB=max(r['peak_MiB'] for r in log),evaluation_s=m['seconds'],inference_batch64_ms=rp.get('batch64_ms'),replay_max_abs=rp.get('max_abs_delta'),pred_rank=m['pred_rank'],pred_std=m['pred_std']))
    with gzip.open(d/'metrics.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    assert len(rows)==8000
    with np.load(d/'predictions.npz') as data:
     for split in ['id','fast']:
        gt=data[split+'_truth'];h=data[split+'_hit'];t=data[split+'_contact']
        assert h.sum()==1000
        if split in truth:assert np.array_equal(truth[split],gt)
        else:truth[split]=gt
        w=matched(gt,h)
        for bg in 'AB':
            r=[x for x in rows if x['split']==split and x['bg']==bg]
            vec=lambda key:np.array([float(z[key]) for z in r])
            assert np.array_equal(vec('id'),np.arange(2000)) and np.array_equal(vec('hit'),h)
            pred=data[split+'_'+bg+'_pred']
            e=np.linalg.norm(pred-gt[:,6:],axis=-1).mean(2)
            for xx,key in [(e.mean(1),'ade'),(e[:,-1],'fde'),(np.linalg.norm((pred[:,-1]-pred[:,-3]-gt[:,-1]+gt[:,-3])/2,axis=-1).mean(1),'velocity')]:
                assert np.allclose(xx,vec(key),atol=1e-5)
            for hit,mask in [(1,h),(0,~h)]:
                vals={key:float(vec(key)[mask].mean()) for key in ['fde','ade','velocity','loc','cv_fde','read_cv_fde','mlp_fde','real_fde','shuffled_fde','pred_speed','true_speed','shift','det_rate']}
                metrics.append(dict(**record,split=split,bg=bg,hit=hit,n=int(mask.sum()),**vals))
            for prefix in ['','static_','shuffled_','random_']:
                prob=vec(prefix+'prob');raw=auc(h,prob,np.ones(len(h)))
                assert abs(raw-m['classification'][split+'_'+bg][prefix+'auc'])<1e-6
                aucrows.append(dict(**record,split=split,bg=bg,probe=prefix.rstrip('_') or 'history',auc=raw,balanced_acc=((prob[h]>=.5).mean()+(prob[~h]<.5).mean())/2,matched_auc=auc(h,prob,w),matched_n=(w>0).sum()))
            if budget=='ablation':continue
            if bg=='B':
                shift=np.linalg.norm(pred[:,-1]-data[split+'_A_pred'][:,-1],axis=-1).mean(1)
                assert np.allclose(vec('shift'),shift,atol=1e-5)
                shifts.append(dict(**record,split=split,shift=shift.mean(),fde_A=ref['A'].mean(),fde_B=e[:,-1].mean(),delta=e[:,-1].mean()-ref['A'].mean()))
            else:ref['A']=e[:,-1]
            if split=='fast' and bg=='A':
                per[study,a,k,seed]=e[h,-1].astype(float)
                rel=np.arange(6,16)[None,:]-np.ceil(t[h,None])
                for off in range(-5,8):
                    z=e[h][rel==off].astype(float)
                    if len(z):aligned.setdefault((study,a,k,off),[]).append(z)
 for budget in ('scale100','scale50'):
  for a in ['gru','transformer']:
   for k1,k2 in [('J','P'),('W','P'),('Jplus','J'),('W','Jplus')]:
    seeds=[s for s in (17,29,43) if (budget,a,k1,s) in per and (budget,a,k2,s) in per]
    if not seeds:continue
    diffs=np.stack([per[budget,a,k1,s]-per[budget,a,k2,s] for s in seeds])
    lo,hi=boot(diffs.mean(0));effects.append(dict(study=budget,arch=a,contrast=k1+'-'+k2,seeds=' '.join(map(str,seeds)),mean=diffs.mean(),lo=lo,hi=hi,seed_sd=np.std(diffs.mean(1),ddof=1) if len(seeds)>1 else None))
 for (study,a,k,off),vs in aligned.items():
    z=np.mean(vs,axis=0);margin=1.96*z.std(ddof=1)/np.sqrt(len(z))
    lines.append(dict(study=study,arch=a,model=k,offset=off,n=len(z),seeds=len(vs),mean=z.mean(),lo=z.mean()-margin,hi=z.mean()+margin))
 for key,rows in [('scores',metrics),('resources',cost),('classification',aucrows),('background',shifts),('paired_ci',effects),('contact',lines)]:write(key,rows)
 for budget in ('scale100','scale50'):
    f,axes=plt.subplots(1,2,figsize=(11,4.1),sharey=True,layout='constrained')
    for ax,a in zip(axes,['gru','transformer']):
        for k,c in zip(kinds,palette):
            rr=sorted([v for v in lines if (v['study'],v['arch'],v['model'])==(budget,a,k)],key=lambda r:r['offset'])
            X=lambda name:[q[name] for q in rr]
            ax.fill_between(X('offset'),X('lo'),X('hi'),color=c,alpha=.18)
            ax.plot(X('offset'),X('mean'),'.-',color=c,label=k.replace('plus','+'))
        ax.set_xticks(X('offset'),[f'{u}\n{n}' for u,n in zip(X('offset'),X('n'))],fontsize=7)
        ax.axvline(0,ls=':',color='#222');ax.set_xlabel('Frame from first post-contact frame / sample count')
        ax.set_title(a.upper() if a=='gru' else a.title());ax.grid(axis='y',alpha=.25)
        ax.set_ylim(bottom=0);ax.legend(ncol=5,fontsize=8,frameon=False,loc='upper left',bbox_to_anchor=(0,1.01));ax.set_ylim(top=ax.get_ylim()[1]*1.08)
    axes[0].set_ylabel('Mean position error (px)')
    save(f,budget+'_contact')
    f,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained',sharey=True,sharex=True)
    for ax,a in zip(axes,['gru','transformer']):
        for k,c in zip(kinds,palette):
            rr=[v for v in shifts if (v['study'],v['arch'],v['model'],v['split'])==(budget,a,k,'fast')]
            ax.scatter([r['shift'] for r in rr],[r['fde_A'] for r in rr],s=60,ec=c,facecolors='none',label=k.replace('plus','+'))
            if rr:ax.scatter(np.mean([r['shift'] for r in rr]),np.mean([r['fde_A'] for r in rr]),s=22,c=c,marker='D')
        ax.set_xscale('log');ax.grid(alpha=.2);ax.set_xlabel('Mean shift after swapping background (px, log scale)');ax.set_title('GRU' if a=='gru' else 'Transformer')
        ax.legend(ncol=5,fontsize=8,frameon=False,loc='lower right');ax.set_ylim(0,19)
    axes[0].set_ylabel('High-speed FDE on background A (px)')
    save(f,budget+'_background')
 print('Validated',len(cost),'runs,',len(cost)*8000,'rows')
if __name__=='__main__':run()
