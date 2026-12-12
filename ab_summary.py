"""CPU-only A/B analysis. Run after ab_eval.py. SVG text converted to glyph paths."""
import argparse
import csv
import json
import os
from pathlib import Path
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

A={'P':1,'W2':2,'W5':5,'W':10,'W20':20,'W50':50,'W100':100}
B={'Bplain':'无加权','Bcolor':'颜色阈值','Boracle':'真实前景','Bmotion':'相邻帧差','Brandom':'错配掩码'}
SEEDS=(17,29,43)
DOMAINS=('fixed','random','transfer')
SPLITS=('id','fast')
FIELDS='fde ade velocity pred_speed true_speed velrate velratio prob fg_mae bg_mae mask_share mask_recall mask_iou mask_fg_weight'.split()
READOUT=['fde','ade','velocity','velrate','velratio']
NATIVE=['fg_mae','bg_mae','mask_share','mask_recall','mask_iou','mask_fg_weight']
COLORS=('#04786d','#bd5929')

def read_run(path,n):
    groups={(s,d):[] for s in SPLITS for d in DOMAINS}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            groups[r['split'],r['domain']].append([float(r[k]) for k in ['id','hit']+FIELDS])
    for key,v in groups.items():
        v.sort(key=lambda r:r[0])
        x=dict(zip(['id','hit']+FIELDS,np.asarray(v).T))
        if len(v)!=n or not np.array_equal(x['id'],np.arange(n)):
            raise ValueError(f'{path}, {key}: incomplete IDs')
        h=x['hit'].astype(bool)
        if h.sum()!=n//2 or not np.array_equal(h,x['hit']):
            raise ValueError(f'{path}, {key}: check label counts')
        x['hit']=h
        for name,a in x.items():
            expected=h if name in ('velrate','velratio') else np.ones(n,bool)
            if not np.array_equal(np.isfinite(a),expected):
                raise ValueError(f'{path}, {key}: invalid {name}')
        groups[key]=x
    for s in SPLITS:
        for name in NATIVE:
            if not np.array_equal(groups[s,'random'][name],groups[s,'transfer'][name]):
                raise ValueError(f'{path}: random and transfer must share native outputs')
    return groups

def load(root,n):
    data={}
    anchors={}
    codes=set()
    for k in [*A,*B]:
        for seed in SEEDS:
            path=root/f'{k}_{seed}'/'ab_metrics.csv'
            if not path.exists(): continue
            run=read_run(path,n)
            meta=path.with_name('ab_probe.json')
            if meta.exists():
                info=json.loads(meta.read_text())
                if (k,seed)!=(info['kind'],info['seed']):
                    raise ValueError(f'{path}: mismatched provenance')
                codes.add(json.dumps(info['code_sha256'],sort_keys=True))
            for (s,d),x in run.items():
                for key in ('hit','true_speed'):
                    ref=anchors.setdefault((s,key),x[key])
                    if not np.array_equal(ref,x[key]):
                        raise ValueError(f'{path}: mismatched scenes {s}/{d}/{key}')
            data.setdefault(k,{})[seed]=run
    if len(codes)>1: raise ValueError('Mixed evaluator hashes in ab_probe.json')
    return data

def auc(hit,prob):
    _,indices=np.unique(prob,return_inverse=True)
    pos=np.bincount(indices,hit.astype(float))
    neg=np.bincount(indices,(~hit).astype(float))
    return (pos@(neg.cumsum()-neg/2))/(pos.sum()*neg.sum())

def std(values):
    return np.std(values,ddof=1) if len(values)>1 else np.nan

def method(k):
    return dict(experiment='A' if k in A else 'B',model=k,weight=A.get(k,1 if k=='Bplain' else 10))

def summarize(data):
    single=[]; pooled=[]; migration=[]
    for k,runs in data.items():
        native='fixed' if k in A else 'random'
        for s in SPLITS:
            transfer=dict(**method(k),split=s,seeds=len(runs))
            for d in DOMAINS:
                rows=[]
                for seed,run in runs.items():
                    x=run[s,d]
                    h=x['hit']
                    metrics={'auc':auc(h,x['prob'])}
                    for name in FIELDS:
                        if name=='prob': continue
                        metrics[name]=x[name][h].mean()
                        if name not in ('velrate','velratio'):
                            metrics['miss_'+name]=x[name][~h].mean()
                    rows.append(metrics)
                    single.append(dict(**method(k),seed=seed,domain=d,split=s,n_hit=h.sum(),**metrics))
                agg=dict(**method(k),domain=d,split=s,primary=int(native==d),
                         seeds=len(runs),n_hit=h.sum(),n_miss=(~h).sum())
                for name in rows[0]:
                    values=[r[name] for r in rows]
                    agg[name]=np.mean(values)
                    agg[name+'_sd']=std(values)
                pooled.append(agg)
                for name in ('fde','velocity','velrate','auc','fg_mae'):
                    transfer[d+'_'+name]=agg[name]
            for name in ('fde','velocity','velrate','auc'):
                for d in ('fixed','random'):
                    transfer['transfer_minus_'+d+'_'+name]=transfer['transfer_'+name]-transfer[d+'_'+name]
            migration.append(transfer)
    return single,pooled,migration

def comparisons(data):
    # Anchor A to 1x and 10x. Contrast mask sources to plain, color and oracle in B.
    for group,refs,d in [(A,('P','W'),'fixed'),(B,('Bplain','Bcolor','Boracle'),'random')]:
        seen=set()
        for y in refs:
            for x in group:
                if x==y or (y,x) in seen or x not in data or y not in data: continue
                seen.add((x,y))
                yield x,d,y,d
    for k in data:
        for d in ('fixed','random'):
            yield k,'transfer',k,d

def contrasts(data):
    # Each array has axes [paired seeds, independent trajectories].
    rows=[]; diffs=[]
    for x,dx,y,dy in comparisons(data):
        seeds=sorted(set(data[x])&set(data[y]))
        if not seeds: continue
        for s in SPLITS:
            hit=data[x][seeds[0]][s,dx]['hit']
            for metric in READOUT+(['fg_mae','bg_mae'] if x!=y else [])+['miss_fde']:
                key='fde' if metric=='miss_fde' else metric
                mask=~hit if metric=='miss_fde' else hit
                diff=np.stack([(data[x][i][s,dx][key]-data[y][i][s,dy][key])[mask] for i in seeds])
                byseed=dict(zip(seeds,diff.mean(1)))
                row=dict(experiment=('transfer' if x==y else 'A' if x in A else 'B'),
                         lhs=x,lhs_domain=dx,rhs=y,rhs_domain=dy,split=s,metric=metric,
                         n=mask.sum(),seeds=len(seeds),delta=diff.mean(),seed_sd=std(list(byseed.values())),
                         **{'seed_'+str(i):byseed.get(i,np.nan) for i in SEEDS})
                rows.append(row)
                diffs.append(diff)
    return rows,diffs

def bootstrap(rows,diffs,rep):
    # Use a common scene resample across paired models, domains and seeds.
    # In the crossed version draw seeds independently of scene IDs, with replacement.
    # A single seed cannot estimate between-training variability.
    for size in range(1,4):
        # Keep completed contrasts reproducible when other runs later arrive.
        scene_rng=np.random.default_rng(8726)
        seed_rng=np.random.default_rng(8727)
        idx=[i for i,a in enumerate(diffs) if len(a)==size]
        if not idx: continue
        matrix=np.stack([diffs[i] for i in idx]) # contrasts x seeds x scenes
        n=matrix.shape[2]
        flat=np.ascontiguousarray(matrix.reshape(-1,n).T)
        fixed=np.empty((rep,len(idx)))
        crossed=np.empty_like(fixed)
        for start in range(0,rep,128):
            count=min(128,rep-start)
            ids=scene_rng.integers(n,size=(count,n))+np.arange(count)[:,None]*n
            freq=np.bincount(ids.ravel(),minlength=count*n).reshape(count,n)/n
            means=(freq@flat).reshape(count,len(idx),size)
            fixed[start:start+count]=means.mean(2)
            if size>1:
                seed_ids=seed_rng.integers(size,size=(count,1,size))
                crossed[start:start+count]=np.take_along_axis(means,seed_ids,axis=2).mean(2)
        cil,cih=np.percentile(fixed,[2.5,97.5],axis=0)
        if size>1: lo,hi=np.percentile(crossed,[2.5,97.5],axis=0)
        for j,i in enumerate(idx):
            rows[i].update(scene_lo=cil[j],scene_hi=cih[j],cross_lo=lo[j] if size>1 else np.nan,
                           cross_hi=hi[j] if size>1 else np.nan,reps=rep)

def export(path,rows):
    if not rows: return
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def theme():
    mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':8.0,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                         'axes.edgecolor':'#AAB5BC','axes.linewidth':.55,'axes.unicode_minus':False,
                         'axes.labelcolor':'#293944','text.color':'#182934','xtick.color':'#354751',
                         'ytick.color':'#354751','xtick.major.size':2.5,'ytick.major.size':0,
                         'legend.frameon':False,'legend.fontsize':7.6,'svg.fonttype':'path','svg.hashsalt':'ab-2026'})

def grid(ax):
    ax.grid(axis='y',linewidth=.6,color='#DFE5E9')
    ax.set_axisbelow(True)

def values(single,k,s,key):
    return np.array([r[key] for r in single if r['model']==k and r['split']==s and
                     r['domain']==('fixed' if k in A else 'random')])

def export_fig(fig,path):
    fig.savefig(path,metadata={'Date':None},facecolor='white')
    plt.close(fig)

def dose(available,single,out):
    fig=plt.figure(figsize=(7,2.48))
    left=fig.add_axes([.075,.195,.392,.65])
    top=fig.add_axes([.588,.595,.39,.25])
    bottom=fig.add_axes([.588,.195,.39,.25])
    grid(left); grid(top); grid(bottom)
    x=np.array([A[k] for k in available])
    for ax,s,key,c,label,marker in (
            (left,'id','fde',COLORS[0],'常速','o'),(left,'fast','fde',COLORS[1],'高速','s'),
            (top,'fast','fg_mae','#3768A1','前景','o'),(bottom,'fast','bg_mae','#71518D','背景','s')):
        y=[values(single,k,s,key) for k in available]
        ax.plot(x,[v.mean() for v in y],marker=marker,ms=3.4,lw=1.3,c=c,label=label,zorder=4)
        for xi,v in zip(x,y):
            ax.scatter([xi]*len(v),v,s=9,marker=marker,facecolors='white',edgecolors=c,lw=.65,zorder=3)
        ax.set_xscale('log')
        ax.set_xticks(list(A.values()),[str(i) for i in A.values()])
        ax.minorticks_off()
        ax.set_xlim(.82,122)
    left.set_ylabel('碰撞末帧误差（像素）',labelpad=3)
    left.set_ylim(bottom=0)
    left.yaxis.set_major_locator(MaxNLocator(5))
    left.legend(loc='upper right',ncol=2,handlelength=1.35,borderpad=.15,columnspacing=.75,handletextpad=.45)
    for ax in (left,bottom): ax.set_xlabel('前景损失权重',labelpad=2)
    top.tick_params(labelbottom=False)
    for ax,title in ((top,'前景'),(bottom,'背景')):
        ax.set_ylabel(title,labelpad=3)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.margins(y=.19)
    fig.text(.075,.923,'(a)  权重与位置预测',size=8.8)
    fig.text(.588,.923,'(b)  高速碰撞末帧 RGB 绝对误差',size=8.8)
    export_fig(fig,out/'ab_a.svg')

def masks(available,single,out):
    fig=plt.figure(figsize=(7,2.48))
    left=fig.add_axes([.072,.193,.398,.594])
    right=fig.add_axes([.579,.193,.400,.594])
    x=np.arange(len(available))
    for ax in [left,right]:
        grid(ax)
        ax.set_xticks(x,[B[k] for k in available],fontsize=7.3)
        ax.set_xlim(-.5,len(available)-.5)
        ax.tick_params(axis='x',pad=5)
    for i,(s,label,marker,col,key) in enumerate(zip(SPLITS,['常速','高速'],['o','s'],COLORS,['mask_recall','mask_fg_weight'])):
        y=[values(single,k,s,'fde') for k in available]
        pos=x+(.14 if i else -.14)
        for xi,v in zip(pos,y):
            left.scatter([xi]*len(v),v,s=10,marker=marker,facecolors='white',edgecolors=col,lw=.7,zorder=2)
        left.scatter(pos,[v.mean() for v in y],s=18,marker=marker,label=label,color=col,zorder=3)
        right.bar(x+(.175 if i else -.175),[values(single,k,'fast',key).mean() for k in available],
                  width=.32,color=['#3768A1','#B58A35'][i],label=['掩码召回率','真实前景权重占比'][i])
    left.set_ylabel('碰撞末帧误差（像素）',labelpad=3)
    left.set_ylim(bottom=0)
    left.yaxis.set_major_locator(MaxNLocator(5))
    right.set_ylim(0,1.03)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (left,right):
        ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1.015),handlelength=1,
                  columnspacing=1,borderaxespad=0,borderpad=.1,handletextpad=.45)
    fig.text(.072,.933,'(a)  随机配色下的位置预测',size=8.8)
    fig.text(.579,.933,'(b)  高速碰撞的掩码诊断',size=8.8)
    export_fig(fig,out/'ab_b.svg')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/ab'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--n',type=int,default=2000)
    parser.add_argument('--reps',type=int,default=10000)
    a=parser.parse_args()
    if a.n<2 or a.n%2 or a.reps<1: parser.error('Need a positive even n and positive reps')
    data=load(a.root,a.n)
    if not data: parser.error('No completed ab_metrics.csv files')
    single,pooled,migration=summarize(data)
    rows,diffs=contrasts(data)
    bootstrap(rows,diffs,a.reps)
    a.out.mkdir(exist_ok=True,parents=True)
    for key,table in [('seed',single),('summary',pooled),('transfer',migration),('effects',rows)]:
        export(a.out/f'ab_{key}.csv',table)
    theme()
    for fn,group in [(dose,A),(masks,B)]:
        available=[k for k in group if k in data]
        if available: fn(available,single,a.out)
    print('Seed coverage:',{k:list(v) for k,v in data.items()})
    print('Paired contrasts:',len(rows),'replicates:',a.reps)

if __name__=='__main__':
    main()
