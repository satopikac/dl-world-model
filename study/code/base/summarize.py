"""Summarize full or in-progress collision experiments. Requires numpy and matplotlib, CPU only."""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from trajectories import scene

KINDS = ('P','W','A','J','Jplus')
NAME = dict(zip(KINDS, ('P','W','A','J','J+')))
COLORS = dict(zip(KINDS, ('#D14D32','#AF6502','#6C56AE','#1465AB','#008570')))
SEEDS = (17,29,43)
SPLITS = ('id','fast')
VIEWS = ('A','B')
STEPS = np.arange(6,16)
ERRORS = ['err'+str(i) for i in STEPS]
KEYS = ('loc ade fde velocity shift cv_fde read_cv_fde center_fde last_fde '
        'real_fde mlp_fde pred_speed true_speed det_rate native_fde shuffled_fde').split()
PREFIXES = ('','static_','random_','shuffled_')
FIELDS = ['id','hit','contact'] + [p+'prob' for p in PREFIXES] + KEYS + ERRORS

def write(path,rows):
    if not rows:
        return
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def fmt(value,digits=2):
    return f'{value:.{digits}f}' if np.isfinite(value) else '—'

def mean(a):
    a=np.asarray(a)
    valid=np.isfinite(a)
    return float(a[valid].mean()) if valid.any() else np.nan

def sd(a):
    return np.std(a,ddof=1) if len(a)>1 else np.nan

def load(path,n):
    # Sort before pairing; a row index in the CSV need not identify a physical scene.
    groups={(s,b):[] for s in SPLITS for b in VIEWS}
    with (path/'metrics.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            groups[r['split'],r['bg']].append([float(r[k] or 'nan') for k in FIELDS])
    for (s,b),rows in groups.items():
        if len(rows)!=n:
            raise ValueError(f'{path}: {s}/{b} expected {n} rows, got {len(rows)}')
        rows.sort(key=lambda row:row[0])
        d=dict(zip(FIELDS,np.asarray(rows).T))
        for key,v in d.items():
            if key not in ('contact','det_rate','native_fde') and not np.isfinite(v).all():
                raise ValueError(f'{path}: non-finite {key}')
        if not np.array_equal(d['id'],np.arange(n)) or not np.isin(d['hit'],[0,1]).all():
            raise ValueError(f'{path}: invalid ids or labels')
        d['hit']=d['hit'].astype(bool)
        d['err']=np.stack([d[k] for k in ERRORS],1)
        if not (np.allclose(d['fde'],d['err15'],atol=1e-5)
                and np.allclose(d['ade'],d['err'].mean(1),atol=1e-5)):
            raise ValueError(f'{path}: raw step errors disagree with FDE/ADE')
        groups[s,b]=d
    return groups

def geometry(split,n,smoke=False):
    # Replay exact generator ordering to cross-check pairing and audit the static cue.
    rng=random.Random((203 if smoke else 103)+int(split=='fast'))
    h=[True,False]*(n//2)
    rng.shuffle(h)
    scenes=[scene(rng,split=='fast',hit) for hit in h]
    contact=np.asarray([r['contact'] if r['hit'] else np.nan for r in scenes])
    p=np.array([r['xy'][5] for r in scenes]).reshape(n,2,2)
    distance=np.linalg.norm(p[:,0]-p[:,1],axis=1)
    # Coarsened exact matching, two-pixel distances and 4x4-pixel center bins.
    bins=np.c_[distance//2,p.mean(1)//4]
    _,idx=np.unique(bins,axis=0,return_inverse=True)
    h=np.array(h)
    counts=np.stack([np.bincount(idx[~h],minlength=idx.max()+1),
                     np.bincount(idx[h],minlength=idx.max()+1)])
    weights=counts.min(0)[idx]/counts[h.astype(int),idx]
    return h,contact,weights

def auc(pos,prob,w=None):
    # Weighted Mann-Whitney statistic, splitting ties equally.
    if w is None: w=np.ones(len(pos))
    _,idx=np.unique(prob,return_inverse=True)
    a=np.bincount(idx,w*pos)
    b=np.bincount(idx,w*~pos)
    denom=a.sum()*b.sum()
    return (a@(b.cumsum()-.5*b))/denom if denom else np.nan

def bootstrap(diff):
    # Average paired seeds first. Resample whole scenes in memory-bounded blocks.
    rng=np.random.default_rng(3713)
    x=diff.mean(0)
    samples=np.empty(10000)
    for i in range(0,len(samples),250):
        samples[i:i+250]=x[rng.integers(len(x),size=(250,len(x)))].mean(1)
    return np.percentile(samples,[2.5,97.5])

def summary(data,geo):
    allrows,diag=[],[]
    for k,models in data.items():
        for seed,run in models.items():
            for (s,b),d in run.items():
                h,c,w=geo[s]
                if not (np.array_equal(h,d['hit']) and np.allclose(c[h],d['contact'][h],atol=1e-4)):
                    raise ValueError(f'Incompatible trajectory order: {k} {seed} {s} {b}')
                info=dict(model=k,seed=seed,split=s,bg=b)
                for mask,hit in [(h,1),(~h,0)]:
                    row={key:mean(d[key][mask]) for key in KEYS}
                    row['n_detected']=np.isfinite(d['native_fde'][mask]).sum()
                    allrows.append(dict(**info,hit=hit,n=mask.sum(),**row))
                row=dict(**info,shared_n=int((w>0).sum()))
                for pre in PREFIXES:
                    p=d[pre+'prob']
                    row[pre+'auc']=auc(h,p)
                    row[pre+'balanced_acc']=.5*((p[h]>=.5).mean()+(p[~h]<.5).mean())
                    row[pre+'matched_auc']=auc(h,p,w)
                diag.append(row)
    return allrows,diag

def effects(data,geo):
    rows=[]
    def compare(name,lhs,rhs,s,b,mask,key):
        shared=sorted(set(data.get(lhs,{})) & set(data.get(rhs,{})))
        if not shared: return
        values=np.stack([data[lhs][i][s,b][key][mask]-data[rhs][i][s,b][key][mask] for i in shared])
        lo,hi=bootstrap(values)
        per=dict(zip(shared,values.mean(1)))
        rows.append(dict(contrast=name,split=s,bg=b,metric=key,n=mask.sum(),seeds=len(shared),
                         delta=values.mean(),lower=lo,upper=hi,seed_sd=sd(list(per.values())),
                         **{'seed_'+str(i):per.get(i,np.nan) for i in SEEDS}))
    h=geo['fast'][0]
    compare('J-P','J','P','fast','A',h,'fde')
    compare('W-P','W','P','fast','A',h,'fde')
    compare('J-W','J','W','fast','A',h,'fde')
    for s in SPLITS:
        compare('Jplus-J','Jplus','J',s,'B',np.ones_like(h),'shift')
        compare('Jplus-J','Jplus','J',s,'A',np.ones_like(h),'fde')
    return rows

def style():
    for name in ('Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'):
        if any(f.name==name for f in font_manager.fontManager.ttflist):
            plt.rcParams['font.family']=name
            break
    plt.rcParams.update({'axes.unicode_minus':False, 'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#A4B4C1','text.color':'#152F47',
                         'axes.labelcolor':'#425C71','xtick.color':'#425C71',
                         'ytick.color':'#425C71','font.size':11,'legend.frameon':False})

def save(fig,path):
    fig.savefig(path,dpi=165,bbox_inches='tight',pad_inches=.25,facecolor='white')
    plt.close(fig)

def aligned(data,geo,out):
    h,contact,_=geo['fast']
    rel=STEPS[None,:]-np.ceil(contact[h,None]).astype(int)
    ticks,counts=np.unique(rel,return_counts=True)
    rows=[]
    fig,ax=plt.subplots(figsize=(11,4.9))
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E6EDF2')
    ax.axvline(0,ls=':',lw=1.6,color='#526578')
    for k,runs in data.items():
        err=np.mean([d['fast','A']['err'][h] for d in runs.values()],0)
        avg=[]; ci=[]
        for tick in ticks:
            v=err[rel==tick]
            avg.append(v.mean())
            ci.append(1.96*sd(v)/np.sqrt(len(v)))
            rows.append(dict(model=k,tau=tick,scenes=len(v),seeds=len(runs),error=v.mean(),ci_half=ci[-1]))
        avg=np.array(avg)
        ax.plot(ticks,avg,marker='o',markersize=4,lw=2,label=NAME[k],color=COLORS[k])
        ax.fill_between(ticks,avg-ci,avg+ci,alpha=.09,color=COLORS[k])
    ax.set_xticks(ticks,[f'{i}\n({n})' for i,n in zip(ticks,counts)])
    ax.set_xlabel('相对接触时刻（帧）  ·  下方括号内为有效轨迹数')
    ax.set_ylabel('球心误差（像素）')
    ax.set_title('高速碰撞  /  常规背景     首个接触后采样帧记为 0',loc='left',pad=17)
    ax.legend(ncol=len(data),loc='upper left')
    ax.set_ylim(bottom=0)
    save(fig,out/'contact.png')
    write(out/'contact.csv',rows)

def comparison(data,geo,out):
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.25,1]})
    x=np.arange(4)
    shifts=np.linspace(-.27,.27,len(data)) if len(data)>1 else [0]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E6EDF2')
    ax,bx=axes
    for off,(k,runs) in zip(shifts,data.items()):
        points=np.array([[r[s,b]['fde'][geo[s][0]].mean() for s in SPLITS for b in VIEWS] for r in runs.values()])
        ax.scatter(np.tile(x+off,len(runs)),points.ravel(),edgecolor=COLORS[k],facecolors='none',s=26,alpha=.7)
        ax.scatter(x+off,points.mean(0),color=COLORS[k],marker='_',s=135,lw=2.6,label=NAME[k])
        spread=[r['fast','B']['shift'].mean() for r in runs.values()]
        accuracy=[r['fast','A']['fde'].mean() for r in runs.values()]
        bx.scatter(spread,accuracy,s=32,edgecolor=COLORS[k],facecolors='none')
        bx.scatter(np.mean(spread),np.mean(accuracy),marker='D',color=COLORS[k],s=46,label=NAME[k])
    ax.set_xticks(x,['常速 A','常速 B','高速 A','高速 B'])
    ax.set_ylabel('末帧误差（像素）')
    ax.set_title('碰撞场景  /  短线为种子均值',loc='left',pad=14)
    bx.set_title('高速全部场景  /  菱形为种子均值',loc='left',pad=14)
    bx.set_xlabel('换背景后的末位置偏移（像素）')
    bx.set_ylabel('常规背景末帧误差（像素）')
    fig.subplots_adjust(wspace=.24)
    fig.legend(*bx.get_legend_handles_labels(),ncol=len(data),loc='upper center',bbox_to_anchor=(.5,1.11))
    save(fig,out/'compare.png')

def training(root,data,out):
    logs={}
    for k,runs in data.items():
        for seed in runs:
            path=root/f'{k}_{seed}'/'train.jsonl'
            if path.exists():
                for line in path.read_text().splitlines():
                    row=json.loads(line)
                    logs.setdefault(row['stage'],{}).setdefault(seed,[]).append(row)
    if not logs:
        return False
    names={'P':'P   全图 L1','W':'W   前景加权 L1','ae':'A   单帧自编码',
           'A':'A   冻结后的动力学','J':'J   联合表征','Jplus':'J+   背景一致性'}
    stages=[k for k in names if k in logs]
    cols=min(3,len(stages))
    rows=math.ceil(len(stages)/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(4.2*cols,3.2*rows),squeeze=False)
    handles={}
    for ax,stage in zip(axes.flat,stages):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E6EDF2')
        ax.set_title(names[stage],loc='left',fontsize=12,pad=11)
        for seed,records in logs[stage].items():
            x=[r['epoch'] for r in records]
            y=[r['loss'] for r in records]
            line,=ax.plot(x,y,lw=1.7,marker='.' if len(x)<10 else None,
                          color=('#1465AB','#D14D32','#008570')[SEEDS.index(seed)],label=str(seed))
            handles[seed]=line
        if stage!='ae':
            for prev,r in zip(records,records[1:]):
                if r['h']!=prev['h']:
                    ax.axvline(r['epoch']-.5,c='#63758A',ls=':',lw=1.1)
        ax.set_xticks(sorted(set(np.linspace(x[0],x[-1],min(len(x),5)).round().astype(int))))
        ax.set_xlabel('训练轮次')
    for ax in list(axes.flat)[len(stages):]:
        ax.axis('off')
    fig.subplots_adjust(wspace=.36,hspace=.56)
    fig.legend(handles=[handles[i] for i in sorted(handles)],ncol=len(handles),
               loc='upper center',bbox_to_anchor=(.5,1.04 if rows>1 else 1.15))
    save(fig,out/'training.png')
    return True

def resources(path,k,i):
    def obj(name):
        file=path/name
        return json.loads(file.read_text(encoding='utf-8-sig')) if file.exists() else {}
    cfg=obj('config.json')
    probe=obj('probe.json')
    log=path/'train.jsonl'
    records=[json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    if cfg and (cfg['seed']!=i or cfg['kind']!=k or
                [r['epoch'] for r in records]!=list(range(1,cfg['epochs']+1))):
        raise ValueError(f'Check configuration and completed epochs: {path}')
    if any(not np.isfinite(r['loss']) for r in records):
        raise ValueError(f'Non-finite loss in {path}')
    if probe and (probe['kind']!=k or probe['seed']!=i):
        raise ValueError(f'Check probe model and seed: {path}')
    row=dict(model=k,seed=i,gpu=cfg.get('gpu',''),n=cfg.get('n',0),batch=cfg.get('batch',0),
             smoke=probe.get('smoke',False),evaluation_seconds=probe.get('seconds',np.nan),
             epochs=len(records),seconds=sum(x['seconds'] for x in records) if records else np.nan,
             peak_MiB=max((x['peak_MiB'] for x in records),default=np.nan))
    for key in ['rank','pred_rank','std','pred_std']:
        row[key]=probe.get(key,np.nan)
    for key in ('train.py','pilot.py','trajectories.py'):
        row[key]=cfg.get(key,'')
    row['evaluation_sha256']=probe.get('evaluation_sha256','')
    row['checkpoint_sha256']=probe.get('checkpoint_sha256','')
    return row

def build_report(out,data,geo,tests,diag,resource,n,has_logs):
    lines=[]
    def p(s=''):
        lines.extend([s,''])
    def table(head,rows):
        lines.append('| '+' | '.join(head)+' |')
        lines.append('|'+'---|'*len(head))
        for row in rows:
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    def avg(k,key,s='fast',b='A',hit=True):
        return mean([mean(r[s,b][key][geo[s][0]==hit]) for r in data[k].values()])
    def rowavg(rows,key):
        return mean([r[key] for r in rows])
    full=all(set(data.get(k,{}))==set(SEEDS) for k in KINDS)
    paired=next((r for r in tests if r['contrast']=='J-P'),None)
    p('# 碰撞前六帧能告诉模型多少？')
    p('## 像素预测与潜空间预测的双球外推实验')
    if resource[0]['smoke']:
        p('**流程自检**　输入来自开发集小样本，仅检查脚本运行，禁止用作正式测试结论。')
    if not full:
        p('**阶段性结果**　训练或评测尚未全部覆盖五个模型和三个种子。汇总表按各自已完成的种子平均，模型差值仅使用配对种子。')
    p(f'本次纳入 {len(resource)} 个模型实例。常速和高速各有 {n:,} 条独立轨迹，各半发生碰撞。每条轨迹分别渲染成平滑灰度背景 A 和条纹背景 B。'
      '两球等质量、半径 4 像素。模型只观察第 0 到 5 帧，自由递推到第 15 帧。碰撞发生在输入窗口之后。')
    p('### 1　高速碰撞中的末帧位置')
    if paired:
        r=paired
        if r['seeds']<len(SEEDS):
            conclusion='配对种子未齐，此项仅作进度检查。'
        elif resource[0]['smoke']:
            conclusion='仅流程自检，不检验 H1。'
        elif r['upper']<0:
            conclusion='区间上界低于零，支持 H1。'
        elif r['lower']>0:
            conclusion='区间下界大于零，方向与 H1 相反。'
        else:
            conclusion='区间包含零，证据不足以支持 H1。'
        p(f"主比较采用高速 A 的 {r['n']:,} 条碰撞轨迹。**J 减 P 的末帧误差为 {r['delta']:+.3f} 像素**，"
          f"配对 95% 区间为 [{r['lower']:+.3f}, {r['upper']:+.3f}]。{conclusion}")
    else:
        p('当前没有相同种子的 J 和 P 结果，暂不判断 H1。')
    p('P 使用全图像素 L1，W 将前景像素的权重提高到 10，A 先训练自编码器再冻结编码器，J 联合学习表征与动力学，J+ 额外约束同轨迹两种背景下的预测一致。')
    p('主表前四列为碰撞样本的末帧误差 FDE。最后三列分别为高速 A 未碰撞 FDE、高速 A 碰撞的末三帧速度向量误差与真实帧定位误差。位置单位为像素，速度单位为像素/帧。')
    table(['模型','常速 A','常速 B','高速 A','高速 B','未碰撞','速度误差','定位误差'],
          [[NAME[k],*[fmt(avg(k,'fde',s,b)) for s in SPLITS for b in VIEWS],
            fmt(avg(k,'fde',hit=False)),fmt(avg(k,'velocity')),fmt(avg(k,'loc'))] for k in data])
    k0=next(iter(data))
    p('简单参照有助于判断运动外推难度。高速 A 碰撞时，'
      f"固定中心、保持最后真值位置、真值匀速外推的 FDE 依次为 {fmt(avg(k0,'center_fde'))}、"
      f"{fmt(avg(k0,'last_fde'))}、{fmt(avg(k0,'cv_fde'))}。"
      f"未碰撞时真值匀速外推 FDE 为 {fmt(avg(k0,'cv_fde',hit=False),5)}。只有后两项直接使用真实历史坐标。")
    p('![分布变化、不同种子与换背景偏移](compare.png)')
    p('### 2　碰撞响应与碰撞特异性')
    p('![高速碰撞时间对齐的误差](contact.png)')
    p('按连续接触时刻向上取整后对齐。阴影为种子均值上按轨迹计算的逐点正态近似 95% 区间。'
      '曲线两端只有部分轨迹可用，横轴标明各点样本数。')
    shared=sorted(set(data.get('P',{}))&set(data.get('J',{})))
    if shared:
        h,c,_=geo['fast']
        before=STEPS[None,:]<np.ceil(c[h,None])
        diff=np.mean([data['P'][i]['fast','A']['err']-data['J'][i]['fast','A']['err'] for i in shared],0)
        def segment(mask):
            return ((diff[h]*mask).sum(1)/mask.sum(1)).mean()
        pre,post=segment(before),segment(~before)
        hit,gap=diff[h,-1].mean(),diff[~h,-1].mean()
        p(f'高速 A 场景按 P 减 J 计算。碰撞前平均差 {pre:+.3f}，接触后 {post:+.3f}。'
          f'末帧碰撞组差值 {hit:+.3f}，未碰撞组 {gap:+.3f}，差中差 {hit-gap:+.3f} 像素。'
          '各轨迹在接触前后分别取平均，再按轨迹等权合并。')
        p(('接触后的差值更大，且碰撞组末帧差值高于未碰撞组。' if post>pre and hit>gap
           else '两项方向条件没有同时满足，H2 未得到一致支持。')+
          '这项探索性检查受两组冲击参数不同和预测跨度变化影响，无法将差异单独归因于碰撞规律。')
    p('高速 A 碰撞的出射运动与基线如下。静止预测的速度向量误差等于真实速率。读出匀速使用最后两个观察帧的估计位置。')
    table(['模型','ADE','预测速率','真实速率','速度误差','读出匀速 FDE'],
          [[NAME[k],*[fmt(avg(k,x)) for x in ('ade','pred_speed','true_speed','velocity','read_cv_fde')]] for k in data])
    p('### 3　背景一致性与前景权重')
    p('换背景偏移是两种背景对应的末帧预测位置之间的距离。误差增量按 FDE(B) 减 FDE(A) 计算。以下各项均包括碰撞与未碰撞轨迹。')
    background=[]
    for k,runs in data.items():
        values=[]
        for s in SPLITS:
            values.extend([fmt(mean([r[s,'B']['shift'].mean() for r in runs.values()]),3),
                           fmt(mean([(r[s,'B']['fde']-r[s,'A']['fde']).mean() for r in runs.values()]),3)])
        background.append([NAME[k]]+values)
    table(['模型','常速偏移','常速误差增量','高速偏移','高速误差增量'],background)
    plus=[r for r in tests if r['contrast']=='Jplus-J']
    if plus:
        a,b,c,_=[r['delta'] for r in plus]
        p(f'J+ 相对 J 的背景偏移变化在常速为 {a:+.3f}，高速为 {c:+.3f} 像素。常速 A 位置误差变化 {b:+.3f} 像素，'
          +('在预设的 0.5 像素退化容限内。' if b<=.5 else '超过预设的 0.5 像素退化容限。')
          +'上述为 H3 的点估计检查。若不同场景的预测趋同，偏移也可能降低，应结合绝对误差和预测特征方差解读。')
    if any(r['contrast']=='W-P' for r in tests):
        fg=next(r for r in tests if r['contrast']=='W-P')
        p(f"高速 A 碰撞时，前景加权 W 相对全图 P 的 FDE 变化为 {fg['delta']:+.3f} 像素。"
          '还需结合下表中的双球检出率判断原生像素生成质量。')
    p('### 4　冻结读出与静态捷径')
    p('开发实验中，像素预测器的隐藏向量与真实帧编码分布不一致。正式主读出改为在独立 probe 集上用各模型预测向量拟合共享各时间步的岭回归。'
      '所有模型冻结，用同一类映射回归两球坐标。训练主干时不使用坐标标签，拟合读出器时使用。原方案用真实帧拟合后直接迁移至预测向量，保留为敏感性诊断。')
    p('以下为高速 A 碰撞 FDE。原生检出率表示解码器末帧中可同时识别两球的比例。原生误差仅对检出成功的样本统计，各有效种子等权。破折号表示不适用或无有效样本。')
    table(['模型','预测岭回归','预测 MLP','真实帧迁移','双球检出率','原生误差'],
          [[NAME[k],fmt(avg(k,'fde')),fmt(avg(k,'mlp_fde')),fmt(avg(k,'real_fde')),
            f"{avg(k,'det_rate'):.1%}" if np.isfinite(avg(k,'det_rate')) else '—',fmt(avg(k,'native_fde'))] for k in data])
    p('高速 A 全部场景，用冻结 GRU 和最后单帧分别判断未来是否碰撞。平衡准确率使用 0.5 阈值。'
      '在第 5 帧按球心距离每 2 像素、质心位置每 4 × 4 像素分箱。共享分箱内两类各按较少类别的数量加权，'
      f"保留 {(geo['fast'][2]>0).sum():,} 条轨迹的非零权重。匹配后 AUROC 用来检查模型是否依赖静态几何线索。")
    rows=[]
    for k in data:
        records=[r for r in diag if r['model']==k and r['split']=='fast' and r['bg']=='A']
        rows.append([NAME[k]]+[fmt(rowavg(records,x),3) for x in ('auc','balanced_acc','static_auc','matched_auc','static_matched_auc')])
    table(['模型','GRU AUROC','平衡准确率','单帧 AUROC','匹配 GRU','匹配单帧'],rows)
    table(['模型','随机骨干 AUROC','洗牌分类 AUROC','洗牌坐标 FDE'],
          [[NAME[k],*[fmt(rowavg([r for r in diag if r['model']==k and r['split']=='fast' and r['bg']=='A'],x),3)
                     for x in ('random_auc','shuffled_auc')],fmt(avg(k,'shuffled_fde'))] for k in data])
    p('洗牌对照在拟合读出器时随机打乱轨迹对应的标签，分类覆盖高速 A 全集，坐标 FDE 只用高速 A 碰撞组。')
    p('碰撞可以由历史相对位置与相对速度推断。分类成绩不能单独证明预测器掌握碰撞后的速度变化。匹配也无法排除分箱内较细的几何差异。')
    p('### 5　配对统计与资源记录')
    p('先计算每条轨迹在相同训练种子下的模型差值，再跨配对种子平均。按完整轨迹有放回抽样 10,000 次，取 2.5% 与 97.5% 分位点。'
      '区间仅反映给定种子下的场景变异。种子标准差按各次整组均值差计算。只有高速 A 碰撞 J−P 为主比较，其余区间均为探索性结果。')
    if tests:
        table(['差值','条件','指标','均值','95% 区间','17','29','43','种子标准差'],
              [[r['contrast'].replace('Jplus','J+'),('常速' if r['split']=='id' else '高速')+r['bg']+
                (' 全部' if r['n']==n else ' 碰撞'),r['metric'],fmt(r['delta'],3),
                f"[{r['lower']:.3f}, {r['upper']:.3f}]",*[fmt(r['seed_'+str(i)],3) for i in SEEDS],fmt(r['seed_sd'],3)] for r in tests])
    rows=[]
    for k,runs in data.items():
        records=[r for r in resource if r['model']==k]
        rows.append([NAME[k],', '.join(map(str,runs)),*[fmt(rowavg(records,x),3) for x in ('rank','pred_rank','std','pred_std')],
                     fmt(rowavg(records,'seconds')/60,1),fmt(max(r['peak_MiB'] for r in records),0)])
    table(['模型','种子','编码有效秩','预测有效秩','编码标准差','预测标准差','分钟/次','峰值 MiB'],rows)
    r=resource[0]
    if r['epochs']:
        p(f"训练设备 {r['gpu']}。每次使用 {r['n']:,} 条训练轨迹，批量 {r['batch']}，共 {r['epochs']} 轮。"
          f"已纳入的训练日志合计 {sum(x['seconds'] for x in resource)/3600:.2f} 小时，未计评测和存盘。"
          '峰值取 PyTorch 已分配显存的最大值。有效秩基于协方差谱熵。')
    if has_logs:
        p('![按模型和阶段拆分的训练损失](training.png)')
        p('每条线代表一个训练种子，虚线标记日志中的预测跨度变化。纵轴为各阶段独立的训练目标，数值大小不用于跨模型排名。')
    p('**适用范围**　模型使用固定颜色身份，场景仅包含两个等质量圆盘、至多一次弹性碰撞。高速轨迹受越界拒绝采样影响，'
      '还可能伴随初始位置等分布变化。不同训练方案同时改变解码、正则或冻结策略，结论限于这些训练方案和当前数据。')
    p('[各组指标](summary.csv) · [分类及匹配](diagnostics.csv) · [接触时间曲线](contact.csv) · [资源与表征](resources.csv)'
      +(' · [配对统计](effects.csv)' if tests else ''))
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('runs/main'))
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--n',type=int,default=2000,help='evaluation trajectories per split')
    args=parser.parse_args()
    if args.n<2 or args.n%2:
        parser.error('--n must be positive and even')
    out=args.out
    data={}; resource=[]
    for k in KINDS:
        for i in SEEDS:
            path=args.root/f'{k}_{i}'
            if (path/'metrics.csv').exists():
                data.setdefault(k,{})[i]=load(path,args.n)
                resource.append(resources(path,k,i))
    if not data:
        parser.error('no completed metrics.csv under '+str(args.root))
    for key in ('n','batch','epochs','smoke','train.py','pilot.py','trajectories.py','evaluation_sha256'):
        if len({r[key] for r in resource})!=1:
            parser.error('incompatible run metadata: '+key)
    geo={s:geometry(s,args.n,resource[0]['smoke']) for s in SPLITS}
    rows,diagnostics=summary(data,geo)
    tests=effects(data,geo)
    out.mkdir(exist_ok=True,parents=True)
    write(out/'summary.csv',rows)
    write(out/'diagnostics.csv',diagnostics)
    write(out/'resources.csv',resource)
    write(out/'effects.csv',tests)
    style()
    aligned(data,geo,out)
    comparison(data,geo,out)
    has_logs=training(args.root,data,out)
    build_report(out,data,geo,tests,diagnostics,resource,args.n,has_logs)
    print(f"{len(resource)} runs, {len(tests)} contrasts -> {out/'report.md'}")

if __name__=='__main__':
    main()
