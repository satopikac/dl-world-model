"""Evaluation for the foreground-weight and mask-source experiments on held-out A backgrounds.

python ab_eval.py --kind W2 --seed 17

fixed and random fit separate readouts on the same probe trajectories. transfer uses
only the fixed-colour probe on random-colour images. All models remain frozen.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import torch as t
import numpy as np

from pilot import Model, dataset
from evaluate import ridge, logistic, save_npz
from ab_train import paint, palette, weights

KINDS = ('P','W2','W5','W','W20','W50','W100','Bplain','Bcolor','Boracle','Bmotion','Brandom')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def auc(p,y):
    # 1,000 positive by 1,000 negative, same tie convention as evaluate.py
    delta = p[y,None]-p[~y]
    return float(((delta>0).double()+.5*(delta==0)).mean())


def metrics(pred,xy,hit):
    truth = xy[:,6:]
    def distance(a):
        return a.norm(dim=-1).mean(-1)
    def velocity(a):
        return (a[:,-1]-a[:,-3])/2
    err = distance(pred-truth)
    v, v0, vp = velocity(truth), xy[:,5]-xy[:,4], velocity(pred)
    delta = v-v0
    alpha = ((vp-v0)*delta).sum((1,2))/delta.square().sum((1,2)).clamp_min(1.e-8)
    # No velocity change in a miss: the ratio is undefined, not a negative label.
    out = {'fde':err[:,-1],'ade':err.mean(1),'velocity':distance(vp-v),
           'pred_speed':distance(vp),'true_speed':distance(v),
           'velrate':(alpha>.5001).float().masked_fill(~hit,float('nan')),
           'velratio':alpha.masked_fill(~hit,float('nan'))}
    assert all(t.isfinite(v[hit] if k in ('velrate','velratio') else v).all()
               for k,v in out.items())
    return out


@t.no_grad()
def mask_metrics(kind,video,alpha):
    """Diagnostic replay only. No ground truth or future pixels passed to the predictor."""
    a = alpha[:,0,6:,0]
    gt = a>=.5
    k = {'P':'Bplain','W':'W10'}.get(kind,kind)
    w = weights(video[:,0].float()/255,a,k,a.roll(1,0))
    w = t.ones_like(a) if w is None else w.view_as(a)
    mask = w>1
    def total(x):
        return x.float().sum((1,2,3))
    inter = total(mask & gt)
    return dict(mask_share=mask.float().mean((1,2,3)),
                mask_recall=inter/total(gt),mask_iou=inter/total(mask|gt),
                mask_fg_weight=total(w*gt)/total(w))


@t.no_grad()
def forward(m,xy,seed,recolor,kind,probe=False):
    # Draw the exact pilot.render 8x8 background field before batching.
    bg = t.rand(len(xy),1,8,8,device='cuda',
                generator=t.Generator(device='cuda').manual_seed(seed+200))*70+15
    colors = palette(len(xy),seed+300) if recolor else None
    states, futures, diagnostics = [],[],{}
    for i in range(0,len(xy),64):
        sl = slice(i,i+64)
        video, alpha = paint(xy[sl],bg[sl].expand(-1,2,-1,-1),colors[sl] if recolor else None)
        images = video[:,0].float()/255
        last_alpha = alpha[:,0,-1,0]
        rgb = []
        for x in images.split(16):
            z = m.enc(x.flatten(0,1)).view(len(x),16,-1)
            hist = z[:,:6].contiguous()
            _,state = m.gru(hist)
            future = m.roll(hist,10)
            states.append(state[0].cpu())
            futures.append(future.cpu())
            if not probe:
                rgb.append(m.dec(future[:,-1]))
        if not probe:
            # Pixel MAE in the native decoder, without a supervised readout.
            error = (t.cat(rgb)-images[:,-1]).abs().mean(1)
            d = {}
            for name,a in [('fg_mae',last_alpha),('bg_mae',1-last_alpha)]:
                d[name] = (error*a).sum((1,2))/a.sum((1,2))
            d.update(mask_metrics(kind,video,alpha))
            for k,v in d.items():
                diagnostics.setdefault(k,[]).append(v.cpu())
    data = {k:t.cat(v) for k,v in diagnostics.items()}
    assert all(t.isfinite(a).all() for a in data.values())
    return t.cat(futures),t.cat(states),data


def verify_main(folder,values):
    # Includes 4,000 unchanged A scenes and their original fixed-colour readouts.
    totals = {}
    with (folder/'metrics.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if row['bg'] != 'A':
                continue
            index = int(row['id'])
            for key in ['fde','ade','velocity','prob']:
                value = float(values[row['split']][key][index])
                totals[key] = max(totals.get(key,0.),abs(float(row[key])-value))
    return totals


def run(kind,seed):
    start = time.monotonic()
    t.set_num_threads(2)
    t.manual_seed(917)
    path = Path('runs/ab')/f'{kind}_{seed}'
    path.mkdir(exist_ok=True, parents=True)
    source = Path('runs/main')/path.name if kind in ('P','W') else path
    checkpoint = source/'final.pt'
    m = Model(True)
    m.load_state_dict(t.load(checkpoint,map_location='cpu',weights_only=True))
    m.cuda().eval().requires_grad_(False)
    meta = dict(kind=kind,seed=seed,checkpoint_sha256=digest(checkpoint),auc={},
                code_sha256={fn:digest(fn) for fn in ['ab_eval.py','ab_train.py','pilot.py','evaluate.py','trajectories.py']})
    probe_xy,probe_hit = dataset(102,2000)
    probes = {}
    for color in ['fixed','random']:
        z,h,_ = forward(m,probe_xy,102,color=='random',kind,probe=True)
        probes[color] = (ridge(z,probe_xy.cpu()[:,6:]),logistic(h,probe_hit.cpu()))
    rows, fixed, archive = [],{},{}
    for split,s in [('id',103),('fast',104)]:
        xy,hit = dataset(s,2000,s==104)
        x,y = xy.cpu(),hit.cpu()
        archive[split+'_truth'] = x.numpy()
        archive[split+'_hit'] = y.numpy()
        for color in ['fixed','random']:
            z,h,d = forward(m,xy,s,color=='random',kind)
            for domain in ([color,'transfer'] if color=='random' else [color]):
                read, classify = probes['fixed' if domain=='transfer' else color]
                pred = read(z)
                prob = classify(h)
                assert t.isfinite(prob).all()
                out = dict(**metrics(pred,x,y),prob=prob,**d)
                if domain=='fixed':fixed[split] = out
                archive[split+'_'+domain+'_pred'] = pred.numpy()
                meta['auc'][domain+'_'+split] = auc(prob,y)
                if not rows:rows.append(['domain','split','id','hit',*out.keys()])
                mat = t.stack(list(out.values()),1).tolist()
                rows.extend([[domain,split,i,int(y[i]),*r] for i,r in enumerate(mat)])
                print(kind,seed,domain,split,'hit FDE',round(out['fde'][y].mean().item(),5),
                      'auc',round(meta['auc'][domain+'_'+split],5),flush=True)
    if source!=path:
        meta['main_max_abs_diff'] = verify_main(source,fixed)
        print('A replication maximum deviations:',meta['main_max_abs_diff'])
    assert len(rows)==12001
    save_npz(path/'ab_predictions.npz',archive)
    meta['seconds'] = round(time.monotonic()-start,3)
    meta['peak_MiB'] = t.cuda.max_memory_allocated()//2**20
    (path/'ab_probe.json').write_text(json.dumps(meta,indent=2,allow_nan=False),encoding='utf8')
    tmp = path/'ab_metrics.csv.partial'
    with tmp.open('w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)
    tmp.replace(path/'ab_metrics.csv')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind',required=True,choices=KINDS)
    parser.add_argument('--seed',type=int,required=True)
    args = parser.parse_args()
    run(args.kind,args.seed)
