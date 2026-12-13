"""Frozen evaluation on held-out two-disc trajectories, using the local d2l env.

python evaluate.py --kind J --seed 17
python evaluate.py --kind P --smoke    # uses dev01 and development scenes only
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F

from pilot import Model, dataset, render
from trajectories import scene


def get_contacts(seed, xy, hit, fast):
    # Replay the exact continuous simulation rather than inferring contact
    # from which rendered frame has the smallest apparent distance.
    rng = random.Random(seed)
    labels = [True, False] * (len(hit) // 2)
    rng.shuffle(labels)
    rows = [scene(rng, fast, h) for h in labels]
    assert labels == hit.tolist()
    assert t.equal(t.tensor([r["xy"] for r in rows]).view_as(xy.cpu()), xy.cpu())
    return t.tensor([r["contact"] if r["hit"] else float("nan") for r in rows])


def backgrounds(n, seed):
    """Replay only the static-background portion of pilot.render."""
    gen = t.Generator(device="cuda").manual_seed(seed)
    def rand(*shape):
        return t.rand(*shape, generator=gen, device="cuda")
    a = F.interpolate(rand(n, 1, 8, 8)*70+15, size=64, mode="bilinear", align_corners=False)
    g = t.arange(64, device="cuda")
    theta = rand(n, 1, 1, 1)*math.tau
    b = ((theta.cos()*g+theta.sin()*g[:, None])/(8+8*rand(n, 1, 1, 1))*math.tau
         + math.tau*rand(n, 1, 1, 1)).sin()
    dims = (-1, -2)
    b = ((b-b.mean(dims, True))/b.std(dims, keepdim=True)*a.std(dims, keepdim=True)
         + a.mean(dims, True)).clamp(0, 100)
    return t.cat([a, b], 1)


@t.no_grad()
def native_centers(rgb):
    """Color centroids of decoded frames. Missing balls are represented by NaN."""
    r, g, b = rgb.unbind(1)
    mask = t.stack([r-t.maximum(g,b) > .30, t.minimum(g,b)-r > .30], 1).float()
    count = mask.sum((2,3))
    grid = t.arange(64, device=rgb.device) + .5
    sums = t.stack([(mask*grid).sum((2,3)), (mask*grid[:,None]).sum((2,3))], -1)
    return sums / count.masked_fill(count < 8, float("nan")).unsqueeze(-1)


@t.no_grad()
def extract(m, video, batch, native=False):
    """The prediction and event probes can access only the first six frames."""
    out = []
    for x in video.split(batch):
        x = x.float()/255
        z = m.enc(x.flatten(0,1)).view(len(x), 16, -1)
        hist = z[:,:6].contiguous()
        _, state = m.gru(hist)
        future = m.roll(hist, 10)
        if native:
            centroids = native_centers(m.dec(future[:,-1]))
        else:
            centroids = future.new_full((len(x),2,2),float("nan"))
        out.append([v.cpu() for v in (z, future, state[0], centroids)])
    return tuple(t.cat(a) for a in zip(*out))


def normalize(x):
    x = x.reshape(-1, x.size(-1)).double()
    return x.mean(0), x.std(0).clamp_min(1.e-6)


def ridge(x, target):
    """Fixed probe penalty, with one linear map shared across all time steps."""
    mu, sigma = normalize(x)
    x = (x.reshape(-1,x.size(-1)).double()-mu)/sigma
    y = target.reshape(-1,4).double()
    center = y.mean(0)
    coef = t.linalg.solve(x.T@x + .1*t.eye(x.size(1),dtype=x.dtype), x.T@(y-center))
    def read(v):
        return (((v.double()-mu)/sigma@coef+center).float().reshape(*v.shape[:-1],2,2))
    return read


def mlp_probe(x, target):
    mu, sigma = normalize(x)
    def features(v):
        return ((v.double()-mu)/sigma).float()
    x = features(x.flatten(0,1))
    y = (target.reshape(-1,4)-32)/16
    net = nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,4))
    opt = t.optim.AdamW(net.parameters(),lr=.001)
    for _ in range(20):
        for ids in t.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            F.mse_loss(net(x[ids]),y[ids]).backward()
            opt.step()
    net.eval().requires_grad_(False)
    def read(v):
        return (net(features(v))*16+32).reshape(*v.shape[:-1],2,2)
    return read


def logistic(x, y):
    mu, sigma = normalize(x)
    x = (x.double()-mu)/sigma
    w = t.zeros(x.shape[1]+1,dtype=t.float64,requires_grad=True)
    opt = t.optim.LBFGS([w], max_iter=150, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x@w[:-1]+w[-1],y.double())
        loss = loss + .001*w[:-1].square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = w.detach()
    return lambda v: (((v.double()-mu)/sigma)@w[:-1]+w[-1]).sigmoid()


@t.no_grad()
def random_state(random_model,video,batch):
    result = []
    for frames in video.split(batch):
        z = random_model.enc(frames[:,:6].flatten(0,1).float()/255).view(len(frames),6,-1)
        result.append(random_model.gru(z)[1][0].cpu())
    return t.cat(result)


def fit(m, random_model, n, batch, smoke):
    xy, hit = dataset(202 if smoke else 102, n)
    video = render(xy,302)
    z, pred, state, _ = extract(m, video[:,0],batch)
    random_features = random_state(random_model,video[:,0],batch)
    del video
    xy, hit = xy.cpu(), hit.cpu()
    permutation = t.randperm(len(xy))
    probe = {
        "loc": ridge(z,xy),
        "pred": ridge(pred,xy[:,6:]),
        "mlp": mlp_probe(pred,xy[:,6:]),
        "prob": logistic(state,hit),
        "static_prob": logistic(z[:,5],hit),
        "shuffled_prob": logistic(state,hit[permutation]),
        "random_prob": logistic(random_features,hit),
        "shuffled": ridge(pred,xy[permutation,6:]),
    }
    stats = {}
    for prefix,feat in [("",z),("pred_",pred)]:
        arr = feat.flatten(0,1).double()
        vals = t.linalg.eigvalsh(t.cov(arr.T)).clamp_min(0)
        p = vals/vals.sum().clamp_min(1.e-24)
        rank = float((-(p*p.clamp_min(1.e-24).log()).sum()).exp()) if vals.sum()>0 else 0.
        stats[prefix+"rank"] = rank
        stats[prefix+"std"] = float(arr.std(0).mean())
    return probe, stats


def classification(scores, hit):
    out = {}
    for prefix in ["", "static_", "random_", "shuffled_"]:
        p = scores[prefix+"prob"]
        d = p[hit,None]-p[~hit]
        out[prefix+"auc"] = float(((d>0).double()+.5*(d==0)).mean())
        out[prefix+"balanced_accuracy"] = float(((p[hit]>=.5).double().mean() +
                                                 (p[~hit]<.5).double().mean())/2)
    return out


def score(probe, data, xy, contact, base, native, random_features):
    z, future, state, centroids = data
    pred = probe["pred"](future)
    truth = xy[:,6:]
    obs = probe["loc"](z)
    def distance(a):
        return a.norm(dim=-1).mean(-1)
    def velocity(a):
        return (a[:,-1]-a[:,-3])/2
    def cv(a):
        return a[:,5]+10*(a[:,5]-a[:,4])
    err = distance(pred-truth)
    det = centroids.isfinite().all(dim=2).all(dim=1).float()
    scores = {
        "contact":contact,
        "loc":distance(obs-xy).mean(1),
        "ade":err.mean(1),
        "fde":err[:,-1],
        "velocity":distance(velocity(pred)-velocity(truth)),
        "shift":distance(pred[:,-1]-base[:,-1]) if base is not None else t.zeros(len(xy)),
        "cv_fde":distance(cv(xy)-truth[:,-1]),
        "read_cv_fde":distance(cv(obs)-truth[:,-1]),
        "center_fde":distance(32-truth[:,-1]),
        "last_fde":distance(xy[:,5]-truth[:,-1]),
        "prob":probe["prob"](state),
        "static_prob":probe["static_prob"](z[:,5]),
        "random_prob":probe["random_prob"](random_features),
        "shuffled_prob":probe["shuffled_prob"](state),
        "shuffled_fde":distance(probe["shuffled"](future[:,-1])-truth[:,-1]),
        "det_rate":det if native else t.full_like(det,float("nan")),
        "native_fde":distance(centroids-truth[:,-1]),
        "real_fde":distance(probe["loc"](future[:,-1])-truth[:,-1]),
        "mlp_fde":distance(probe["mlp"](future[:,-1])-truth[:,-1]),
        "pred_speed":distance(velocity(pred)),
        "true_speed":distance(velocity(truth)),
        **{"err"+str(k+6):err[:,k] for k in range(10)},
    }
    for name, values in scores.items():
        if name not in ("contact","det_rate","native_fde") and not values.isfinite().all():
            raise ValueError(f"Nonfinite metric: {name}")
    return scores, pred


def save_npz(path, values):
    tmp = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def run(kind, seed, root, batch=16, smoke=False):
    start = time.monotonic()
    t.set_num_threads(2)
    t.manual_seed(917)
    root = Path(root)
    folder = root / f"{kind}_{seed}"
    checkpoint = Path("runs/dev01") / (kind+".pt") if smoke else folder/"final.pt"
    native = kind in ("P","W","A")
    m = Model(native)
    m.load_state_dict(t.load(checkpoint, map_location="cpu", weights_only=True))
    m.cuda().eval().requires_grad_(False)
    if smoke:
        if root.resolve() == Path("runs/main").resolve():
            raise ValueError("Use --root runs/eval_smoke for smoke tests")
        folder.mkdir(parents=True,exist_ok=True)
    n = 64 if smoke else 2000
    t.manual_seed(917)
    random_model = Model(False).cuda().eval().requires_grad_(False)
    probe, stats = fit(m,random_model,n,batch,smoke)
    stats.update(kind=kind, seed=seed, smoke=smoke, n=n, classification={},
                 probe_seed=917, ridge_penalty=.1, native=native,
                 evaluation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    archive, backgrounds_np, rows = {}, {}, []
    bg_file = root / "backgrounds.npz"
    for k,split in enumerate(["id","fast"]):
        s = (203 if smoke else 103)+k
        xy,hit = dataset(s,n,k==1)
        contact = get_contacts(s,xy,hit,k==1)
        video = render(xy,303+k)
        xy,hit = xy.cpu(),hit.cpu()
        archive[split+"_truth"] = xy.numpy()
        archive[split+"_hit"] = hit.numpy()
        archive[split+"_contact"] = contact.numpy()
        if not bg_file.exists():
            bg = backgrounds(n,303+k)
            rgb = video[:,:,0]
            gray = rgb.amin(2)==rgb.amax(2)
            assert ((rgb[:,:,0][gray].int()-bg[gray].round().int()).abs()<=1).all()
            for index,v in enumerate("AB"):
                backgrounds_np[split+"_"+v] = bg[:,index].cpu().numpy()
            del bg, rgb, gray
        base = None
        for index,v in enumerate("AB"):
            data = extract(m,video[:,index],batch,native)
            random_features = random_state(random_model,video[:,index],batch)
            scores, pred = score(probe,data,xy,contact,base,native,random_features)
            if base is None:
                base = pred
            archive[f"{split}_{v}_pred"] = pred.numpy()
            stats["classification"][split+"_"+v] = classification(scores,hit)
            assert scores["cv_fde"][~hit].max() < 1.e-4
            print(kind,seed,split,v,"collision FDE",round(float(scores["fde"][hit].mean()),4),
                  "noncollision FDE",round(float(scores["fde"][~hit].mean()),4), flush=True)
            if not rows:
                rows.append(["split","id","bg","hit",*scores.keys()])
            values = t.stack(list(scores.values()),1).tolist()
            rows.extend([split,i,v,int(hit[i]),*row] for i,row in enumerate(values))
        del video
    if len(backgrounds_np)==4:
        save_npz(bg_file, backgrounds_np)
    save_npz(folder/"predictions.npz",archive)
    stats["seconds"] = round(time.monotonic()-start,3)
    stats["peak_MiB"] = t.cuda.max_memory_allocated()//2**20
    (folder/"probe.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf8")
    tmp = folder/"metrics.csv.partial"
    with tmp.open("w",newline="",encoding="utf8") as f:
        csv.writer(f).writerows(rows)
    tmp.replace(folder/"metrics.csv")
    print("Evaluation complete",folder,stats["seconds"],"s",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind",required=True,choices=["P","W","A","J","Jplus"])
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--root")
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--smoke",action="store_true",help="Use dev01 and independent development scenes")
    a = parser.parse_args()
    run(a.kind,a.seed,a.root or ("runs/eval_smoke" if a.smoke else "runs/main"),a.batch,a.smoke)
