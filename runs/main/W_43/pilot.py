"""Development runs. All tensors reside on one CUDA device."""
import argparse, json, math, random, time, sys, hashlib, csv
from pathlib import Path
import torch as t
from torch import nn
import torch.nn.functional as F
from trajectories import scene, check

def dataset(seed,n,fast=False):
    rng=random.Random(seed)
    labels=[True,False]*(n//2)
    rng.shuffle(labels)
    rows=[scene(rng,fast,h) for h in labels]
    for r in rows: check(r)
    return t.tensor([r['xy'] for r in rows],device='cuda').view(n,16,2,2),t.tensor(labels,device='cuda')

@t.no_grad()
def render(x,seed,train=False):
    # Four-by-four subpixel coverage, computed only near each disc.
    n=len(x)
    gen=t.Generator(device='cuda').manual_seed(seed)
    def rand(*shape): return t.rand(*shape,generator=gen,device='cuda')
    a=F.interpolate(rand(n,1,8,8)*70+15,size=64,mode='bilinear',align_corners=False)
    g=t.arange(64,device='cuda')
    if train:
        b=F.interpolate(rand(n,1,8,8)*70+15,size=64,mode='bilinear',align_corners=False)
    else:
        theta=rand(n,1,1,1)*math.tau
        b=((theta.cos()*g+theta.sin()*g[:,None])/(8+8*rand(n,1,1,1))*math.tau+math.tau*rand(n,1,1,1)).sin()
        dims=(-1,-2)
        b=((b-b.mean(dims,True))/b.std(dims,keepdim=True)*a.std(dims,keepdim=True)+a.mean(dims,True)).clamp(0,100)
    bg=t.stack([a,b],1)
    out=t.empty(n,2,16,3,64,64,dtype=t.uint8,device='cuda')
    colors=t.tensor([[240,70,70],[60,220,245]],device='cuda',dtype=t.float32)
    offsets=t.arange(-4,5,device='cuda')
    sub=(t.arange(4,device='cuda')+.5)/4
    for i in range(0,n,32):
        p=x[i:i+32].reshape(-1,2,2)
        grid=p.long()[...,None]+offsets
        d=(grid[...,None]+sub-p[...,None,None]).square()
        mask=(d[:,:,0,None,:,None,:]+d[:,:,1,:,None,:,None]<16).float().mean((-1,-2))
        idx=grid[:,:,1,:,None]*64+grid[:,:,0,None,:]
        cover=t.zeros(len(p),2,4096,device='cuda')
        cover.scatter_(2,idx.flatten(2).clamp(0,4095),mask.flatten(2))
        fg=(colors.T@cover).view(-1,1,16,3,64,64)
        alpha=cover.sum(1).view(-1,1,16,1,64,64)
        out[i:i+32]=(fg+(1-alpha)*bg[i:i+32,:,None]).round().byte()
    return out

class Model(nn.Module):
    def __init__(self,pixel):
        super().__init__()
        layers=[]
        for a,b in [(3,32),(32,64),(64,128)]:
            layers.extend([nn.Conv2d(a,b,3,2,1),nn.GroupNorm(8,b),nn.SiLU()])
        self.enc=nn.Sequential(*layers,nn.Conv2d(128,16,1),nn.Flatten(),nn.Linear(1024,128))
        self.gru=nn.GRU(128,256,batch_first=True)
        self.head=nn.Linear(256,128)
        if pixel:
            layers=[nn.Linear(128,4096),nn.Unflatten(1,(64,8,8))]
            for a,b in [(64,32),(32,16),(16,3)]:
                layers.extend([nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(a,b,3,padding=1),nn.SiLU()])
            self.dec=nn.Sequential(*layers[:-1],nn.Sigmoid())
    def roll(self,z,h):
        _,state=self.gru(z[:,:6].float())
        preds=[]
        for k in range(h):
            y=self.head(state[0]).float()
            preds.append(y)
            if k<h-1: _,state=self.gru(y[:,None],state)
        return t.stack(preds,1)

def sigreg(z):
    # Empirical characteristic function vs N(0,1), Gaussian window.
    u=F.normalize(t.randn(128,128,device='cuda'),dim=0)
    grid=t.linspace(0,3,17,device='cuda')
    w=(-grid.square()/2).exp()
    v=(z@u).unsqueeze(-1)*grid
    err=(v.cos().mean(0)-w).square()+v.sin().mean(0).square()
    return 2*len(z)*t.trapz(err*w,grid).mean()

def loss(m,x,kind,h):
    x=x.flatten(0,1)[:,:6+h].float()/255
    frames=x[:,:6] if kind=='P' else x
    with t.autocast('cuda',dtype=t.bfloat16):
        z=m.enc(frames.flatten(0,1)).view(len(x),-1,128).float()
    y=m.roll(z,h)
    if kind=='P':
        with t.autocast('cuda',dtype=t.bfloat16):
            return F.l1_loss(m.dec(y.flatten(0,1)).float(),x[:,6:].flatten(0,1))
    l=F.mse_loss(y,z[:,6:])+.1*(sigreg(z[::2])+sigreg(z[1::2]))/2
    if kind=='Jplus': l=l+.1*(1-F.cosine_similarity(y[::2],y[1::2],dim=-1)).mean()
    return l

@t.no_grad()
def evaluate(m,probe,dev,folder,kind):
    def encode(x):
        return t.cat([m.enc(b.float()/255) for b in x.flatten(0,1).split(256)]).view(len(x),16,128)
    p,px=probe
    z=encode(px[:,0]).flatten(0,1).double()
    mu,std=z.mean(0),z.std(0).clamp_min(1e-6)
    z=(z-mu)/std
    target=p.flatten(0,1).flatten(1).double()
    center=target.mean(0)
    w=t.linalg.solve(z.T@z+.1*t.eye(128,device='cuda'),z.T@(target-center))
    def read(v): return (((v.double()-mu)/std@w+center).float().view(len(v),-1,2,2))
    lines=[]
    for label,(xy,hit,video) in dev.items():
        for view in range(2):
            real=encode(video[:,view])
            pred=read(m.roll(real[:,:6],10))
            truth=xy[:,6:]
            err=(pred-truth).norm(dim=-1).mean(-1)
            loc=(read(real)-xy).norm(dim=-1).mean((1,2))
            vel=((pred[:,-1]-pred[:,-3]-truth[:,-1]+truth[:,-3])/2).norm(dim=-1).mean(-1)
            if view==0: base=pred
            shift=(pred[:,-1]-base[:,-1]).norm(dim=-1).mean(-1)
            cv=xy[:,5]+10*(xy[:,5]-xy[:,4])
            cv=(cv-truth[:,-1]).norm(dim=-1).mean(-1)
            scores=t.stack([loc,err.mean(1),err[:,-1],vel,shift,cv],1)
            for flag in [True,False]:
                print(kind,label,'AB'[view],flag,[round(v,3) for v in scores[hit==flag].mean(0).tolist()])
            for i,row in enumerate(t.cat([hit[:,None],scores,err],1).tolist()):
                lines.append([label,i,'AB'[view]]+row)
    with (folder/(kind+'.csv')).open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['split','id','bg','hit','loc','ade','fde','velocity','shift','cv_fde']+['err'+str(i) for i in range(6,16)])
        wr.writerows(lines)

def main():
    parser=argparse.ArgumentParser()
    for key,v in dict(n=512,batch=16,epochs=10,seed=17,eval_n=256).items():
        parser.add_argument('--'+key,type=int,default=v)
    parser.add_argument('--out',required=True)
    parser.add_argument('--models',nargs='+',default=['J','Jplus','P'],choices=['P','J','Jplus'])
    a=parser.parse_args()
    assert a.n%a.batch==0 and a.n%2==a.eval_n%2==0
    folder=Path(a.out)
    folder.mkdir(parents=True,exist_ok=False)
    meta=dict(args=vars(a),torch=t.__version__,python=sys.version,gpu=t.cuda.get_device_name(),cuda=t.version.cuda)
    for file in ['pilot.py','trajectories.py']:
        raw=Path(file).read_bytes()
        meta[file]=hashlib.sha256(raw).hexdigest()
        (folder/file).write_bytes(raw)
    (folder/'config.json').write_text(json.dumps(meta,indent=2))
    print(meta)
    train=render(dataset(201,a.n)[0],301,True)
    p=dataset(202,a.eval_n)[0]
    probe=(p,render(p,302))
    dev={}
    for i,label in enumerate(['normal','high']):
        xy,hit=dataset(203+i,a.eval_n,i==1)
        dev[label]=(xy,hit,render(xy,303+i))
    for kind in a.models:
        t.manual_seed(a.seed)
        order=t.Generator().manual_seed(a.seed)
        m=Model(kind=='P').cuda()
        opt=t.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001)
        t.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        for epoch in range(a.epochs):
            h=2 if epoch<a.epochs*.1 else 6 if epoch<a.epochs*.3 else 10
            ls=[]
            for idx in t.randperm(a.n,generator=order).split(a.batch):
                opt.zero_grad(set_to_none=True)
                l=loss(m,train[idx],kind,h)
                l.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                ls.append(l.detach())
            record=dict(model=kind,epoch=epoch+1,h=h,loss=t.stack(ls).mean().item(),seconds=round(time.monotonic()-start,2),peak_MiB=t.cuda.max_memory_allocated()//2**20)
            print(record)
            with (folder/'train.jsonl').open('a') as f: print(json.dumps(record),file=f)
        t.save(m.state_dict(),folder/(kind+'.pt'))
        evaluate(m.eval(),probe,dev,folder,kind)

if __name__=='__main__': main()
