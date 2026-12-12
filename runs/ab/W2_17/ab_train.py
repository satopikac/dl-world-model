"""Single GPU trainer. Restart the same command to resume at epoch boundaries."""
from pilot import *
import os, subprocess, shutil


def palette(n,seed):
    # Same RGB distribution for red and blue channels. Identity = low/high green.
    g=t.Generator(device='cuda').manual_seed(seed)
    x=t.rand(n,2,3,device='cuda',generator=g)
    c=(110+145*x).round()
    c[:,0,1]=(20+65*x[:,0,1]).round()
    c[:,1,1]=(185+70*x[:,1,1]).round()
    return c

def weights(x,alpha,kind,random_mask=None):
    target=x[:,6:]
    if kind=='Bplain':return None
    if kind=='Bmotion':
        # Supervise pixels which changed since the preceding frame.
        mask=(target-x[:,5:-1]).abs().amax(2)>.12
    elif kind=='Boracle':mask=alpha>=.5
    elif kind=='Brandom':mask=random_mask>=.5
    else:mask=(target[:,:,0]-target[:,:,2]).abs()>.3
    factor=int(kind[1:]) if kind.startswith('W') else 10
    return 1+(factor-1)*mask.flatten(0,1).float()

def objective(m,video,alpha,kind,h,rand):
    x=video.flatten(0,1)[:,:6+h].float().div_(255)
    with t.autocast('cuda',dtype=t.bfloat16):
        z=m.enc(x[:,:6].flatten(0,1).contiguous(memory_format=t.channels_last)).view(len(x),6,128).float()
    y=m.roll(z,h)
    target=x[:,6:].flatten(0,1)
    with t.autocast('cuda',dtype=t.bfloat16):
        output=m.dec(y.flatten(0,1)).float()
    weight=weights(x,alpha,kind,rand)
    if weight is None:return F.l1_loss(output,target)
    return ((output-target).abs().mean(1)*weight).sum()/weight.sum()

def save(folder,name,value):
    tmp=folder/(name+'.tmp')
    t.save(value,tmp)
    tmp.replace(folder/name)

def run(a,kind,seed,xy):
    folder=Path(a.root)/f'{kind}_{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'final.pt').exists():return
    config=dict(kind=kind,seed=seed,n=a.n,batch=a.batch,epochs=a.epochs,torch=str(t.__version__),gpu=t.cuda.get_device_name())
    for name in ('ab_train.py','pilot.py','trajectories.py'):
        config[name]=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    cfg=folder/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config: raise ValueError('configuration changed, choose new root')
    cfg.write_text(json.dumps(config,indent=2))
    for name in ('ab_train.py','pilot.py','trajectories.py'):shutil.copy(name,folder)
    t.manual_seed(seed)
    m=Model(True).cuda()
    m.enc.to(memory_format=t.channels_last)
    opt=t.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.0001,fused=True)
    records=[]
    if (folder/'latest.pt').exists():
        s=t.load(folder/'latest.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(s['model']);opt.load_state_dict(s['opt'])
        t.cuda.set_rng_state(s['rng']);records=s['log']
    t.cuda.reset_peak_memory_stats()
    pre=0
    steps=math.ceil(a.n/a.batch)
    print(folder,sum(v.numel() for v in m.parameters()))
    for epoch in range(len(records),a.epochs):
        start=time.monotonic()

        stage='ae' if epoch<pre else kind
        losses=[]
        perm=t.randperm(a.n,generator=t.Generator().manual_seed(seed*1000+epoch),device='cpu').cuda()
        for i,idx in enumerate(perm.split(a.batch)):
            progress=((epoch-pre)*steps+i)/((a.epochs-pre)*steps)
            h=2 if progress<.1 else 6 if progress<.3 else 10
            if stage=='ae':progress=(epoch*steps+i)/(pre*steps)
            lr=.0003*min(1,progress/.05+.001)*(.5+.5*math.cos(math.pi*max(0,progress-.05)/.95))
            opt.param_groups[0]['lr']=lr
            # Background seed tied to sample, independent of epoch or method.
            video,alpha=paint(xy[idx],bgs[idx],colors[idx] if kind.startswith('B') else None)
            alpha=alpha[:,0,6:6+h,0].repeat_interleave(2,0)
            rand=None
            if kind=='Brandom':
                # Cyclic shift the masks to another independent trajectory in shuffled batch.
                rand=alpha.roll(2,0)
            opt.zero_grad(set_to_none=True)
            value=objective(m,video,alpha,stage,h,rand)
            value.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
            opt.step()
            losses.append(value.detach())
        row=dict(epoch=epoch+1,stage=stage,h=h,loss=t.stack(losses).mean().item(),seconds=round(time.monotonic()-start,2),peak_MiB=t.cuda.max_memory_allocated()//1048576,lr=lr)
        records.append(row)
        print(folder,row)
        (folder/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        save(folder,'latest.pt',dict(model=m.state_dict(),opt=opt.state_dict(),log=records,rng=t.cuda.get_rng_state()))
    save(folder,'final.pt',m.state_dict())

@t.no_grad()
def paint(x,background,colors=None):
    n,l=x.shape[:2]
    bg=F.interpolate(background,size=64,mode='bilinear',align_corners=False)[:,:,None,None]
    if colors is None: colors=t.tensor([[240,70,70],[60,220,245]],device='cuda',dtype=t.float32)
    offsets=t.arange(-4,5,device='cuda')
    sub=(t.arange(4,device='cuda')+.5)/4
    p=x.reshape(-1,2,2)
    grid=p.long()[...,None]+offsets
    d=(grid[...,None]+sub-p[...,None,None]).square()
    mask=(d[:,:,0,None,:,None,:]+d[:,:,1,:,None,:,None]<16).float().mean((-1,-2))
    idx=grid[:,:,1,:,None]*64+grid[:,:,0,None,:]
    cover=t.zeros(len(p),2,4096,device='cuda')
    cover.scatter_(2,idx.flatten(2).clamp(0,4095),mask.flatten(2))
    fg=((colors.T@cover if colors.ndim==2 else colors.transpose(1,2)[:,None]@cover.view(n,l,2,4096))).view(n,1,l,3,64,64)
    alpha=cover.sum(1).view(n,1,l,1,64,64)
    return (fg+(1-alpha)*bg).round().byte(),alpha

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='runs/ab')
    parser.add_argument('--models',nargs='+',default=['W2','W5','W20','W50','W100','Bplain','Bcolor','Boracle','Bmotion','Brandom'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[17,29,43])
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--n',type=int,default=20000)
    a=parser.parse_args()
    xy,_=dataset(100,a.n)
    bgs=t.rand(a.n,2,8,8,device='cuda',generator=t.Generator(device='cuda').manual_seed(300))*70+15
    colors=palette(a.n,400)
    for seed in a.seeds:
        for kind in a.models:
            run(a,kind,seed,xy)

