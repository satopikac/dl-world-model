"""Checkpoint selection on held-out trajectories. No test examples."""
import torch as t
from pilot import dataset,render
from evaluate import ridge

@t.no_grad()
def validate(model,kind):
    model.eval()
    def sample(seed):
        xy,hit=dataset(seed,512)
        if kind.startswith('B'):
            from ab_train import palette,paint
            bg=t.rand(len(xy),2,8,8,device='cuda',generator=t.Generator(device='cuda').manual_seed(seed+200))*70+15
            video,_=paint(xy,bg,palette(len(xy),seed+300))
        else:
            video=render(xy,seed+200)
        pred=[]
        for v in video[:,0,:6].split(64):
            z=model.enc(v.flatten(0,1).float()/255).view(len(v),6,-1)
            pred.append(model.roll(z,10).cpu())
        return t.cat(pred),xy[:,6:].cpu(),hit.cpu()
    features,truth,_=sample(105)
    read=ridge(features,truth)
    features,truth,hit=sample(101)
    err=(read(features)-truth).norm(dim=-1).mean(-1)
    model.train()
    if not t.isfinite(err).all(): raise ValueError('invalid validation predictions')
    return dict(val_fde=err[:,-1].mean().item(),val_hit_fde=err[hit,-1].mean().item(),
                val_miss_fde=err[~hit,-1].mean().item(),val_ade=err.mean().item())
