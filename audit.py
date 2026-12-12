"""Independent preflight. No model selection from final test outcomes."""
from pilot import *
from train import frames
import numpy as np

def audit():
    output=Path('audit')
    output.mkdir(exist_ok=True)
    seen=set()
    fields=[]
    for seed,n in enumerate([20000,2000,2000,2000,2000],100):
        x,y=dataset(seed,n,seed==104)
        p=x.cpu().numpy().astype('float64')
        keys={r.tobytes() for r in p}
        assert not (keys & seen) and len(keys)==n
        seen.update(keys)
        delta=p[:,1]-p[:,0]
        r=p[:,0,0]-p[:,0,1]
        v=delta[:,0]-delta[:,1]
        t0=-(r*v).sum(1)/(v*v).sum(1)
        d=np.linalg.norm(r+t0[:,None]*v,axis=-1)
        assert (y.cpu().numpy()==(d<8)).all()
        cv=np.linalg.norm(p[:,5]+10*(p[:,5]-p[:,4])-p[:,-1],axis=-1)
        assert cv[d>=8].max()<1e-4
        for flag in [True,False]:
            s=(d<8)==flag
            dist=np.linalg.norm(p[s,5,0]-p[s,5,1],axis=1)
            fields.append([seed,int(flag),int(s.sum()),*np.percentile(dist,[10,50,90]),np.linalg.norm(v[s],axis=1).mean(),cv[s].mean()])
        if seed==100:
            # Identical paired images if the same random maps are supplied.
            a=x[:64]
            gen=t.Generator(device='cuda').manual_seed(300)
            bg=t.stack([t.rand(64,1,8,8,device='cuda',generator=gen) for _ in range(2)],1).squeeze(2)*70+15
            vid=frames(a,bg,False,0)
            assert t.equal(vid,render(a,300,True))
            rgb=vid.float()
            red=rgb[:,:,:,0]-rgb[:,:,:,2]
            mask=t.stack([red>76,red< -76],3).float()
            g=t.arange(64,device='cuda')+.5
            centers=t.stack([(mask*g).sum((-1,-2)),(mask*g[:,None]).sum((-1,-2))],-1)/mask.sum((-1,-2))[...,None]
            assert (centers-a[:,None]).norm(dim=-1).max()<.5
            print('max center error', (centers-a[:,None]).norm(dim=-1).max().item())
            t.manual_seed(17)
            m=Model(False).cuda().eval()
            with t.no_grad():
                z=m.enc(rgb[0].flatten(0,1)/255).view(2,16,128)
                pred=m.roll(z,10)
                z[:,6:]=t.randn_like(z[:,6:])
                assert t.equal(m.roll(z,10),pred)
    np.savetxt(output/'splits.csv',fields,delimiter=',',fmt='%.6f',header='seed,hit,n,d10,d50,d90,speed,cv_fde',comments='')
    print(len(seen),'unique trajectories. All checks passed.')
if __name__=='__main__': audit()
