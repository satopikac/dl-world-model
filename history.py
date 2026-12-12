"""Post-hoc history test. Shared t=5 pose, COM motion, speed and rendering."""
from evaluate import *
import math
def pairs(fast,n=512):
    rng=np.random.RandomState(860+fast)
    out=[]
    while len(out)<n:
        v=rng.uniform(3.8,4.4) if fast else rng.uniform(2.4,3.2)
        theta=rng.uniform(0,math.tau)
        u=np.array([math.cos(theta),math.sin(theta)])
        dist=rng.uniform(18.5,23) if fast else rng.uniform(15.5,19)
        q=rng.uniform(23,41,2)
        dv=rng.uniform(-.4,.4,2)
        dt=np.arange(-5,11)[:,None]
        sign=rng.choice([-1,1])
        group=[]
        for hit in [True,False]:
            b=rng.uniform(2,7) if hit else rng.uniform(9,14)
            ang=math.asin(b/dist)*sign
            vel=v*(-u*math.cos(ang)+np.array([-u[1],u[0]])*math.sin(ang))
            rel=dist*u+dt*vel
            tc=(math.sqrt(dist**2-b**2)-math.sqrt(max(0,64-b*b)))/v
            if not 2.5<=tc<=5.5:break
            if hit:
                normal=(dist*u+tc*vel)/8
                rel-=2*(normal@vel)*normal*np.maximum(dt-tc,0)
            c=q+dt*dv
            points=np.stack([c+rel/2,c-rel/2],1)
            if points.min()<4 or points.max()>60:break
            assert np.linalg.norm(rel,axis=1).min()>=8-1e-6
            group.append(points)
        if len(group)==2:out.append(group)
    return t.tensor(np.array(out),device='cuda',dtype=t.float32)
def main():
    t.set_num_threads(2)
    x,labels=dataset(102,2000)
    pv=render(x,302)[:,0].contiguous()
    groups=[]
    for f in [0,1]:
        xy=pairs(f)
        vid=t.stack([render(v,777+f)[:,0] for v in xy.unbind(1)],1)
        assert t.equal(vid[:,0,5],vid[:,1,5])
        groups.append((xy.cpu(),vid.flatten(0,1)))
    rows=[]
    for kind in ['P','A','W','J','Jplus']:
        for seed in [17,29,43]:
            m=Model(kind in ('P','W','A')).cuda().eval()
            m.load_state_dict(t.load('runs/main/%s_%s/final.pt'%(kind,seed),weights_only=True))
            _,z,state,_=extract(m,pv,32)
            read=ridge(z,x.cpu()[:,6:])
            prob=logistic(state,labels.cpu())
            for f,(xy,vid) in enumerate(groups):
                _,future,h,_=extract(m,vid,32)
                scores=prob(h).view(-1,2)
                rank=.5+.5*(scores[:,0]-scores[:,1]).sign()
                p=read(future)[:,-1].reshape(-1,2,2,2)
                gt=xy[:,:,-1]
                err=(p-gt).norm(dim=-1).mean(2)
                diff=(p[:,0]-p[:,1]).norm(dim=-1).mean(1)
                truth=(gt[:,0]-gt[:,1]).norm(dim=-1).mean(1)
                # Compare time-varying prediction with observation-matched control: suppress all history.
                still=vid[::2,5:6].expand(-1,16,-1,-1,-1)
                static=read(extract(m,still,32)[1])[:,-1]
                ref=(static[:,None]-gt).norm(dim=-1).mean((1,2))
                a=t.stack([rank,err[:,0],err[:,1],diff,truth,ref],1).numpy()
                print(kind,seed,f,a.mean(0).round(3))
                rows.extend([[kind,seed,f,i,*r] for i,r in enumerate(a)])
            with open('results/history.csv','w',newline='') as file:
                w=csv.writer(file);w.writerow('model seed fast pair rank hit miss separation truth repeated'.split());w.writerows(rows)
if __name__=='__main__':main()
