from pilot import *
import statistics
folder=Path(sys.argv[1])
a=json.loads((folder/'config.json').read_text())['args']
n=a['eval_n']
with (folder/'diagnostics.csv').open('w',newline='') as f,t.no_grad():
    wr=csv.writer(f)
    wr.writerow(['model','split','hit','center','last','pred_speed','actual_speed','pred_spread','true_spread','rgb_pixels'])
    p=dataset(202,n)[0]
    px=render(p,302)[:,0]
    def encode(v):
        return t.cat([m.enc(x.float()/255) for x in v.flatten(0,1).split(256)]).view(len(v),-1,128)
    for kind in a['models']:
        m=Model(kind=='P').cuda().eval()
        m.load_state_dict(t.load(folder/(kind+'.pt'),weights_only=True))
        z=encode(px).flatten(0,1).double()
        mu,std=z.mean(0),z.std(0).clamp_min(1e-6)
        z=(z-mu)/std
        y=p.flatten(0,1).flatten(1).double()
        w=t.linalg.solve(z.T@z+.1*t.eye(128,device='cuda'),z.T@(y-y.mean(0)))
        for i,label in enumerate(['normal','high']):
            xy,hit=dataset(203+i,n,i==1)
            x=render(xy,303+i)[:,0,:6]
            future=m.roll(encode(x),10)
            pred=(((future.double()-mu)/std@w+y.mean(0)).view(n,10,2,2))
            for flag in [True,False]:
                r=hit==flag
                target=xy[r,-1]
                def dist(v):return v.norm(dim=-1).mean().item()
                def speed(v):return dist((v[r,-1]-v[r,-3])/2)
                pixels=''
                if kind=='P':
                    rgb=m.dec(future[r,-1])
                    pixels=((rgb.amax(1)-rgb.amin(1)>.3).float().sum((1,2)).mean().item())
                row=[kind,label,flag,dist(target-32),dist(target-xy[r,5]),speed(pred),speed(xy),pred[r,-1].std(0).mean().item(),target.std(0).mean().item(),pixels]
                wr.writerow(row)
                print(row)
