"""Refit on split 102, export portable frozen readouts and test numeric replay."""
from pathlib import Path
import argparse,inspect,hashlib,json,sys,time,csv
import numpy as np
def replay(p,key,v):
    import torch as t
    a=p[key]
    if a['type']=='mlp':
        z=((v.double()-a['mu'])/a['sigma']).float()
        h=t.nn.functional.linear(z,a['0.weight'],a['0.bias']).relu()
        return (t.nn.functional.linear(h,a['2.weight'],a['2.bias'])*16+32).reshape(*v.shape[:-1],2,2)
    z=(v.double()-a['mu'])/a['sigma']
    if a['type']=='ridge':return ((z@a['coef']+a['center']).float().reshape(*v.shape[:-1],2,2))
    return (z@a['w'][:-1]+a['w'][-1]).sigmoid()
def save_model(folder):
    import torch as t
    root=folder.parents[2].resolve()
    sys.path.insert(0,str(root))
    import evaluate as E
    t.set_num_threads(2)
    kind=folder.name.rsplit('_',1)[0]
    meta=json.loads((folder/'probe.json').read_text())
    assert hashlib.sha256((folder/'final.pt').read_bytes()).hexdigest()==meta['checkpoint_sha256']
    t.manual_seed(917)
    model=E.Model(kind in ('P','W','A'))
    model.load_state_dict(t.load(folder/'final.pt',map_location='cpu',weights_only=True))
    model.cuda().eval().requires_grad_(False)
    t.manual_seed(917)
    rand=E.Model(False).cuda().eval().requires_grad_(False)
    probe,_=E.fit(model,rand,2000,16,False)
    out={}
    for name,func in probe.items():
        c=inspect.getclosurevars(func).nonlocals
        if 'net' in c:
            c.update(inspect.getclosurevars(c.pop('features')).nonlocals)
            c.update(c.pop('net').state_dict())
            c['type']='mlp'
        elif 'coef' in c:c['type']='ridge'
        else:c['type']='logistic'
        out[name]=c
    path=folder/'frozen.pt'
    tmp=path.with_suffix('.tmp')
    t.save(out,tmp)
    f=t.load(tmp,map_location='cpu',weights_only=True)
    xy,_=E.dataset(104,2000,True)
    vid=E.render(xy,304)[:,0]
    z,future,state,_=E.extract(model,vid,16)
    random=E.random_state(rand,vid,16)
    for name,v in [('pred',future),('loc',z),('mlp',future),('prob',state),('static_prob',z[:,5]),('random_prob',random),('shuffled_prob',state),('shuffled',future)]:
        t.testing.assert_close(replay(f,name,v),probe[name](v),atol=1e-5,rtol=1e-5)
    with np.load(folder/'predictions.npz') as ar:truth=ar['fast_A_pred']
    delta=abs(replay(f,'pred',future).numpy()-truth)
    x=vid[:64,:6].float()/255
    def forward():
        z=model.enc(x.flatten(0,1)).view(len(x),6,128)
        return model.roll(z,10)
    with t.no_grad():
        for _ in range(50):forward()
        t.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(200):forward()
        t.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000/200
    info=dict(sha256=meta['checkpoint_sha256'],torch=str(t.__version__),probe_seed=917,split=102,keys=list(f),max_abs_delta=float(delta.max()),mean_abs_delta=float(delta.mean()),batch64_ms=ms,per_video_ms=ms/64)
    tmp.replace(path)
    (folder/'replay.json').write_text(json.dumps(info,indent=2))
    print(folder,info['max_abs_delta'],ms,flush=True)
if __name__=='__main__':save_model(Path(sys.argv[1]).resolve())
