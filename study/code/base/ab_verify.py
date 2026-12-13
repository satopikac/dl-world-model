"""Verify all completed AB runs independently against saved coordinates and hashes."""
import csv
import json
from pathlib import Path
import hashlib
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(d):
    run=json.loads((d/'ab_probe.json').read_text())
    checkpoint=Path('runs/main')/d.name if run['kind'] in ('P','W') else d
    assert run['checkpoint_sha256']==sha(checkpoint/'final.pt')
    assert all(sha(k)==v for k,v in run['code_sha256'].items())
    with (d/'ab_metrics.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==12000
    z=np.load(d/'ab_predictions.npz')
    for split in ('id','fast'):
        gt=z[split+'_truth']
        hit=z[split+'_hit']
        assert len(gt)==2000 and hit.sum()==1000
        for domain in ('fixed','random','transfer'):
            sel=[r for r in rows if r['domain']==domain and r['split']==split]
            assert [int(r['id']) for r in sel]==list(range(2000))
            def arr(k):return np.array([float(r[k]) for r in sel])
            assert (arr('hit')==hit).all()
            pred=z[split+'_'+domain+'_pred']
            dist=np.linalg.norm(pred-gt[:,6:],axis=-1).mean(-1)
            assert np.allclose(dist[:,-1],arr('fde'),atol=1e-5)
            assert np.allclose(dist.mean(1),arr('ade'),atol=1e-5)
            vin=gt[:,5]-gt[:,4]
            vout=(gt[:,-1]-gt[:,-3])/2
            vp=(pred[:,-1]-pred[:,-3])/2
            assert np.allclose(np.linalg.norm(vout-vp,axis=-1).mean(1),arr('velocity'),atol=1e-5)
            dv=(vout-vin)[hit]
            ratio=((vp-vin)[hit]*dv).sum((1,2))/(dv*dv).sum((1,2))
            assert np.allclose(ratio,arr('velratio')[hit],atol=1e-5)
            assert np.isnan(arr('velrate')[~hit]).all()
            assert np.all(arr('velrate')[hit]==(arr('velratio')[hit]>.5001))
            prob=arr('prob')
            delta=prob[hit,None]-prob[~hit]
            assert abs(((delta>0)+.5*(delta==0)).mean()-run['auc'][domain+'_'+split])<1e-8
            for k in ['mask_share','mask_recall','mask_iou','fg_mae','bg_mae']:
                assert (arr(k)>=0).all() and (arr(k)<=1.00001).all()
    print(d.name,'verified',run.get('main_max_abs_diff',''))

if __name__=='__main__':
    files=sorted(Path('runs/ab').glob('*/ab_metrics.csv'))
    assert files
    for path in files:check(path.parent)
    print('Runs verified',len(files))
