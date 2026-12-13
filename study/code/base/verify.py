from pathlib import Path
import csv,json,numpy as np,hashlib
seconds=0
for d in Path('runs/main').glob('*_*'):
    if not d.is_dir(): continue
    log=[json.loads(x) for x in (d/'train.jsonl').read_text().splitlines()]
    assert len(log)==30
    seconds+=sum(r['seconds'] for r in log)
    pred=np.load(d/'predictions.npz')
    rows=list(csv.DictReader((d/'metrics.csv').open()))
    assert len(rows)==8000
    for s in ('id','fast'):
        for b in 'AB':
            p=pred[s+'_'+b+'_pred']
            gt=pred[s+'_truth'][:,6:]
            errs=np.linalg.norm(p-gt,axis=-1).mean(2)
            rs=[r for r in rows if r['split']==s and r['bg']==b]
            assert len(rs)==2000
            assert np.allclose(errs[:,-1],[float(r['fde']) for r in rs],atol=1e-5)
            assert np.allclose(errs.mean(1),[float(r['ade']) for r in rs],atol=1e-5)
    print(d.name,'OK')
print('train hours',seconds/3600)
