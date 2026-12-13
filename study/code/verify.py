from pathlib import Path
import hashlib,sys,json,csv,zipfile
base=Path(__file__).resolve().parents[1]
expected={}
for name,arch,seed in [('scale50',a,s) for a in ['gru','transformer'] for s in [17,29,43]]+[('scale100',a,17) for a in ['gru','transformer']]:
 for k in ['W','P','Jplus','J','A']:expected[base/'data'/name/arch/(k+'_'+str(seed))]=(arch,k,seed)
for path,(a,k,s) in expected.items():
 cfg=json.loads((path/'config.json').read_text())
 assert (cfg['architecture'],cfg['kind'],cfg['seed'])==(a,k,s)
 assert cfg['n']==cfg['epochs']*1000 and cfg['batch']==256
assert len(list((base/'data/ablation').glob('*/config.json')))==12
for path in (base/'data').glob('**/config.json'):
 folder=path.parent
 for n in ['train.jsonl','probe.json','metrics.csv.gz','predictions.npz','frozen.pt','replay.json']:assert (folder/n).stat().st_size>0,(folder,n)
 assert json.loads((folder/'probe.json').read_text())['checkpoint_sha256']==json.loads((folder/'replay.json').read_text())['sha256']
with open(base/'SHA256SUMS') as f:
 for l in f:
    h,n=l.rstrip().split('  ',1)
    assert hashlib.sha256((base/n).read_bytes()).hexdigest()==h,n
print('Archive intact. 40 main runs, 12 supplementary runs.')
