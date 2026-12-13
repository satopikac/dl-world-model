import argparse,subprocess,sys
from pathlib import Path
import prepare
p=argparse.ArgumentParser()
p.add_argument('workdir',type=Path)
p.add_argument('--budget',choices=['scale50','scale100','both'],default='both')
p.add_argument('--arch',choices=['gru','transformer','both'],default='both')
p.add_argument('--kind',choices=['P','A','J','Jplus','W','all'],default='all')
p.add_argument('--seed',type=int,choices=[17,29,43])
p.add_argument('--execute',action='store_true')
a=p.parse_args()
if a.seed in (29,43) and a.budget=='scale100':p.error('Only 17 was run at 100k.')
prepare.setup(a.workdir.resolve())
def run(path,*args):
 print(path,*args,flush=True)
 if a.execute:subprocess.run([sys.executable,'-u',*args],check=True,cwd=path)
for budget,seeds in [('scale100',[17]),('scale50',[17,29,43])]:
 if a.budget not in ('both',budget):continue
 for arch in ['gru','transformer']:
    if a.arch not in ('both',arch):continue
    folder=Path(budget)/arch
    for seed in seeds:
        if a.seed and seed!=a.seed:continue
        for k in ['W','P','Jplus','J','A']:
            if a.kind not in ('all',k):continue
            d=folder/'runs/main'/f'{k}_{seed}'
            if not (d/'final.pt').exists():run(folder,'train.py','--models',k,'--seeds',str(seed))
            if not (d/'metrics.csv').exists():run(folder,'evaluate.py','--kind',k,'--seed',str(seed))
            if not (d/'replay.json').exists():run('.',str(prepare.src/'probes.py'),str(d))
