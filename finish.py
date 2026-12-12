"""Evaluate finished runs, validate provenance, then build figures and videos."""
import subprocess,sys,time,json,hashlib
from pathlib import Path
def execute(*args):
    subprocess.run([sys.executable,'-u',*args],check=True)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for seed in [17,29,43]:
    for model in ['J','Jplus','A','P','W']:
        d=Path('runs/main')/f'{model}_{seed}'
        while not (d/'final.pt').exists():
            if '--watch' not in sys.argv:raise RuntimeError(f'Train {d} first')
            log=Path('training.log')
            if log.exists() and time.time()-log.stat().st_mtime>900:raise RuntimeError('No training progress in 15 min')
            time.sleep(15)
        cfg=json.loads((d/'config.json').read_text())
        assert cfg['pilot.py']==digest('pilot.py') and cfg['trajectories.py']==digest('trajectories.py')
        if not (d/'metrics.csv').exists():
            execute('evaluate.py','--kind',model,'--seed',str(seed))
        meta=json.loads((d/'probe.json').read_text())
        assert meta['checkpoint_sha256']==digest(d/'final.pt') and meta['evaluation_sha256']==digest('evaluate.py')
    if seed==17:execute('video.py')
    execute('summarize.py')
print('All complete')
