import time,sys,subprocess
from pathlib import Path
for seed in [17,29,43]:
    for k in 'W2 W5 W20 W50 W100 Bplain Bcolor Boracle Bmotion Brandom'.split():
        d=Path('runs/ab')/f'{k}_{seed}'
        while not (d/'final.pt').exists():
            if '--watch' not in sys.argv:raise RuntimeError(d)
            if time.time()-max(x.stat().st_mtime for x in Path('runs/ab').glob('*/train.jsonl'))>1200:raise RuntimeError('training stalled')
            time.sleep(25)
        if not (d/'ab_metrics.csv').exists():
            subprocess.run([sys.executable,'-u','ab_eval.py','--kind',k,'--seed',str(seed)],check=True)
subprocess.run([sys.executable,'ab_verify.py'],check=True)
