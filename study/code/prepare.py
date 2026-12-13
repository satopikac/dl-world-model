"""Prepare immutable code variants in a fresh working directory."""
from pathlib import Path
import sys,os,shutil,hashlib,json
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import scale100,ablations
def setup(path):
 path.mkdir(parents=True,exist_ok=True)
 os.chdir(path)
 for p in (src/'base').glob('*.py'):
    dst=Path(p.name)
    if dst.exists():assert dst.read_bytes()==p.read_bytes(),dst
    else:shutil.copyfile(p,dst)
 for a in ['gru','transformer']:
    scale100.prepare(a)
    folder=Path('scale50')/a
    folder.mkdir(exist_ok=True,parents=True)
    for p in (Path('scale100')/a).glob('*.py'):
        data=p.read_text()
        if p.name=='train.py':data=data.replace('default=100000)','default=50000)').replace('default=100)','default=50)')
        if p.name=='verify.py':data=data.replace('len(log)==100','len(log)==50')
        dst=folder/p.name
        if dst.exists():assert dst.read_text()==data,dst
        else:dst.write_text(data)
 for args in ablations.jobs:ablations.prepare(*args)
 for cfg in (src.parent/'data').glob('**/config.json'):
    rel=cfg.parent.relative_to(src.parent/'data')
    p=Path('supplement/tests')/rel.name if rel.parts[0]=='ablation' else rel.parent
    for f,v in json.loads(cfg.read_text()).items():
        if f.endswith('.py'):assert hashlib.sha256((p/f).read_bytes()).hexdigest()==v,(p,f)
 print('Source hashes agree with every archived training configuration.')
if __name__=='__main__':setup(Path(sys.argv[1]).resolve())
