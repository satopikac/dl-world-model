"""Package completed runs. Keep exact predictions and losslessly gzip CSV."""
from pathlib import Path
import sys,shutil,gzip,hashlib,json
root=Path(__file__).resolve().parents[1]
def pack(src):
 for f in sorted(src.glob('**/metrics.csv')):
    d=f.parent
    if d.parts[-3:-1]!=('runs','main'):continue
    rel=d.relative_to(src)
    if rel.parts[0]=='supplement': name=Path('ablation')/rel.parts[2]
    else:name=Path(rel.parts[0])/rel.parts[1]/d.name
    out=root/'data'/name;out.mkdir(exist_ok=True,parents=True)
    dest=out/'metrics.csv.gz'
    if not dest.exists():dest.write_bytes(gzip.compress(f.read_bytes(),compresslevel=5,mtime=0))
    assert gzip.decompress(dest.read_bytes())==f.read_bytes()
    for key in ['config.json','train.jsonl','probe.json','predictions.npz','replay.json','frozen.pt']:
        if (d/key).exists():shutil.copyfile(d/key,out/key)
if __name__=='__main__':pack(Path(sys.argv[1]))
