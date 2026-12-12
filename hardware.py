from pathlib import Path
import json, csv
files=list(Path('runs/main').glob('*/train.jsonl'))
assert len(files)==15
with open('results/hardware.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','seed','unique_train','batch','epochs','updates','seconds','peak_MiB','eval_MiB'])
 for file in sorted(files):
    logs=list(map(json.loads,file.read_text().splitlines()))
    cfg=json.loads(file.with_name('config.json').read_text())
    assert [r['epoch'] for r in logs]==list(range(1,31))
    assert (cfg['n'],cfg['batch'])==(20000,64)
    w.writerow([cfg['kind'],cfg['seed'],cfg['n'],64,30,9390,round(sum(r['seconds'] for r in logs),2),max(r['peak_MiB'] for r in logs),json.loads(file.with_name('probe.json').read_text())['peak_MiB']])
