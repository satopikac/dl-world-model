from pathlib import Path
import hashlib,json
if __name__=='__main__':
    for row in Path('MIGRATION.sha256').read_text(encoding='utf8').splitlines():
        expected,name=row.split('  ',1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
            raise ValueError(name)
    d=Path('runs/ab/W2_17')
    cfg=json.loads((d/'config.json').read_text())
    for f in ('ab_train.py','pilot.py','trajectories.py'):
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==cfg[f]
    assert len(list(Path('runs/main').glob('*/final.pt')))==15
    print('Migration snapshot verified. Checkpoint: W2_17 epoch 4.')
