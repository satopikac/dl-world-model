"""Post-hoc per-colour error and motion spread audit."""
from pathlib import Path
import csv,numpy as np
out=Path('results/by_ball.csv')
with out.open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','seed','split','hit','ball','fde','across_scene_std','speed','true_speed'])
    for path in sorted(Path('runs/main').glob('*/predictions.npz')):
        data=np.load(path)
        for s in ['id','fast']:
            for hit in [True,False]:
                mask=data[s+'_hit']==hit
                p=data[s+'_A_pred'][mask]
                y=data[s+'_truth'][mask]
                def speed(z):
                    return np.linalg.norm(z[:,-1]-z[:,-3],axis=-1).mean(0)/2
                vals=[np.linalg.norm(p[:,-1]-y[:,-1],axis=-1).mean(0),p[:,-1].std(0).mean(1),speed(p),speed(y)]
                for i,ball in enumerate(['red','cyan']):
                    row=[*path.parent.name.split('_'),s,int(hit),ball,*[float(v[i]) for v in vals]]
                    w.writerow(row)
                    if s=='fast' and hit:print(path.parent.name,ball,*(round(v,2) for v in row[5:]))
