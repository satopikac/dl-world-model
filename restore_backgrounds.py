from evaluate import backgrounds, save_npz
from pathlib import Path
p=Path('runs/main/backgrounds.npz')
if not p.exists():
    data={}
    for i,s in enumerate(['id','fast']):
        bg=backgrounds(2000,303+i)
        for j,v in enumerate('AB'):
            data[s+'_'+v]=bg[:,j].cpu().numpy()
    save_npz(p,data)
