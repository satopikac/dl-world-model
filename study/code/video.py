"""Render true and constant-velocity paths plus four models, shared test scenes."""
import numpy as np,csv,subprocess,imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from functools import lru_cache
import matplotlib.font_manager as fm
root=Path(__file__).resolve().parents[1];out=root/'videos';out.mkdir(exist_ok=True)
models=['P','J','Jplus','W'];arches=['gru','transformer']
def load(a,k):return np.load(root/'data/scale100'/a/(k+'_17')/'predictions.npz')
z={(a,k):load(a,k) for a in arches for k in models}
gt=z['gru','W']['fast_truth'].astype(float)
hit=z['gru','W']['fast_hit']
pred={key:f['fast_A_pred'] for key,f in z.items()}
for f in z.values():assert np.array_equal(gt,f['fast_truth'])
cv=gt[:,5,None]+np.arange(1,11)[None,:,None,None]*(gt[:,5,None]-gt[:,4,None])
ids=np.flatnonzero(hit);rng=np.random.default_rng(1212)
err=np.linalg.norm(pred['gru','W'][ids,-1]-gt[ids,-1],axis=-1).mean(1)
cases=[(int(rng.choice(ids)),'Random hit'),(int(rng.choice(np.flatnonzero(~hit))),'Random miss')]+[(int(ids[np.argsort(err)[i]]),q) for i,q in [(499,'Median'),(899,'P90'),(989,'P99')]]
@lru_cache(None)
def font(n):return ImageFont.truetype(fm.findfont('DejaVu Sans'),n)
def series(i,a):return [gt[i,6:],cv[i]]+[pred[a,k][i] for k in models]
def frame(j,t):
 i,tag=cases[j];im=Image.new('RGB',(1920,1024),'#0c2133');g=ImageDraw.Draw(im)
 def label(x,y,s,n=22,c='#eaf1f6',anchor='lm'):g.text((x,y),s,font=font(n),fill=c,anchor=anchor)
 label(42,48,'Two-body forecasting    /    High-speed test',36)
 label(1874,48,f'{tag}   ·   ID {i}   ·   {j+1} / {len(cases)}',27,'#72ddc9','rm')
 label(42,100,'Solid discs: forecast      Rings: ground truth      CV uses true positions at t = 4 and 5.      Distances are in pixels.',22,'#b4c8d9')
 for row,a in enumerate(arches):
  y=178+355*row;label(83,y+132,['GRU','Transformer'][row],20,anchor='mm')
  for col,F in enumerate(series(i,a)):
   x=166+287*col
   if not row:label(x+134,147,['Truth','CV','P','J','J+','W'][col],26,'#77e6cb' if col==5 else '#fff','mm')
   patch=Image.new('RGB',(536,536),'#18364a');d=ImageDraw.Draw(patch)
   for m in range(0,536,67):
    d.line((m,0,m,536),'#254356',2);d.line((0,m,536,m),'#254356',2)
   seq=np.concatenate([gt[i,:6],F])*536/64
   for b,color in enumerate(['#ff875d','#66e2fb']):
    track=[tuple(v) for v in seq[:t+1,b]]
    if t:d.line(track,color,5)
    u,v=track[-1]
    d.ellipse((u-33,v-33,u+33,v+33),fill=color)
   if t>=6 and col:
    for u,v in gt[i,t]*536/64:d.ellipse((u-33,v-33,u+33,v+33),outline='white',width=4)
   im.paste(patch.resize((268,268),Image.Resampling.LANCZOS),(x,y))
   delta=np.linalg.norm(seq[t]*64/536-gt[i,t],axis=-1).mean()
   s='Observed' if t<6 else ('Reference' if not col else ('FDE' if t==15 else 'Error')+f'  {delta:.2f}')
   label(x+134,y+298,s,21,'#ace1dd','mm')
 for n in range(16):
  x=166+107*n;g.rectangle([x,897,x+99,907],fill=('#8bb1cf' if n<6 else '#78dcbf') if n<=t else '#30495a')
 label(166,959,('Observed' if t<6 else 'Forecast')+f'   ·   t = {t}',25)
 label(1860,959,'Seed 17    /    Background A    /    Frozen linear readout    /    Same trajectory in both rows',21,'#a6bdce','rm')
 return im
cmd=[ff.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-s','1920x1024','-pix_fmt','rgb24','-r','10','-i','-','-c:v','libx264','-crf','16','-preset','veryfast','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'all-models.mp4')]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
with (out/'all-cases.csv').open('w') as file:
 w=csv.writer(file);w.writerow('start_s case_id selection arch CV P J Jplus W'.split())
 for j,(i,tag) in enumerate(cases):
  for a in arches:w.writerow([10*j,i,tag,a]+[round(np.linalg.norm(q[-1]-gt[i,-1],axis=-1).mean(),5) for q in series(i,a)[1:]])
  for t in range(16):
   im=frame(j,t)
   if t==15 and j==2:im.save(out/'all-models.png')
   raw=im.tobytes()
   for _ in range(25 if t==15 else 5):p.stdin.write(raw)
p.stdin.close();assert p.wait()==0
assert ff.count_frames_and_secs(str(out/'all-models.mp4'))==(500,50)
