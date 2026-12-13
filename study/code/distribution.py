import random,math,sys,csv,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base.trajectories import scene,check
root=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'wm'})
out=[]
fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained')
labels=['Initial separation (px)','Initial centroid X (px)','Initial centroid Y (px)','Relative heading (deg)','Contact time (frame)','Last observed separation (px)']
bins=[np.linspace(10,55,36),np.linspace(16,48,33),np.linspace(16,48,33),np.linspace(0,360,37),np.linspace(7.5,10.5,25),np.linspace(0,40,41)]
allsets={}
for seed,n,title in [(100,20000,'Train 20k'),(100,50000,'Train 50k'),(100,100000,'Train 100k'),(101,512,'Validation'),(105,512,'Selection probe'),(102,2000,'Test probe'),(103,2000,'In range'),(104,2000,'High speed')]:
 rng=random.Random(seed);y=[True,False]*(n//2);rng.shuffle(y)
 data=[];seen=set()
 for hit in y:
    s=scene(rng,seed==104,hit);check(s)
    q=np.array(s['xy']).reshape(16,2,2)
    seen.add(hashlib.sha256(q.astype('f').tobytes()).digest())
    d=q[:,0]-q[:,1];u=d[1]-d[0]
    data.append([np.linalg.norm(d[0]),*q[0].mean(0),np.degrees(np.arctan2(u[1],u[0]))%360,s['contact'] if hit else np.nan,np.linalg.norm(d[5])])
 assert len(seen)==n
 for key,v in allsets.items():
    if seed!=100:assert not v.intersection(seen),(key,title)
 allsets[title]=seen
 data=np.array(data)
 for j,(ax,name,b) in enumerate(zip(axes.flat,labels,bins)):
    x=data[:,j];x=x[np.isfinite(x)]
    assert x.min()>=b[0] and x.max()<=b[-1],(name,x.min(),x.max())
    ax.hist(x,bins=b,density=True,histtype='step',label=title,lw=1.15);ax.set_xlabel(name)
    if j%3==0:ax.set_ylabel('Density')
    out.append([title,seed,name,len(x),x.min(),*np.percentile(x,[10,50,90]),x.max()])
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
for ext in ['png','svg']:fig.savefig(root/'figures'/('distribution.'+ext),dpi=200)
with open(root/'tables/distribution.csv','w') as f:
 w=csv.writer(f);w.writerow('split seed metric n min p10 median p90 max'.split());w.writerows(out)
