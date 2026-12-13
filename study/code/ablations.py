"""Generate isolated seed-17 sensitivity tests without changing the main code."""
import sys,subprocess,fcntl,os,time,shutil,json
from pathlib import Path
root=Path('supplement/tests')
jobs=[('E0','gru','W',512,100,32)]
jobs += [('E4',a,'P',50000,50,256) for a in ['transformer','gru']]
jobs += [('E5', 'gru',k,n,30,200) for n in [20000,10000,2000] for k in ['W','P','J']]
def prepare(e,a,k,n,ep,b):
 dest=root/f'{e}_{a}_{n}_{k}'
 dest.mkdir(exist_ok=True,parents=True)
 for name in ['pilot','train','trajectories','validation100','evaluate']:
  src=Path('scale50')/a/(name+'.py')
  code=src.read_text()
  if name=='train':
   code=code.replace('config=dict(architecture=',f'config=dict(study="{e}",architecture=')
   if e=='E4':
    code=code.replace("if kind=='P': return F.l1_loss(output,target)","if kind=='P': return F.l1_loss(output,target)+.1*(sigreg(z[::2])+sigreg(z[1::2]))/2")
   if e=='E5':
    code=code.replace('xy,_=dataset(100,a.n)','''xy,labels=dataset(100,20000)
    # Nested subsets are prefixes within each class, always balanced.
    pool=t.cat([t.where(labels==v)[0][:a.n//2] for v in (True,False)])
    xy=xy[pool]''').replace('bgs=t.rand(a.n,','bgs=t.rand(20000,').replace('    for seed in a.seeds:', '    bgs=bgs[pool]\n    for seed in a.seeds:')
    code=code.replace('steps=math.ceil(a.n/a.batch)','steps=20000//a.batch').replace("perm=t.randperm(a.n,generator=t.Generator().manual_seed(seed*1000+epoch),device='cpu').cuda()", """gen=t.Generator().manual_seed(seed*1000+epoch)
        perm=t.cat([t.randperm(a.n,generator=gen) for _ in range(20000//a.n)]).cuda()
        assert len(perm)==steps*a.batch==20000""")
    assert 'bgs=bgs[pool]' in code and 'assert len(perm)' in code
   if e=='E0':
    code=code.replace('        records.append(row)',"""        if epoch in (0,9,24,49,74,99):
            with t.no_grad():
                scores=[]
                for v in [100,106]:
                    q=xy if v==100 else dataset(v,a.n)[0]
                    bg=bgs if v==100 else t.rand(a.n,2,8,8,device='cuda',generator=t.Generator(device='cuda').manual_seed(306))*70+15
                    scores.append(t.stack([objective(m,frames(q[j:j+32],bg[j:j+32],False,0),kind,10) for j in range(0,a.n,32)]).mean().item())
                row.update(train10=scores[0],holdout10=scores[1])
        records.append(row)""")
  out=dest/src.name
  if out.exists():assert out.read_text()==code
  else:out.write_text(code)
 return dest
if __name__=='__main__':
 for args in jobs:
  e,a,k,n,ep,b=args
  with open('supplement/'+e+a+k+str(n)+'.lock','w') as l:
   try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   dest=prepare(*args);folder=dest/'runs/main'/f'{k}_17'
   if '--prepare' in sys.argv or (folder/'metrics.csv').exists():continue
   print(time.ctime(),dest,flush=True)
   def call(*cmd):subprocess.run([sys.executable,'-u',*cmd],check=True,cwd=dest)
   if not (folder/'final.pt').exists():call('train.py','--models',k,'--seeds','17','--epochs',str(ep),'--batch',str(b),'--n',str(n))
   call('evaluate.py','--kind',k,'--seed','17')
 print('EXTRA_FINISHED')
