from pathlib import Path
import numpy as np,csv
with open('results/bounce.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','seed','split','rate','ratio','last','center','count','velrate','velratio'])
 for file in sorted(Path('runs/main').glob('*/predictions.npz')):
    a=np.load(file)
    for s in ['id','fast']:
        y=a[s+'_truth']
        cv=y[:,5]+10*(y[:,5]-y[:,4])
        b=a[s+'_hit']&(cv.min((1,2))>=4)&(cv.max((1,2))<=60)
        target=y[b,-1]
        delta=target-cv[b]
        def test(p):
            alpha=((p-cv[b])*delta).sum((1,2))/(delta**2).sum((1,2))
            return (alpha>.5).mean(),alpha.mean()
        pred=a[s+'_A_pred'][b,-1]
        row=[*file.parent.name.split('_'),s,*test(pred),test(y[b,5])[0],test(32)[0],b.sum()]
        delta=(target-y[b,-3])/2-(y[b,5]-y[b,4])
        dv=(pred-a[s+'_A_pred'][b,-3])/2-(y[b,5]-y[b,4])
        alpha=(dv*delta).sum((1,2))/(delta**2).sum((1,2))
        row.extend([(alpha>.5001).mean(),alpha.mean()])
        print(row) if s=='fast' else None
        w.writerow(row)

