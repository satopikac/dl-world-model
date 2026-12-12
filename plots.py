from history import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
colors=['#808891','#04786d','#bd5929']
a=list(csv.DictReader(open('results/history.csv')))
with open('results/paired_summary.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','fast','rank','lo','hi','hit','miss','sep','true','still'])
 for k in ['P','W','A','J','Jplus']:
    for s in '01':
        x=np.array([[float(i[q]) for q in ['rank','hit','miss','separation','truth','repeated']] for i in a if i['model']==k and i['fast']==s]).reshape(3,512,6).mean(0)
        ci=np.percentile(np.random.RandomState(1).choice(x[:,0],(10000,512)).mean(1),[2.5,97.5])
        w.writerow([k,s,x[:,0].mean(),*ci,*x.mean(0)[1:]])
fig,ax=plt.subplots(figsize=(3.48,1.96))
r=list(csv.DictReader(open('results/contact.csv',encoding='utf-8-sig')))
for c,k in zip(colors,['P','W','J']):
 x,y,d=np.array([[float(i[q]) for q in ('tau','error','ci_half')] for i in r if i['model']==k]).T
 ax.plot(x,y,color=c,marker='o',ms=2.8,label=k)
 ax.fill_between(x,y-d,y+d,color=c,alpha=.2)
ax.axvline(0,color='k',lw=.7,ls=':')
ax.set(xlabel='距接触时刻（帧）',ylabel='位置误差（像素）',ylim=(0,19))
ax.legend(ncol=3,frameon=False,loc='upper left')
fig.tight_layout(pad=.35);fig.savefig('contact.svg')
fig,ax=plt.subplots(1,2,figsize=(3.46,1.83))
xy=pairs(1,20)[7].cpu().numpy()
for j,b in enumerate(ax):
 b.set(xlim=(0,64),ylim=(64,0),aspect='equal')
 b.set_title(['碰撞','未碰撞'][j],fontsize=9)
 b.set_xticks([]);b.set_yticks([]);b.set_facecolor('#f2f4f7')
 for i,col in enumerate(['#c0452b','#006a92']):
    x,y=xy[j,:,i].T
    b.plot(x[:6],y[:6],'-',color=col,lw=2)
    b.plot(x[5:],y[5:],'--',color=col,lw=1)
    b.add_patch(plt.Circle((x[5],y[5]),4,color=col))
    b.scatter(x[-1],y[-1],s=22,facecolor='white',edgecolor=col)
fig.tight_layout(pad=.25);fig.savefig('pair.svg')

