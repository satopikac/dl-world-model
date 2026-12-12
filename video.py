r"""Make a 1080p CPU-only trajectory presentation from evaluate.py results.

D:\Programs\miniconda\envs\d2l\python.exe video.py --root runs/main --seed 17 --out media
Requires Pillow, NumPy, ffmpeg and Microsoft YaHei. The optional second film
replays P and W on CPU with PyTorch. Only the plots use the trajectory probe.
"""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1920, 1080)
INK = '#142B40'
SOFT = '#4C6479'
PAPER = '#EEF3F6'
TEAL = '#00766D'
AMBER = '#9A4A05'
BLUE = '#1D579F'
PALETTE = ('#FF6666', '#39E3F9')
NAMES = {'T': '真实轨迹', 'P': '像素预测', 'W': '前景加权', 'A': '冻结自编码器',
         'J': '联合表征预测', 'Jplus': '背景一致性', 'CV': '匀速外推',
         'Praw': '原生解码', 'Wraw': '原生解码'}
MAIN = ['T','P','W','A','J','Jplus']
RAW = ['T','P','W','CV','Praw','Wraw']
DEV = ['T','P','Praw','CV','J','Jplus']
FONT_DIR = Path(os.getenv('WINDIR','C:/Windows')) / 'Fonts'


@lru_cache(None)
def font(pt,style):
    path = FONT_DIR / {'b':'msyhbd.ttc','r':'msyh.ttc','m':'consolab.ttf'}[style]
    return ImageFont.truetype(str(path),pt)


def label(d,at,msg,pt=26,color=INK,style='r',anchor='lm'):
    d.text(at, str(msg), fill=color, font=font(pt,style), anchor=anchor)


def load(root,seed,dev=False):
    data={}
    for m in (['P','J','Jplus'] if dev else MAIN[1:]):
        info=json.loads((root/f'{m}_{seed}'/'probe.json').read_text(encoding='utf8'))
        if info['smoke'] != dev or info['seed'] != seed or info['kind'] != m:
            raise ValueError(f'Wrong evaluation metadata in {m}_{seed}')
        with np.load(root/f'{m}_{seed}'/'predictions.npz',allow_pickle=False) as archive:
            for s in ['id','fast']:
                for k in ['truth','hit','contact']:
                    a=archive[s+'_'+k]
                    if s+'_'+k in data and not np.array_equal(data[s+'_'+k],a,equal_nan=True):
                        raise ValueError(f'{s} {k} mismatch for {m}')
                    data[s+'_'+k]=a
                n=len(data[s+'_truth'])
                for b in ['A','B']:
                    y=archive[f'{s}_{b}_pred']
                    if y.shape!=(n,10,2,2) or not np.isfinite(y).all():
                        raise ValueError(f'Invalid predictions in {m} {s} {b}')
                    data[s,b,m]=y
    return data


def examples(data):
    # Seed and sampling rules are fixed. Never select on the proposed method.
    rng=np.random.default_rng(1212)
    cases=[]
    for s,hit,bgs in [('id',True,'A'),('id',False,'A'),('fast',True,'AB'),('fast',False,'AB')]:
        ids=np.flatnonzero(data[s+'_hit']==hit)
        i=int(rng.choice(ids))
        for b in bgs:
            desc='同轨迹换背景' if b=='B' else '固定随机样本'
            cases.append((s,i,b,desc))
    ids=np.flatnonzero(data['fast_hit'])
    truth=data['fast_truth'][ids,-1]
    errors=np.linalg.norm(data['fast','A','J'][ids,-1]-truth,axis=-1).mean(1)
    for q in [50,90]:
        idx=np.argmin(np.abs(errors-np.percentile(errors,q)))
        cases.append(('fast',int(ids[idx]),'A',f'按 J 末帧误差选取  P{q}'))
    return cases


def scene(data,case,bgs):
    s,i,b,desc=case
    xy=data[s+'_truth'][i]
    v=xy[5]-xy[4]
    pred={'T':xy,'CV':np.concatenate((xy[:6],xy[5]+np.arange(1,11)[:,None,None]*v))}
    for m in MAIN[1:]:
        if (s,b,m) not in data: continue
        pred[m]=np.concatenate((xy[:6],data[s,b,m][i]))
    bg=bgs[s+'_'+b][i].squeeze()
    if bg.shape!=(64,64):
        raise ValueError('Expected one 64x64 background per sample')
    return dict(sample=f'{s}-{i}',fast=s=='fast',bg=b,selection=desc,
                contact=float(data[s+'_contact'][i]) if data[s+'_hit'][i] else None,
                speed=float(np.linalg.norm(v[0]-v[1])),pred=pred,gray=bg)


def replay(items,root,seed,dev=False):
    """Use the evaluation background and the simulator's 4x4 samples."""
    import torch as t
    from pilot import Model
    t.set_num_threads(2)
    with t.no_grad():
        xy=t.tensor(np.stack([z['pred']['T'][:6] for z in items]),dtype=t.float32)
        bg=t.tensor(np.stack([z['gray'] for z in items]),dtype=t.float32)
        g=(t.arange(256)+.5)/4
        d=(g-xy[...,None])**2
        mask=(d[...,0,None,:]+d[...,1,:,None]<16).float()
        cover=t.nn.functional.avg_pool2d(mask.flatten(0,1),4).reshape(len(items),6,2,64,64)
        colors=t.tensor([[240,70,70],[60,220,245]],dtype=t.float32)
        rgb=t.einsum('ntihw,ic->ntchw',cover,colors)
        frames=(rgb+bg[:,None,None]*(1-cover.sum(2,keepdim=True))).round().div(255)
        for k in (['P'] if dev else ['P','W']):
            m=Model(True)
            ckpt=Path('runs/dev01/P.pt') if dev else root/f'{k}_{seed}'/'final.pt'
            m.load_state_dict(t.load(ckpt,map_location='cpu',weights_only=True))
            m.eval()
            z=m.enc(frames.flatten(0,1)).view(len(items),6,128)
            p=m.roll(z,10)
            decoded=m.dec(p.flatten(0,1)).view(len(items),10,3,64,64)
            clips=t.cat([frames,decoded],1).mul(255).round().byte().permute(0,1,3,4,2).numpy()
            for sample,clip in zip(items,clips):
                sample[k+'raw']=clip


def tile(base,xy,truth,t,reference):
    # The 64x64 field has fixed bounds. Do not clamp off-field predictions.
    scale=2
    edge=352*scale
    canvas=base.copy()
    d=ImageDraw.Draw(canvas)
    u=edge/64
    def disc(p,r,fill,outline=None,w=2):
        x,y=p
        d.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=outline,width=w*scale)
    for j,c in enumerate(PALETTE):
        path=(xy[:t+1,j]*u).tolist()
        if len(path)>1:
            d.line([tuple(q) for q in path],c,width=3*scale,joint='curve')
        for p in path[:-1]:
            disc(p,2.6*scale,c)
    for j,c in enumerate(PALETTE):
        p=xy[t,j]*u
        disc(p,4*u,c,'#172535',1)
    if t>=6 and not reference:
        for j,c in enumerate(PALETTE):
            p=truth[t,j]*u
            q=xy[t,j]*u
            if np.linalg.norm(p-q)>4*scale:
                d.line([tuple(p),tuple(q)],'#F7F9FF',width=scale)
            disc(p,4*u,None,'#112236',5)
            disc(p,4*u,None,c,3)
    # Mark both centers even when a prediction overlaps the other ball.
    for j,c in enumerate(PALETTE):
        disc(xy[t,j]*u,(5-2*j)*scale,c,'#112236',1)
    return canvas.resize((352,352),Image.Resampling.LANCZOS)


def frame(item,k,count,t,seed,native,base):
    im=Image.new('RGB',SIZE,PAPER)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,1920,120),INK)
    collision=item['contact'] is not None
    heading=('高速' if item['fast'] else '常速')+('碰撞' if collision else '擦肩而过')
    subtitle='平滑背景 A' if item['bg']=='A' else '条纹背景 B'
    label(d,(42,39),heading,42,'white','b')
    label(d,(42,91),f"{subtitle}    /    {item['selection']}    /    {item['sample']}",23,'#C3D5E6')
    dev=item.get('dev',False)
    title='开发集预实验  ·  64 条 / 速度组' if dev else ('原生解码与坐标读出' if native else '双球运动  ·  球心坐标重绘')
    legend='实心为模型读出位置，空心环为同期真值' if not native else '下排 P、W 展示解码器输出，未叠加轨迹'
    label(d,(1035,39),title,32,'white','b','mm')
    label(d,(1035,90),'右上为原生解码，其余按球心重绘，空心环为真值' if dev else legend,23,'#B4E6E4','r','mm')
    label(d,(1879,39),f'{k:02d} / {count:02d}',40,'white','m','rm')
    label(d,(1879,90),f"相对速度 {item['speed']:.2f} px/帧    ·    种子 {seed}",22,'#C3D5E6','r','rm')
    truth=item['pred']['T']
    for index,m in enumerate(DEV if dev else RAW if native else MAIN):
        x,y=36+(index%3)*620,137+(index//3)*392
        bg='#D6EAE7' if m=='T' else '#FFFFFF'
        d.rounded_rectangle((x,y,x+606,y+378),radius=15,fill=bg)
        raw=m.endswith('raw')
        if raw:
            img=Image.fromarray(item[m][t]).resize((352,352),Image.Resampling.NEAREST)
        else:
            img=tile(base,item['pred'][m],truth,t,m=='T')
        im.paste(img,(x+13,y+13))
        tx=x+388
        tag={'T':'GT','Jplus':'J+','Praw':'P  RGB','Wraw':'W  RGB'}.get(m,m)
        label(d,(tx,y+54),tag,40,TEAL if m=='T' else BLUE,'m')
        label(d,(tx,y+103),NAMES[m],27,INK,'b')
        d.line((tx,y+145,x+578,y+145),'#B5C8D1',2)
        if raw:
            label(d,(tx,y+200),'输入画面' if t<6 else '生成画面',25,SOFT)
            label(d,(tx,y+260),'64 × 64',32,INK,'m')
            label(d,(tx,y+329),'像素放大',22,SOFT)
            continue
        if m=='T' and (native or dev):
            label(d,(tx,y+200),'两球间距',25,SOFT)
            label(d,(tx,y+261),f'{np.linalg.norm(truth[t,1]-truth[t,0]):.2f}',46,INK,'m')
            label(d,(tx,y+329),'像素  /  球心',22,SOFT)
            continue
        metric='CV' if m=='T' else m
        pred=item['pred'][metric][t]
        err=np.linalg.norm(pred-truth[t],axis=-1).mean()
        title='匀速参照误差' if m=='T' else ('末帧位置误差' if t==15 else '本帧位置误差')
        label(d,(tx,y+200),title,25,SOFT)
        label(d,(tx,y+261),f'{err:.2f}' if t>=6 else '---',46 if err<100 else 34,INK,'m')
        status='观察阶段' if t<6 else '像素  /  两球均值'
        if t>=6 and m!='T' and ((pred<0)|(pred>=64)).any():
            status='像素  /  球心越界'
        label(d,(tx,y+329),status,22,AMBER if '越界' in status else SOFT)
    # The contact tick uses true continuous time, not a rounded frame index.
    label(d,(39,963),'观察' if t<6 else '预测',32,TEAL if t<6 else BLUE,'b')
    label(d,(39,1020),f't = {t:02d}',33,INK,'m')
    tick=lambda r: 228+r*84
    d.line((tick(0),988,tick(15),988),'#B0C3CE',5)
    if t: d.line((tick(0),988,tick(t),988),INK,5)
    for i in range(16):
        x=tick(i)
        r=12 if i==t else 7
        c=TEAL if i<6 else BLUE
        d.ellipse((x-r,988-r,x+r,988+r),c if i<=t else PAPER,outline=c,width=3)
        label(d,(x,1027),i,24,INK if i<=t else SOFT,'m','mm')
    label(d,(tick(2.5),946),'输入 6 帧',23,TEAL,'b','mm')
    label(d,(tick(13),946),'递推 10 帧',23,BLUE,'b','mm')
    if collision:
        xc=tick(item['contact'])
        d.line((xc,965,xc,1003),AMBER,4)
        label(d,(xc,946),'接触',22,AMBER,'b','mm')
    label(d,(1875,962),f"接触时刻  {item['contact']:.2f}" if collision else '未发生碰撞',25,AMBER if collision else SOFT,'b','rm')
    label(d,(1875,1017),'末帧停留' if t==15 else '每秒播放 4 帧',22,SOFT,'r','rm')
    return im


def write_movie(items,path,seed,native):
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s','1920x1080','-r','4','-i','pipe:0','-vf','fps=24,format=yuv420p','-an',
         '-c:v','libx264','-threads','3','-preset','veryfast','-crf','16','-movflags','+faststart']
    temp=path.with_suffix('.part.mp4')
    with subprocess.Popen(cmd+[str(temp)],stdin=subprocess.PIPE) as proc:
        for k,item in enumerate(items,1):
            base=Image.fromarray(item['gray'].round().astype('uint8')).convert('RGB').resize((704,704),Image.Resampling.BILINEAR)
            for t in range(16):
                img=frame(item,k,len(items),t,seed,native,base)
                if k==3 and t==15:
                    img.save(path.with_suffix('.png'))
                buf=img.tobytes()
                proc.stdin.write(buf)
            for _ in range(6): # final frame held for 1.75 s total
                proc.stdin.write(buf)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('Video encoding failed')
    temp.replace(path)
    print(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/main'))
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--out',type=Path,default=Path('media'))
    p.add_argument('--skip-native',action='store_true')
    p.add_argument('--dev',action='store_true',help='Use the three dev01 smoke evaluations and P decoder')
    a=p.parse_args()
    if not shutil.which('ffmpeg'):
        p.error('ffmpeg missing from PATH')
    a.out.mkdir(exist_ok=True,parents=True)
    data=load(a.root,a.seed,a.dev)
    with np.load(a.root/'backgrounds.npz',allow_pickle=False) as bg:
        bgs=dict(bg)
        items=[scene(data,c,bgs) for c in examples(data)]
    manifest=dict(smoke=a.dev,seed=a.seed,selection_seed=1212,seconds_per_example=5.5,
                  order=[{k:v for k,v in s.items() if k not in ('gray','pred')} for s in items])
    (a.out/('dev_cases.json' if a.dev else 'cases.json')).write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    if a.dev:
        for s in items: s['dev']=True
        replay(items,a.root,a.seed,True)
        write_movie(items,a.out/'dev01.mp4',a.seed,False)
        return
    write_movie(items,a.out/'motion.mp4',a.seed,False)
    if not a.skip_native:
        replay(items,a.root,a.seed)
        write_movie(items,a.out/'decoder.mp4',a.seed,True)


if __name__=='__main__':
    main()
