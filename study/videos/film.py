import json,subprocess,imageio_ffmpeg as ff,numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from pathlib import Path
p=np.load('review17.npz');D=json.load(open('seed17.json'));cases=D['examples']
@lru_cache(None)
def font(n):return ImageFont.truetype(__import__('matplotlib.font_manager',fromlist=['findfont']).findfont('DejaVu Sans'),n)
white='#f0f6fc';soft='#aac0d4';mint='#6ce0c4'
def frame(native,i,t):
 im=Image.new('RGB',(1600,1000),'#0c1d2c');dr=ImageDraw.Draw(im)
 def L(x,y,text,n=24,c=white,anc='lm'):dr.text((x,y),text,font=font(n),fill=c,anchor=anc)
 L(44,46,'Pixel predictions   /   Native decoder' if native else 'Position forecasts   /   Linear probe',38)
 L(1554,46,'High speed    %02d / 04    Case %04d'%(i+1,cases['ids'][i]),26,mint,'rm')
 L(44,98,('All models see the first 6 frames. The next 10 frames are decoder outputs.' if native else 'Predictions are filled. White rings show true positions. Lines trace motion.'),24,soft)
 L(1554,98,'Contact at t = %.2f'%p['contact'][i],23,soft,'rm')
 keys=['T','P','A','W'] if native else ['T','J','Jplus','W']
 labels=['Ground truth','P   Uniform pixels','A   Autoencoder','W   Weighted pixels'] if native else ['Ground truth','J   Joint embedding','J+   Paired views','W   Weighted pixels']
 size=323
 for j,k in enumerate(keys):
  x=164+355*j
  L(x+size/2,152,labels[j],26,mint if j==3 else white,'mm')
  for row,a in enumerate(['gru','transformer']):
   y=183+340*row
   if not j:L(79,y+size/2,'GRU' if not row else 'Transformer',21,white,'mm')
   if native:
    pix=p['real'][i,t] if j==0 or t<6 else p[a+k][i,t-6]
    patch=Image.fromarray(pix.transpose(1,2,0)).resize((size,size),Image.Resampling.NEAREST)
   else:
    patch=Image.new('RGB',(size,size),'#182f42');g=ImageDraw.Draw(patch)
    for z in range(0,size,40):g.line((z,0,z,size),'#20394b');g.line((0,z,size,z),'#20394b')
    gt=cases['gt'][i];seq=gt if not j else gt[:6]+D[a+'_'+k]['examples'][i]
    for b,c in enumerate(['#ff8265','#64d8ff']):
     pts=[tuple(v*size/64 for v in f[b]) for f in seq[:t+1]]
     if t:g.line(pts,c,3)
     g.ellipse([pts[-1][0]-20,pts[-1][1]-20,pts[-1][0]+20,pts[-1][1]+20],fill=c)
    if t>=6 and j:
     for b in (0,1):
      cx,cy=[v*size/64 for v in gt[t][b]];g.ellipse([cx-20,cy-20,cx+20,cy+20],outline=white,width=2)
   im.paste(patch,(x,y));dr.rectangle((x,y,x+size,y+size),outline='#426071')
 for h in range(16):
  x=164+88*h;dr.rounded_rectangle((x,881,x+79,893),4,fill=('#86afdb' if h<6 else mint) if h<=t else '#2a4052')
 L(164,943,('Observed' if t<6 else 'Predicted')+'   t = %02d'%t,26,mint)
 L(1554,943,'Seed 17   /   Background A   /   64 × 64 px   /   Slow playback',22,soft,'rm')
 return im
for native,name in [(True,'decoder'),(False,'trajectories')]:
 proc=subprocess.Popen([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x1000','-framerate','10','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',name+'.mp4'],stdin=subprocess.PIPE)
 for i in range(4):
  for t in range(16):
   im=frame(native,i,t)
   if t==15 and i==1:im.save(name+'.png');im.resize((600,375)).save('/tmp/'+name+'17.png')
   raw=im.tobytes()
   for _ in range(18 if t==15 else 5):proc.stdin.write(raw)
 proc.stdin.close();assert proc.wait()==0
 print(name,ff.count_frames_and_secs(name+'.mp4'))
