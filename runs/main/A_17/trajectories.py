"""Generate reproducible continuous two-disc trajectories. Python 3.10+, no dependencies."""
import math, random, json, argparse
from collections import Counter
from pathlib import Path

def scene(rng, fast, hit):
    # Relative motion has closest approach b at time tau without contact.
    while True:
        a = rng.uniform(0, 2*math.pi)
        u, v = math.cos(a), math.sin(a)
        speed = rng.uniform(3.8,4.4) if fast else rng.uniform(2.4,3.2)
        b = rng.choice([-1,1])*rng.uniform(*((2,7) if hit else (9,14)))
        tc = rng.uniform(7.5,10.5)
        d = math.sqrt(64-b*b) if hit else 0
        tau = tc+d/speed
        nx,ny = (-d*u-b*v)/8, (-d*v+b*u)/8
        cx,cy = rng.uniform(24,40),rng.uniform(24,40)
        dx,dy = rng.uniform(-.4,.4),rng.uniform(-.4,.4)
        frames = []
        for t in range(16):
            x,y = speed*(t-tau)*u-b*v,speed*(t-tau)*v+b*u
            if hit and t>tc:
                impulse = 2*speed*d/8*(t-tc)
                x,y = x+impulse*nx,y+impulse*ny
            X,Y = cx+dx*(t-tc),cy+dy*(t-tc)
            frames.append([X+x/2,Y+y/2,X-x/2,Y-y/2])
        if all(4<=p<=60 for f in frames for p in f):
            return dict(hit=hit,contact=tc if hit else None,speed=speed,b=b,xy=frames)

def check(s):
    f=s['xy']
    for t,(x,y,X,Y) in enumerate(f):
        assert math.hypot(x-X,y-Y)>=8-1e-7
        if t and not (s['hit'] and t-1<s['contact']<t):
            a,b,c,d=[p-q for p,q in zip(f[t],f[t-1])]
            assert abs(math.hypot(a-c,b-d)-s['speed'])<1e-7
    def vel(t):
        return [p-q for p,q in zip(f[t+1],f[t])]
    a,b=vel(0),vel(14)
    assert abs(sum(x*x for x in a)-sum(x*x for x in b))<1e-7
    assert all(abs(a[i]+a[i+2]-b[i]-b[i+2])<1e-7 for i in (0,1))
    assert (math.dist(a,b)>1e-6)==s['hit']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    counts=Counter()
    stream=args.out.open('x') if args.out else None
    for seed,(split,n) in enumerate([('train',20000),('val',2000),('probe',2000),('id',2000),('fast',2000)],100):
        rng=random.Random(seed)
        labels=[True,False]*(n//2)
        rng.shuffle(labels)
        for i,h in enumerate(labels):
            s=scene(rng,split=='fast',h)
            check(s)
            counts[split,h]+=1
            if stream:
                print(json.dumps(dict(id=f'{split}-{i}',split=split,**s)),file=stream)
    if stream:
        stream.close()
    print(counts)
