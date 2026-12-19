"""Blind diagnostic on exhaustively specified unseen functions, with no EDA proxy."""
import json, random, time, sys, resource, argparse
from build import *

def columns(n):
    size=1<<n
    m=(1<<size)-1
    return tuple((m//((1<<(1<<i))+1))<<(1<<i) for i in range(n))
def generate(k=80,n=8):
    r=random.Random(779033)
    x=columns(n);m=(1<<(1<<n))-1
    seen=set()
    for kind in ('trees','mux','compare','redundant','dontcare'):
        i=0
        while i<k:
            a,b,c,d,e,f,g,h=r.sample(x,8)
            a,b,c,d,e,f,g,h=(v^r.choice([0,m]) for v in [a,b,c,d,e,f,g,h])
            kk=i%4+3
            leaves=x
            if kind in ('trees','dontcare'):
                pool=[a,b,c,d,e,f,g,h][:kk+1]
                while len(pool)>1:
                    r.shuffle(pool)
                    v=simulate(r.randint(0,4),pool.pop(),pool.pop(),m)
                    pool.append(v)
                y=pool[0]
            elif kind=='mux':
                aa,bb=(a,b) if kk==3 else (simulate(r.randrange(5),a,d,m),b)
                if kk>=5:bb=simulate(r.randrange(5),b,e,m)
                y=(aa&c)|(bb&~c)
                if kk>=6:y=simulate(r.randrange(5),y,f,m)
            elif kind=='compare':
                # unsigned two-bit relational comparison in five gates or fewer
                y=((a&~b)|((m^a^b)&c&~d))&m
                kk=5
            else:
                y=((a^b)&d)|((a&b)&~d)
                leaves=tuple(r.sample([a,b,c,d,e,f,a^b,a&b],8));kk=3
            care=m if kind!='dontcare' else m&~((d^e)|(a&g))
            if (y&care) in (0,care):continue
            sig=(key(y&care,care),care)
            if sig in seen:continue
            seen.add(sig)
            yield kind,Task(leaves,y,care,kk)
            i+=1
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    p.add_argument('--beam',type=int,default=4)
    p.add_argument('--k',type=int,default=80)
    args=p.parse_args()
    data=list(generate(args.k))
    for name in args.models:
        model=load_model(name)
        t=time.process_time()
        sol,count=decode([q for _,q in data],model,args.beam)
        results={}
        for (kind,task),a in zip(data,sol):
            stats=results.setdefault(kind,[0,0,0])
            stats[1]+=1
            if a is not None:
                if not verify(task,a):raise AssertionError('invalid result')
                stats[0]+=1;stats[2]+=len(a[0])
        print(json.dumps(dict(name=Path(name).name,beam=args.beam,expanded=count,cpu=round(time.process_time()-t,3),solved=results)),flush=True)
