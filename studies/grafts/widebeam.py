"""A four-limb classical beam for joint truth relations with 1..256 rows."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'microcode'))
from sweep import (Problem,Solution,check,sha,raw,json,argparse,np,Counter,lru_cache,C,resource,time,
                  generation as old,code as previous)
from contextlib import contextmanager
from collections import defaultdict
import subprocess


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'packed256.cpp').read_bytes()+previous().encode())


@lru_cache(1)
def engine():
    f=C.CDLL(str(HERE/'_packed.so')).generate256
    f.argtypes=[C.c_int]*5+[C.c_void_p]*3
    f.restype=C.c_int
    return f


def generation(batch,limit=10,beam=10,mode=0):
    n=len(batch[0].inputs)
    b=len(batch)
    check(1<=b<=4096 and 2<=n<=10 and 1<=limit<=10 and 1<=beam<=64,'bounds')
    x=np.empty((b,n+4,4),np.uint64)
    for j,p in enumerate(batch):
        check(len(p.inputs)==n and 0<p.mask.bit_length()<=256 and not p.mask&(p.mask+1)
              and len(p.allowed)==4 and int(np.bitwise_or.reduce(np.array(p.allowed,dtype=object)))==p.mask,
              'target bounds')
        for i,v in enumerate(p.allowed+p.inputs):
            check(0<=v<=p.mask,'column bounds')
            x[j,i,:]=[(int(v)>>k)&((1<<64)-1) for k in range(0,256,64)]
    out=np.zeros((b,34),np.int32)
    counts=np.zeros((b,5),np.uint64)
    check(engine()(b,n,limit,beam,mode,*(v.ctypes.data for v in (x,out,counts)))==1,'solver rejected batch')
    for p,v,c in zip(batch,out.tolist(),counts.tolist(),strict=True):
        d,a,b,cost=v[:4]
        check((d==-1)==(c[-1]==0),'inconsistent completion')
        if d<0:
            yield None,c
            continue
        check(0<=d<=limit,'bad length')
        w=Solution(tuple(tuple(v[4+3*j:7+3*j]) for j in range(d)),(a,b))
        r=w.verify(p).prune(n).verify(p)
        check(sum(6 if k==4 else 3 for i,j,k in r.gates)==cost,'billing')
        yield r,c


def answers(tasks,a):
    t=time.process_time()
    begin=time.monotonic()
    grouped=defaultdict(list)
    for key,(x,y,m) in tasks.items():
        check(key==sha(raw([x,y,m])),'wrong query')
        grouped[len(x)].append((key,Problem(tuple(x),tuple(y),m)))
    out={}
    stats=Counter()
    for n,batch in sorted(grouped.items()):
        results=generation([p for k,p in batch],a.limit,a.beam,a.mode)
        for (k,p),(z,v) in zip(batch,results,strict=True):
            out[k]=dict(candidates=[dict(gates=z.gates,roots=z.roots)] if z else [],expanded=v[0])
            stats.update(queries=1,solved=int(z is not None),expanded=v[0],trials=v[1],
                         plans=int(z is not None),wide=int(p.mask.bit_length()>64))
    return dict(out=out,stats=dict(stats),inference={},experts={},peak=resource.getrusage(0).ru_maxrss,
             cpu=time.process_time()-t,wall=time.monotonic()-begin)


def test(a):
    import random
    rng=random.Random(553)
    total=Counter()
    for n in (4,6,8):
        for u in (1,11,32,63,64,65,92,128,129,191,192,193,255,256):
            cases=[]
            mask=(1<<u)-1
            for j in range(a.test):
                points=list(range(1<<n))
                rng.shuffle(points)
                x=tuple(sum(((points[i%len(points)]>>k)&1)<<i for i in range(u)) for k in range(n))
                left=x[0]^x[1]
                right=x[2]&x[3]
                possible=tuple((left if k&1 else mask^left)&(right if k&2 else mask^right) for k in range(4))
                # Alternate specified functions, sparse partial tables
                # and genuinely incompatible requests.
                y=tuple(v|rng.getrandbits(u) for v in possible) if j%3==0 else possible
                if j%3==1 and u<=1<<n:
                    other=rng.getrandbits(u)
                    y=(other,0,mask^other,0)
                cases.append(Problem(x,y,mask))
            # Add a one-gate witness. The heuristic beam can miss the
            # two-gate functions above and must not certify infeasibility.
            x=cases[0].inputs
            left,right=x[0]^x[1],x[1]
            allowed=tuple((left if k&1 else mask^left)&(right if k&2 else mask^right) for k in range(4))
            cases.append(Problem(x,allowed,mask))
            z=list(generation(cases,a.limit,a.beam,a.mode))
            if u<=64:
                check(z==list(old(cases,a.limit,a.beam,a.mode)),'prior decisions changed')
                total['matched']+=len(cases)
            else:total['wide']+=len(cases)
            total.update(rows=u*len(cases),solutions=sum(v is not None for v,c in z))
            check(z[-1][0] is not None,'one-gate answer missed '+str((n,u)))
    for rows in (2,65,128,256):
        mask=(1<<rows)-1
        p=Problem((0,0),(mask^1,1,0,0),mask)
        check(next(generation([p]))[0] is None,'conflicting duplicate was accepted')
    print(dict(total), '4 conflicting duplicates rejected')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k,v in dict(limit=10,beam=3,mode=0,test=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if a.test:test(a)
    else:
        t=time.process_time()
        engine()
        print(raw(dict(cfg=dict(engine=code(),policy='sweep256',beam=a.beam,limit=a.limit,mode=a.mode),
                  setup=time.process_time()-t)).decode(),flush=True)
        for line in sys.stdin:print(raw(answers(json.loads(line),a)).decode(),flush=True)

