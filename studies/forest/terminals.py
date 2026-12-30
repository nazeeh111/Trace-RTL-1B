"""Expose whole legal programs ordinarily lost to a local tie break."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'outcomes'))
from guided import (torch,np,sha,raw,json,check,resource,os,sqlite3,C,
        argparse,cpu,Counter,defaultdict,freeze,task,F,H,arrays,load,packed,
        Solution,Problem,Settings,empty,prior,group,expanded,initialize,code as policy)
from proposals import (graph,verify_word,create,read,commit,solution,portable,prices,tools)
from functools import lru_cache
from record import generate


def code():return sha(Path(__file__).read_bytes()+generate().encode()+policy().encode())


@lru_cache(1)
def native():
    dll=C.CDLL(str(HERE/'_capture.so'))
    dll.capture.argtypes=[C.c_int]*10+[C.c_void_p]*5
    dll.capture.restype=C.c_int
    return dll


def build(p,v):
    d,a,b,charge=map(int,v[:4])
    check(0<=d<=10,'depth')
    w=Solution(tuple(map(tuple,v[4:4+3*d].reshape(-1,3).tolist())),(a,b))
    z=w.verify(p).prune(len(p.inputs)).verify(p)
    check(sum(3+3*(k==4) for i,j,k in z.gates)==charge,'terminal charge')
    return z


def stream(batch,limit,mode,score,w,settings,slots,audit=False):
    settings.check()
    n=len(batch[0].inputs)
    x=arrays(batch)
    check(1<=slots<=2048 and w.shape==(F*H+2*H+2,) and
        score.shape==(len(batch),10*n*(n-1)) and
        all(z.flags.c_contiguous and z.dtype==np.int32 for z in (w,score)),'bad input')
    out=np.zeros((len(batch),slots+1,34),np.int32)
    c=np.zeros((len(batch),9),np.uint64)
    result=native().capture(len(batch),n,limit,settings.width,mode,slots,settings.strength,
           settings.percent,settings.keep,settings.root,*(v.ctypes.data for v in (x,w,score,out,c)))
    check(result==1,'solver status')
    reference=list(group(batch,limit,mode,None,w,settings,score)) if audit else []
    for i,(p,v,s) in enumerate(zip(batch,out,c.tolist(),strict=True)):
        found=v[0,0]>=0
        check(found==(s[4]>0)==(s[7]>0) and 0<=s[7]==min(slots,s[8]),'unpaired capture')
        default=build(p,v[0]) if found else None
        if audit:
            old,counts=reference[i]
            check(old==default and s[:7]==counts,'recording changes solver')
        options=[build(p,v[j+1]) for j in range(s[7])]
        check(len(options)==len(set(options)),'repeated program')
        if s[8]<=slots and found:check(default in options,'lost incumbent')
        yield default,options,s


def search(requests,settings,actor,w,slots,audit=False):
    check(1<=len(requests)<=512,'query count')
    groups=defaultdict(list)
    for i,(p,l) in enumerate(requests):
        groups[len(p.inputs),l].append((i,p))
    options=[{} for _ in requests]
    ref=[[] for _ in requests]
    count=[0]*len(requests)
    total=Counter(queries=len(requests))
    t=cpu()
    for (n,limit),block in sorted(groups.items()):
        batch=[p for i,p in block]
        score=prior(batch,actor)
        for mode in settings.modes:
            gen=stream(batch,limit,mode,score,w,settings,slots,audit)
            for (i,p),(first,rows,s) in zip(block,gen,strict=True):
                total.update(calls=1,expanded=s[0],scored=s[1],terminal=s[4],inferences=s[5],
                             retained=s[7],distinct=s[8],truncated=int(s[8]>slots))
                count[i]+=s[0]
                if first is not None:
                    if first not in ref[i]:ref[i].append(first)
                    options[i][first]=1
                    for z in rows:options[i][z]=1
    pools=[list(group.keys()) for group in options]
    total.update(solved=sum(map(bool,pools)),defaults=sum(map(len,ref)),programs=sum(map(len,pools)),
                 search_s=cpu()-t)
    return pools,ref,count,dict(total)


def main(a):
    freeze()
    z=cpu()
    db,cfg=expanded.checked_source(a.source)
    s=Settings(a.width,0,0,0,0,(0,1))
    total=Counter()
    lengths=[]
    for i in range(0,a.end,8):
        records=expanded.sample(db,i,a.take,2301)
        jobs=[(task(q)[1],10) for q in records]
        pools,ref,count,stats=search(jobs,s,None,empty(),a.slots,True)
        for (p,l),answers in zip(jobs,pools,strict=True):
            for circuit in answers:
                if a.exhaustive:verify_word(p,circuit,p.inputs[:2])
            lengths.append(len(answers))
        total.update(stats)
        print(i,dict(total),np.percentile(lengths,[5,25,50,75,95,100]).tolist(),round(cpu()-z,4),
             resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    for k,v in dict(width=64,end=64,take=16,slots=128).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--exhaustive',action='store_true')
    main(p.parse_args())
