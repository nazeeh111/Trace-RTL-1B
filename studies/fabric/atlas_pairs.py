"""Prices for every ordered pair of gate insertions on a training parent.

The 273x273 table records both orders even for pairs that commute. Final
costs are local, before mapping, under one common deterministic completion.
A price of 255 explicitly denotes an impossible composition. The table
is an expensive training instrument and is not available at inference.
"""
from mesh import (Task,Relation,static,Counter,read,restore,np,require,sha,raw,arm,library,cpu,
           Path,db_open,zlib,time,resource,json,argparse,random,composition,code as compiler)
from program import GATES
from rollout import options
from basis import load,restore as older
from functools import lru_cache
import base64

N=len(GATES)


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


@lru_cache(None)
def grammar():
    actions=np.arange(N,dtype=np.int32)
    y=np.stack((np.repeat(actions,N),np.tile(actions,N)),1)
    return np.vstack((np.array([[-1,-1]],np.int32),
                  np.stack((actions,np.full_like(actions,-1)),1),y))


def path(j):
    if j==0:return ()
    if j<=N:return (j-1,)
    return divmod(j-N-1,N)


def position(seq):
    if not seq:return 0
    if len(seq)==1:return seq[0]+1
    return N+1+N*seq[0]+seq[1]


def recover(row,source):return (restore if source=="banks" else older)(row)


def evaluate(row,lib,style,rich,source):
    task=Task(Relation(recover(row,source),style),lib)
    t=cpu()
    wall=time.monotonic()
    w=row['width']
    y,_=task.run(grammar())
    cost=y[:,0]
    local=cpu()-t
    require(cost[0]>=0 and cost.max()<255 and cost.min()>=-1,'price overflow')
    cap=np.where(cost<0,255,cost).astype(np.uint8)
    ref,b=static(task.rel,lib)
    fixed=composition(b,w)
    low=int(cap.min())
    steps=cap[1:N+1]
    pairs=cap[1+N:].reshape(N,N)
    valid=pairs!=255
    good=(steps[:,None]>cap[0])&(pairs<cap[0])
    both=good&(steps[None,:]>cap[0])&(steps[None,:]<255)&(pairs.T<255)&(pairs.T>pairs)
    hit=np.logical_and(both,pairs<ref)
    ids=np.arange(len(cap))
    rng=np.random.default_rng(int(row['digest'][:8],16))
    tie=rng.permutation(len(cap))
    def rank(mask,top):
        idx=ids[mask]
        order=np.lexsort((tie[idx],cap[idx]))
        return idx[order[:top]].tolist()
    root=np.zeros(len(cap),bool)
    root[N+1:]=hit.reshape(-1)
    keys=rank(root,rich//4)+rank(ids<=N,rich//4)+rank(cap!=255,2*rich)
    entries={}
    active={}
    for j in keys:
        seq=path(j)
        if cap[j]==255 or not seq or j in entries:continue
        require(position(seq)==j,'path numbering')
        b=task.lower(seq,y[j])
        ident=sha(raw([b.cols,b.witness]))
        if ident in active:continue
        active[ident]=j
        entries[j]=[composition(b,w),ident]
        if len(active)>=rich:break
    stats=dict(n=1,valid=int(valid.sum()),cost=low,classic=ref,single=int(steps.min()),
             raised=int(good.sum()),coupled=int(both.sum()),decisive=int(hit.sum()),exists=int(hit.any()),
             outright=int(low<ref),undo=int(low<steps.min()),best=int(cap.argmin()),
             fixed=fixed,items=len(entries),local=local)
    return dict(parent=row['digest'],style=style,cost=base64.b64encode(cap.tobytes()).decode(),
           seal=sha(cap.tobytes()),detailed=entries,stats=stats,cpu=cpu()-t,wall=time.monotonic()-wall)


def cases(f,source):
    if source=='banks':return read(f)
    return load(f)


def style(row,source):
    return arm(row) if source=='banks' else options(row)


def run(a):
    lib=library()
    book=cases(a.parents,a.source)
    cfg=dict(engine=code(),book=sha(raw(book)),source=a.source,rich=a.rich)
    d=db_open(a.out,cfg)
    summary=Counter()
    for j in range(a.start,a.end,a.stride):
        r=book['parts']['train'][j]
        if d.execute('select 1 from attempts where parent=?',(r['digest'],)).fetchone():continue
        result=evaluate(r,lib,style(r,a.source),a.rich,a.source)
        with d:d.execute('insert into attempts values(?,?,?,?)',(r['digest'],'train',j,zlib.compress(raw(result),5)))
        stats={k:v for k,v in result['stats'].items() if k not in ('fixed','best')}
        summary.update(stats)
        summary.update(cpu=result['cpu'])
        if summary['n']<=3 or summary['n']%32==0:print(j,{k:round(v,4) for k,v in summary.items()},flush=True)
    print(dict(summary),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','out'):p.add_argument(k,type=Path)
    p.add_argument('--source',choices=['banks','workloads'],default='banks')
    for k,v in dict(start=0,end=1024,stride=1,rich=20).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
