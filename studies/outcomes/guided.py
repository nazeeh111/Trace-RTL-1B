"""A learning experiment inside the wide Boolean construction engine.

An initial sparse transformer can steer the first move. A compact policy
then scores each reachable transition after the exact consistency check.
The zero-weight arm runs the same implementation. All emitted products
are interpreted again and the evaluation maps both sharing settings.
"""
import expanded
import sys
sys.path.insert(0,str(expanded.STUDY/"outcomes"))
from instinct import (Path,torch,np,sha,raw,json,check,resource,os,sqlite3,C,
        argparse,cpu,Counter,defaultdict,freeze,task,read,code as policy,F,H,
        observe,arrays,native,load,packed,HERE,STUDY)
from expanded import generation,Solution,Problem
from premium import Writer,restore,model,accelerated
from dataclasses import dataclass,asdict


def code():return sha(Path(__file__).read_bytes()+(HERE/'drive.cpp').read_bytes()+
                      (policy()+expanded.code()).encode())


@dataclass(frozen=True)
class Settings:
    width:int=24
    strength:int=24
    percent:int=50
    keep:int=20
    root:int=0
    modes:tuple=(0,1)

    def check(self):
        check(1<=self.width<=64 and -96<=self.strength<=96 and -96<=self.root<=96 and
            0<=self.percent<=100 and 0<=self.keep<=128 and
            self.modes in [(0,),(1,),(0,1),(1,0)],'bad solver configuration')


def empty():
    w=np.zeros(F*H+2*H+2,np.int32)
    w[-2:]=1
    return w


def prior(batch,actor):
    b=len(batch)
    n=len(batch[0].inputs)
    size=10*n*(n-1)
    if actor is None:return np.zeros((b,size),np.int32)
    chunks=[]
    with accelerated():
        for i in range(0,b,64):
            sub=batch[i:i+64]
            z,u,m=actor.score([(p.inputs,p) for p in sub])
            check(u is not None and m.shape==(len(sub),size//4,4),'prior shape')
            s=(z[:,:,None]+u).reshape(len(sub),size)
            check(np.isfinite(s).all(),'bad initial scores')
            s=np.where(m.reshape(s.shape),s,-1.e5)
            chunks.append(np.rint(np.clip(s-s.max(1,keepdims=True),-64.,0.)*64.).astype(np.int32))
    return np.ascontiguousarray(np.concatenate(chunks))


def group(batch,limit,mode,actor,w,settings,score=None):
    settings.check()
    n=len(batch[0].inputs)
    x=arrays(batch)
    y=np.zeros((len(batch),34),np.int32)
    c=np.zeros((len(batch),7),np.uint64)
    q=score if score is not None else prior(batch,actor)
    check(w.shape==(F*H+2*H+2,) and q.shape==(len(batch),10*n*(n-1)) and
        all(z.flags.c_contiguous and z.dtype==np.int32 for z in (w,q)),'unpacked weights')
    ret=native().search_steps(len(batch),n,limit,settings.width,mode,settings.strength,
        settings.percent,settings.keep,settings.root,*(v.ctypes.data for v in (x,w,q,y,c)))
    check(ret==1,'rejected search '+str(ret))
    for p,v,stats in zip(batch,y.tolist(),c.tolist(),strict=True):
        d,a,b,cost=v[:4]
        check((d<0)==(stats[4]==0),'terminal mismatch')
        if d<0:yield None,stats;continue
        gates=tuple(tuple(v[4+j*3:7+j*3]) for j in range(d))
        z=Solution(gates,(a,b)).verify(p).prune(n).verify(p)
        check(d<=limit and sum(3+3*(k==4) for i,j,k in z.gates)==cost,'replay charge')
        yield z,stats


def solve(requests,net,actor,settings):
    tasks=defaultdict(list)
    for i,(p,l) in enumerate(requests):
        check(2<=len(p.inputs)<=10 and 1<=l<=10,'range')
        tasks[len(p.inputs),l].append((i,p))
    result=[[] for _ in requests]
    counts=[0]*len(requests)
    work=Counter(queries=len(requests))
    for (n,l),block in sorted(tasks.items()):
        batch=[p for i,p in block]
        logits=prior(batch,actor)
        for mode in settings.modes:
            rows=group(batch,l,mode,actor,net,settings,logits)
            for (i,p),(z,v) in zip(block,rows,strict=True):
                work.update(calls=1,expanded=v[0],scored=v[1],legal=v[2],admitted=v[3],
                       terminal=v[4],inferences=v[5],priors=v[6])
                counts[i]+=v[0]
                if z is not None and z not in result[i]:result[i].append(z.verify(p))
    work.update(solved=sum(map(bool,result)),plans=sum(map(len,result)))
    return result,counts,dict(work)


def initialize(a):
    settings=Settings(a.width,a.strength,a.percent,a.keep,a.root,tuple(a.modes))
    settings.check()
    w=empty()
    actor=None
    desc=dict(settings=asdict(settings))
    if a.net:
        data,meta=load(a.net)
        cfg=json.loads((a.net.parent/'job.json').read_bytes())
        check(meta['format']=='int8' and meta['step']>0 and cfg['config']['end']<=1024 and
              meta['job']==sha(raw(cfg)),'bad checkpoint')
        w=packed(data)
        desc.update(policy=sha(a.net.read_bytes()),fit=meta)
    else:check(settings.strength==0,'missing policy')
    if a.root:
        check(a.parts is not None,'need sparse model')
        actor=model(a.parts,a.mode)
        desc.update(model=actor.model.metadata)
        if a.adapter:
            head,meta=restore(a.adapter)
            cfg=json.loads((a.adapter.parent/'job.json').read_bytes())
            check(meta['quant']=='int8' and meta['step']>0 and cfg['config']['end']<=1024 and
                  meta['job']==sha(raw(cfg)),'unfrozen root adapter')
            actor=Writer(actor,head,1.,True)
            desc.update(adapter=sha(a.adapter.read_bytes()))
    else:check(a.adapter is None and a.parts is None,'unused weights')
    return settings,w,actor,desc


def run(a):
    t=cpu()
    freeze()
    settings,net,actor,desc=initialize(a)
    print('solver',desc['settings'],round(cpu()-t,5),flush=True)
    def impl(req):
        answers,_,stats=solve(req,net,actor,settings)
        return answers,stats
    expanded.run(a,code(),desc,impl)


def test(a):
    freeze()
    src,cfg=expanded.checked_source(a.source)
    total=Counter()
    t=cpu()
    for i in range(0,a.end,8):
        batch=expanded.sample(src,i,24,2509)
        items=defaultdict(list)
        for row in batch:
            p=task(row)[1]
            items[len(p.inputs)].append(p)
        for n,requests in items.items():
            for mode in (0,1):
                for width,limit,keep in [(3,8,0),(16,10,20),(64,10,0)]:
                    cfg=Settings(width,0,50,keep,0,(mode,))
                    first=generation(requests,limit,width,mode)
                    second=group(requests,limit,mode,None,empty(),cfg)
                    for (a0,c),(b,d) in zip(first,second,strict=True):
                        check(a0==b and c==d[:5] and d[5:]==[0,0],
                           f'zero policy changes search {n,mode,width,limit} {c} / {d} {a0} / {b}')
                        total.update(tests=1,found=int(bool(a0)),evaluations=c[1])
    print('passed',dict(total),round(cpu()-t,6),resource.getrusage(0).ru_maxrss)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='verb',required=True)
    q=sub.add_parser('run')
    for name in ('source','out'):q.add_argument(name,type=Path)
    for name in ('net','parts','adapter'):q.add_argument('--'+name,type=Path)
    for k,v in dict(seed=6703,take=16,width=24,strength=24,percent=50,keep=20,root=0).items():
        q.add_argument('--'+k,default=v,type=type(v))
    q.add_argument('--mode',choices=('current','off','permuted'),default='current')
    q.add_argument('--modes',type=int,choices=(0,1),nargs='+',default=[0,1])
    q=sub.add_parser('compare')
    q.add_argument('paths',type=Path,nargs='+')
    q.add_argument('--output',type=Path)
    q=sub.add_parser('test')
    q.add_argument('source',type=Path)
    q.add_argument('--end',type=int,default=32)
    return p


if __name__=='__main__':
    a=parser().parse_args()
    if a.verb=='run':run(a)
    elif a.verb=='compare':expanded.report(a.paths,a.output,(code(),))
    else:test(a)
