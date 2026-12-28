"""Program trajectories and true costs of completing every prefix.

Keep the paths which require accepting an initial regression. The first
wave of measurements is cheap enough to keep on the training disk.
Re-create the semantics and every branch on replay. An EDA observation
is a separate record and never substituted for this search objective.
"""
from program import (Task,Relation,GATES,library,require,STYLES,load,restore,
           low,costs,np,sha,raw,Path,random,cpu,time,json,db_open,stamp,zlib,
           resource,Counter,argparse,SIMPLE,equivalence,code as kernel)
from paths import composition
from basis import SPECS
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+kernel().encode())


def static(rel,lib):
    cost,idx,live=rel.solve(lib)
    j=int(cost.argmin())
    masks=tuple(map(int,costs(lib)[0][idx[j]]))
    control=tuple(low(int(q)) for q in live[j])
    return int(cost[j]),rel.program(lib,SPECS[j][:3],masks,control)


def options(r):
    rng=random.Random('preimage.1.'+r['digest'])
    return rng.choice(STYLES)


@dataclass
class Item:
    path:tuple
    price:int
    direct:int
    lower:int
    result:object


def decode(seq,row):return Item(seq,int(row[0]),int(row[1]),int(row[2]),row)


def branch(state,active,commands):
    paths=np.array([list(q.path) for q in active],np.int32)
    batch=len(paths)*len(commands)
    trial=np.empty((batch,paths.shape[1]+1),np.int32)
    trial[:,:-1]=np.repeat(paths,len(commands),axis=0)
    trial[:,-1]=np.tile(commands,len(paths))
    y,x=state.run(trial)
    return trial,y,x


def root(task):
    y,_=task.run([()])
    require(y[0,0]>=0,'root is empty')
    return decode((),y[0])


def retain(paths,rows,x,num,rng=None):
    # A low cost projection alone invites destructive rewrites.
    # Preserve some distinct obligations and some off-policy actions.
    valid=np.flatnonzero(rows[:,0]>=0)
    price=rows[valid,0]
    lo=price-rows[valid,1]+rows[valid,2]
    h=np.argsort(4*price+lo,kind='stable')
    seen=set()
    chosen=[]
    remain=[]
    for j in valid[h]:
        key=tuple(rows[j,3:9])
        if key in seen:
            remain.append(j)
            continue
        chosen.append(j)
        seen.add(key)
        if len(chosen)>=num:break
    if len(chosen)<num:chosen.extend(remain[:num-len(chosen)])
    if rng is not None and len(chosen)>2:
        pick=valid[np.argsort(lo,kind='stable')[:num*5]]
        extra=[int(i) for i in pick if i not in chosen]
        k=min(len(extra),len(chosen)//4)
        if k:chosen[-k:]=rng.sample(extra,k)
    return [decode(tuple(paths[j].tolist()),rows[j]) for j in chosen]


def beam(task,depth,width,commands,rng=None):
    initial=root(task)
    active=[initial]
    pool={():initial}
    counts=[]
    for t in range(depth):
        paths,y,x=branch(task,active,commands)
        valid=np.flatnonzero(y[:,0]>=0)
        if not len(valid):break
        active=retain(paths,y,x,width,rng)
        counts.append([len(paths),len(valid),int(y[valid,0].min())])
        for q in active:pool[q.path]=q
    return pool,counts


def material(task,row,q):
    block=task.lower(q.path,q.result)
    score=composition(block,row['width'])
    return dict(gates=q.path,cost=q.price,lookahead=q.lower+q.price-q.direct,
                spec=sha(raw(q.result.tolist())),score=score,block=sha(raw([block.cols,block.witness])))


def read_path(task,item):
    seq=tuple(item['gates'])
    y,_=task.run([seq])
    q=decode(seq,y[0])
    require(sha(raw(y[0].tolist()))==item['spec'] and q.price==item['cost'],'wrong program')
    b=task.lower(q.path,q.result)
    require(sha(raw([b.cols,b.witness]))==item['block'],'different physical expression')
    return b


def rollout(r,lib,a):
    style=options(r)
    rel=Relation(restore(r),style)
    task=Task(rel,lib)
    start=cpu()
    rng=random.Random('explain.1.'+r['digest'])
    pool,counts=beam(task,a.depth,a.width,range(a.vocab),rng)
    search=cpu()-start
    paths=[material(task,r,t) for t in pool.values()]
    classic,b=static(rel,lib)
    ref=composition(b,r['width'])
    return dict(parent=r['digest'],style=style,counts=counts,paths=paths,
                classic=classic,ref=ref),search


def summary(q):
    paths=q['paths']
    h={tuple(v['gates']):v for v in paths}
    first=paths[0]
    cheapest=min(paths,key=lambda t:t['cost'])
    best=min(paths,key=lambda t:t['score'][0])
    deep=[v for v in paths if len(v['gates'])>1]
    root=first['score'][0]
    orig=q['ref'][0]
    def rises(v):
        prefix=tuple(v['gates'])
        return v['score'][0]<root and any(h[prefix[:j]]['score'][0]>root for j in range(1,len(prefix)))
    return Counter(n=1,states=len(paths),visits=sum(x for x,y,z in q['counts']),
               feasible=sum(y for x,y,z in q['counts']),plain=first['cost'],best=cheapest['cost'],
               classic=q['classic'],won=int(cheapest['cost']<q['classic']),
               root=root,ref=orig,area=best['score'][0],wins=int(best['score'][0]<orig),
               gain=100*(1.-best['score'][0]/orig),delay=int(any(map(rises,deep))),
               optimal=int(rises(best)),depth=len(best['gates']))


def config(book,a):return dict(source=sha(raw(book)),engine=code(),width=a.width,
                              depth=a.depth,vocab=a.vocab)


def collect(a):
    book=load(a.book)
    lib=library()
    d=db_open(a.out,config(book,a))
    totals=Counter()
    require(1<=a.depth<=12 and a.width>=1 and 1<=a.vocab<=len(GATES),'support')
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],a.fold,i
        ent=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if ent:v=json.loads(zlib.decompress(ent[0]))
        else:
            t=cpu()
            wall=time.monotonic()
            rec,seconds=rollout(r,lib,a)
            v=dict(seal=sha(raw(rec)),data=rec,search=seconds,cpu=cpu()-t,wall=time.monotonic()-wall)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),4)))
        q=v['data']
        require(v['seal']==sha(raw(q)) and q['parent']==r['digest'],'identity')
        if a.replay:
            other,_=rollout(r,lib,a)
            require(raw(q)==raw(other),'other trajectory')
        totals.update(summary(q))
        totals.update(cpu=v['cpu'],wall=v['wall'],search=v['search'])
        if totals['n'] in (1,4,16) or totals['n']%64==0:print(i,dict(totals),flush=True)
    print('end',dict(totals),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','out'):p.add_argument(key,type=Path)
    p.add_argument('--fold',choices=('train','selection'),default='train')
    for k,v in dict(start=0,end=8192,vocab=len(GATES),depth=4,width=6,lane=0,lanes=1).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--replay',action='store_true')
    collect(p.parse_args())

