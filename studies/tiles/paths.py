"""Measure complete code paths and exact local counterfactual prices.

A trajectory has a shared hidden truth function, a state encoding per
mode, and three control-programmable instructions. An early control
decision can be more expensive yet save repeated gates in other planes.
Do not collapse paths into isolated opcode demonstrations.
"""
from basis import (Relation,library,low,costs,ALL,sha,raw,Path,load,restore,
             itertools,random,json,cpu,time,math,Counter,np,resource,STYLES,
             require,SPECS,ORDERS,SHAPES,db_open,zlib,argparse,Block,unpack,
             code as semantic)
from symbols import parts


def code():return sha(Path(__file__).read_bytes()+semantic().encode())


def composition(block,w):
    # Cost two concrete inputs to distinguish scalar from repeated
    # gates, plus one extra bit to estimate marginal propagation.
    a=block.graph(3,'linear')
    b=block.graph(4,'linear')
    x,d=a.score()
    y,e=b.score()
    lane=y-x
    total=x+lane*(w-3)
    return [total,d,e,lane,x-3*lane]


def score(v):return v[0]+.6*v[1]+.2*v[2]


def resolve(rel,lib,z):
    j,masks,choice=z[:3]
    return rel.program(lib,SPECS[j][:3],masks,choice)


def pick(mask,how,rng,offset=0):
    if not how:return low(mask)
    if how==1:
        return low(mask&65535 or mask)
    if how==2:return mask.bit_length()-1
    bits=mask.bit_count()
    if bits<=1:return low(mask)
    pos=rng.randrange(bits)
    for i in range(pos):mask&=mask-1
    return low(mask)


def price(rel,w,lib,a,rng):
    v,out,live=rel.solve(lib)
    bank,_=costs(lib)
    require(v.min()<10000,'no circuit')
    orders=v.argsort(kind='stable')
    distinct=[]
    used=set()
    for j in orders:
        if v[j]>=10000:break
        s=tuple(map(int,bank[out[j]]))
        tag=(SPECS[j][:3],s)
        if tag in used:continue
        used.add(tag)
        distinct.append(int(j))
    primary=distinct[0]
    # Include non-minimal gates and randomized bindings for ambiguity.
    span=min(a.take,len(distinct))
    select=distinct[:span]
    for _ in range(a.extra):
        q=distinct[:max(1,len(distinct)//2)] if rng.randrange(2) else distinct
        select.append(rng.choice(q))
    paths=[]
    found=set()
    for at,j in enumerate(select):
        wire=SPECS[j][:3]
        masks=tuple(map(int,bank[out[j]]))
        variants=[0,2,3] if at==0 else [3 if at>=span else 0]
        for variant in variants:
            choice=tuple(pick(int(t),variant,rng) for t in live[j])
            block=rel.program(lib,wire,masks,choice)
            stamp=(block.cols,block.initial,block.terminal)
            if stamp in found:continue
            found.add(stamp)
            vals=composition(block,w)
            paths.append((j,masks,choice,vals,int(v[j]),variant))
    require(paths and paths[0][0]==primary,'reference missing')
    best=min(range(len(paths)),key=lambda i:(score(paths[i][3]),i))
    return dict(price=v.astype('<u2').tobytes().hex(),n=len(distinct),
                trajectories=paths,winner=best)


def series(row,lib,a):
    t=cpu()
    time0=time.monotonic()
    rng=random.Random('hidden-mode.1.'+row['digest'])
    values=restore(row)
    data={s:price(Relation(values,s),row['width'],lib,a,rng) for s in STYLES}
    return dict(parent=row['digest'],traces=data,cpu=cpu()-t,wall=time.monotonic()-time0)


def options(q):
    return [(s,j,t) for s in STYLES for j,t in enumerate(q['traces'][s]['trajectories'])]


def cfg(book,a):return dict(engine=code(),inputs=sha(raw(book)),take=a.take,extra=a.extra)


def collect(a):
    b=load(a.book)
    lib=library()
    d=db_open(a.data,cfg(b,a))
    totals=Counter()
    for i,r in enumerate(b['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        hit=d.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if hit:
            q=json.loads(zlib.decompress(hit[0]))
            require(q['parent']==r['digest'],'changed')
        else:
            require(not a.replay,'incomplete')
            q=series(r,lib,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',
                        (r['digest'],a.fold,i,zlib.compress(raw(q),4)))
        if a.replay:
            ref=series(r,lib,a)
            require(raw(ref['traces'])==raw(q['traces']),'changed program')
        candidates=options(q)
        s,j,best=min(candidates,key=lambda z:score(z[2][3]))
        initial=candidates[0][2]
        totals.update(n=1,paths=len(candidates),cpu=q['cpu'],wall=q['wall'],probes=len(STYLES)*len(SPECS),
              hidden=sum(k!=0 for k in SPECS[best[0]][:3])>=2,
              win=int(score(best[3])<score(initial[3])),larger=int(best[4]>initial[4]),
              saving=score(initial[3])-score(best[3]))
        totals.update([s])
        if totals['n'] in (1,8,32) or totals['n']%128==0:print(i,dict(totals),flush=True)
    print('all',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','data'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],default='train')
    p.add_argument('--replay',action='store_true')
    for k,v in dict(lanes=1,lane=0,take=10,extra=6,start=0,end=8192).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
