"""Synthesize prefix circuits from variable-length, typed intervals.

Each action extends multiple speculative outputs before the incoming
state is known. A length-l extension builds l-1 local summaries plus
l links to the incident state. The right child of a link can also be
implemented as a disjoint generate term. No trained circuit identifiers
or topology catalogues are required to construct a new sequence.
"""
from experiments import (Path,raw,require,sha,cpu,time,assign,graph,equivalence,
             cells,ports,schedule,Network,network,base,stamp,db_open,resource,
             random,json,load,restore,library,expression,argparse,Counter,zlib,
             Mode,WIRES,validate,unpack,code as base_code)
from feedback import measure,code as instrument
from prefix import tail
from math import ceil,log2


def code():return sha(Path(__file__).read_bytes()+(instrument()+base_code()).encode())


def lengths(n,cuts):
    require(n>=1 and 0<=cuts<1<<(n-1),'boundary code')
    result=[]
    k=0
    for i in range(1,n+1):
        if (cuts>>(i-1))&1 or i==n:
            result.append(i-k)
            k=i
    return result


def sections(groups):
    total=0
    for w in groups:
        require(w>=1,'empty section')
        yield total+1,total+w
        total+=w


def construct(groups):
    # Ordinary full outputs have row zero. Any internal summary
    # (start,j) receives the summary in the preceding column as
    # its left child, and the new input at j as its right child.
    return network(sum(groups),((s,k) for s,t in sections(groups) for k in range(s+1,t+1)))


def generate(actions):
    groups=[a[0] for a in actions]
    net=construct(groups)
    style={}
    for (s,t),(_,mode) in zip(sections(groups),actions,strict=True):
        require(mode in range(4),'composition operator')
        for j in range(s,t+1):
            style[0,j]='generate' if mode&1 else 'mux'
            if j!=s:style[s,j]='generate' if mode&2 else 'mux'
    return net,style


def stats(actions):
    d=0
    result=[]
    for w,mode in actions:
        d=max(d,w-1)+1
        result.append(d)
    return dict(size=2*sum(w for w,_ in actions)-len(actions),depth=d,arrival=result)


def test(max_n=12):
    count=0
    for n in range(1,max_n+1):
        seen=set()
        for m in range(1<<(n-1)):
            a=[(w,j%4) for j,w in enumerate(lengths(n,m))]
            net,style=generate(a)
            require(net.parts not in seen and set(net.parts)==set(style),'incidence')
            seen.add(net.parts)
            u=stats(a)
            report=net.stats()
            require(all(report[k]==u[k] for k in ('size','depth')),'shape')
            count+=1
    print('unique',count,'max',max_n,flush=True)


def pack(net,policy,actions=None):
    return dict(n=net.n,parts=net.parts,flags=[int(policy[t]=='generate') for t in net.parts],
                actions=actions,stats=net.stats())


def expand(s):
    net=Network(s['n'],unpack(s['parts']))
    y={k:'generate' if bit else 'mux' for k,bit in zip(net.parts,s['flags'],strict=True)}
    require(s['stats']==net.stats(),'shape replay')
    if s['actions']:require((net,y)==generate(s['actions']),'action replay')
    return net,y


def programmed(actions):return pack(*generate(actions),actions)


def random_plan(n,rng):
    limit=rng.choice([2,3,4,6,10])
    rate=rng.uniform(.04,.94)
    result=[]
    default=rng.choice([0,0,1,2,3,None,None,None])
    while n:
        w=1
        while w<min(limit,n) and rng.random()<rate:w+=1
        m=rng.randrange(4) if default is None else default
        if w==1:m&=1
        result.append((w,m))
        n-=w
    return result


def programs(n,rng,samples):
    a=[(1,0)]*n
    # Keep even coincident implementations in the denominator.
    yield 'chain',programmed(a)
    k=base(n,'bk')
    yield 'balanced',pack(k,cells(k,'mux',rng))
    for i in range(samples):
        if i%3==1:
            # Paired change to one merge while keeping the other
            # boundaries and cell types fixed.
            k=rng.randrange(len(a))
            w,m=a[k]
            if w>1 and rng.random()<.5:
                u=rng.randrange(1,w)
                a[k:k+1]=[(u,m),(w-u,m)]
            elif len(a)>1 and rng.random()<.75:
                k=min(k,len(a)-2)
                a[k:k+2]=[(a[k][0]+a[k+1][0],m)]
            else:a[k]=(w,m^rng.choice([1,2,3]))
        elif i%3==2:
            # A segment set near the size-depth lower bound.
            h=1+rng.randrange((n-1)//2)
            groups=[2]*h+[1]*(n-2*h)
            if rng.randrange(2):rng.shuffle(groups)
            a=[(w,0) for w in groups]
        else:a=random_plan(n,rng)
        yield 'variable'+str(i),programmed(tuple(a))


def challenge(r,lib,samples):
    t0=cpu()
    begin=time.monotonic()
    rng=random.Random('endpoint.1/'+r['digest'])
    values=restore(r)
    n=r['width']-1
    bits=0
    if rng.random()>.66:bits=sum(rng.randrange(2)<<j for j,u in enumerate(values) if u.transition)
    m,x,q=expression(values,bits,lib,rng,rng.random()<.78)
    chosen={}
    pool={}
    for name,s in programs(n,rng,samples):
        g=graph(n+1,m,x,*expand(s))
        h=sha(g.binary())
        pool[h]=g
        chosen[name]=dict(plan=s,graph=h,size=g.score())
    prep=cpu()-t0
    seal=sha(raw(chosen))
    nodes=equivalence(r,pool)
    verify=cpu()-t0-prep
    values=measure(pool)
    return dict(parent=r['digest'],local=q,arms=chosen,metrics=values,seal=seal,nodes=nodes,
                propose=prep,equivalence=verify,cpu=cpu()-t0,wall=time.monotonic()-begin)


def rebuild(r,rec):
    require(rec['parent']==r['digest'] and rec['seal']==sha(raw(rec['arms'])),'identity')
    q=rec['local']
    m=assign(restore(r),q['bits'])
    pool={}
    for item in rec['arms'].values():
        g=graph(r['width'],m,unpack(q['expr']),*expand(item['plan']))
        h=sha(g.binary())
        require((h,g.score())==(item['graph'],unpack(item['size'])),'graph mismatch')
        pool[h]=g
    require(equivalence(r,pool)==rec['nodes'],'relation proof')
    require(set(pool)==set(rec['metrics']),'measurement population')
    return pool


def config(b,samples):return dict(engine=code(),book=sha(raw(b)),samples=samples)


def collect(a):
    book=load(a.book)
    d=db_open(a.out,config(book,a.samples))
    totals=Counter()
    lib=library()
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        old=d.execute('select item from attempts where idx=? and fold=?',(i,a.fold)).fetchone()
        if old:
            rec=json.loads(zlib.decompress(old[0]))
            require(rec['parent']==r['digest'],'different program')
        else:
            require(not a.replay,'missing program')
            rec=challenge(r,lib,a.samples)
            with d:d.execute('insert into attempts values(?,?,?,?)',
                      (r['digest'],a.fold,i,zlib.compress(raw(rec),3)))
        if a.replay:
            pool=rebuild(r,rec)
            if a.remap:
                again=measure(dict(reversed(list(pool.items()))))
                require(again==rec['metrics'],'order dependence')
        reports=rec['metrics'].values()
        totals.update(n=1,cpu=rec['cpu'],wall=rec['wall'],graphs=len(reports),
                      bad=sum('error' in t for t in reports),miss=sum(t.get('slack',0)<0 for t in reports),
                      pins=sum(len(t.get('margin',[])) for t in reports))
        if totals['n'] in (1,2,5,10) or totals['n']%30==0:print(i,dict(totals),flush=True)
    print('all',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=('selection','train'),default='train')
    for k,x in dict(samples=3,start=0,end=1024,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=x)
    for k in ('test','replay','remap'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if a.test:test()
    collect(a)
