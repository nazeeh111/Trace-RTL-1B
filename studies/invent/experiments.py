"""Measure four off-policy interventions for each synthetic processor.

The vertices cross a change to the common data program and a change
to the transport network. Seal all decisions before invoking ABC.
"""
from capability import (Path,sha,raw,time,cpu,itertools,Counter,Problem,require,json,Graph,validate,
               codes,library,programs,unique,lru_cache,argparse,code as proposal,WIRES)
from matrix import Control,core,lut,base,disjoint,Mode,Universe,align
from infer import linear
from prefix import Network,network
from workloads import load,restore,invert,code as data
from interventions import outcome,stamp,db_open,zlib
from squares import contrasts
import random,resource


ORDER=('base','wire','scan','both')


def code():return sha(Path(__file__).read_bytes()+(proposal()+data()).encode())


def assign(values,bits):
    require(0<=bits<1<<len(values),'response phases')
    return tuple(Mode(0,False,invert(t) if (bits>>j)&1 else t)
                        for j,t in enumerate(values))


def ports(m,n):
    return tuple(range(m+1,m+n+1)),tuple(range(m+n+1,m+2*n+1)),tuple(range(1,m+1))


def graph(width,modes,signals,topology,cells):
    m=(len(modes)-1).bit_length()
    a,b,c=ports(m,width)
    g=Graph(m+2*width)
    ctrl=Control(g,[2*i for i in c])
    ops=([2*i for i in a],[2*i for i in b])
    gate=ctrl.signal(not t.rule.flag for t in modes)
    g.out=core(g,ctrl,modes,signals,ops,topology,'mux',gate,policy=cells)
    return g.prune()


def reference(values,width):
    # Independent literal truth-table recurrence, including the final
    # comparison output. This intentionally does not use the prefix builder.
    m=(len(values)-1).bit_length()
    a,b,c=ports(m,width)
    u=Universe(linear(a,b,c),cap=500000)
    outputs=[]
    for v in values:
        trace=[]
        state=v.origin
        for i,j in zip(a,b,strict=True):
            pins=(u.pins[i],u.pins[j],state)
            trace.append(lut(u,v.emit,pins))
            state=lut(u,v.transition,pins)
        if v.flag:trace[0]=lut(u,v.end,pins)
        outputs.append(trace)
    for k in reversed(c):
        h=len(outputs)//2
        outputs=[[u.MUX(u.pins[k],x,y) for x,y in zip(l,r,strict=True)]
                 for l,r in zip(outputs[:h],outputs[h:],strict=True)]
    require(len(outputs)==1,'control projection')
    return u,tuple(outputs[0])


def explore(n,rng,rate):
    """Build legality backward. A suffix join requests the missing left
    block from an earlier column. That column can choose its own split.
    """
    links=[{0,j} for j in range(n+1)]
    extra=[]
    for j in range(n,0,-1):
        points=sorted(links[j])
        def refine(lo,hi,d):
            if hi-lo<=1 or rng.random()>rate/(1.+d*.16):return
            methods=(hi-1,(lo+hi)//2,rng.randint(lo+1,hi-1))
            p=rng.choice(methods)
            links[j].add(p)
            refine(lo,p,d+1)
            refine(p,hi,d+1)
        for lo,hi in zip(points,points[1:]):refine(lo,hi,0)
        xs=sorted(links[j])
        for i,t in zip(xs,xs[1:]):
            extra.append((i,j))
            links[t-1].add(i)
    l=network(n,extra)
    l.graph()
    return l


def scheme(n,rng,default=False):
    if default:return base(n,'bk'),'mux'
    q=rng.random()
    if q<.42:tree=base(n,rng.choice(['linear','bk','sk','ks']))
    else:tree=explore(n,rng,rng.uniform(.08,.89))
    return tree,rng.choice(['mux','generate','groups','mixed','mixed','prefix'])


def cells(tree,method,rng):
    def g(v):
        if method=='mixed':return rng.randrange(2)
        return method=='generate' or (method=='groups' and v[0]) or (method=='prefix' and not v[0])
    return {v:'generate' if g(v) else 'mux' for v in tree.parts}


def schedule(n,rng,default):
    tree,method=scheme(n,rng,default)
    parts=cells(tree,method,rng)
    return tree,parts,dict(n=n,parts=tree.parts,method=method,
                     flags=[int(parts[v]=='generate') for v in tree.parts],stats=tree.stats())


def expression(values,bits,lib,rng,baseline):
    modes=assign(values,bits)
    if (baseline and rng.randrange(2)) or (not baseline and rng.random()<.11):
        expr=disjoint(modes,lib)
        return modes,expr,dict(wire=-1,bits=bits,expr=expr)
    plans,roles=programs(modes,lib,rng.choice([0.,.1,.35]) if not baseline else 0.)
    idx=0
    if not baseline:
        q=rng.random()
        idx=0 if q<.25 else rng.randrange(min(len(plans),12)) if q<.67 else rng.randrange(len(plans))
    plan=plans[idx]
    expr=plan.evaluate(roles,lib)
    validate(modes,expr)
    return modes,expr,dict(wire=plan.wire,index=idx,bits=bits,expr=expr,prices=plan.prices,
                     masks=plan.masks,assigned=plan.assigned,order=plan.order,roles=roles)


def crossing(row,lib):
    rng=random.Random('combination.'+row['digest'])
    values=restore(row)
    n=row['width']
    bits=sum(((t.transition!=0) and rng.randrange(2))<<j for j,t in enumerate(values))
    plans=[expression(values,v,lib,rng,k==0) for k,v in enumerate((0,bits))]
    scans=[schedule(n-1,rng,True),schedule(n-1,rng,False)]
    record=dict(parent=row['digest'],plans=[s[-1] for s in plans],
                scans=[s[-1] for s in scans],arms={})
    pool={}
    for k,name in enumerate(ORDER):
        m,x,_=plans[k%2]
        top,y,_=scans[k//2]
        g=graph(n,m,x,top,y)
        h=sha(g.binary())
        pool[h]=g
        record['arms'][name]=dict(graph=h,size=g.score())
    return record,pool


def unpack(v):
    if isinstance(v,list):return tuple(unpack(x) for x in v)
    return v


def rebuild(row,record):
    values=restore(row)
    pool={}
    require(row['digest']==record['parent'],'wrong record')
    for j,name in enumerate(ORDER):
        p=record['plans'][j%2]
        s=record['scans'][j//2]
        m=assign(values,p['bits'])
        tree=Network(s['n'],unpack(s['parts']))
        require(tree.stats()==s['stats'],'topology')
        y={v:'generate' if b else 'mux' for v,b in zip(tree.parts,s['flags'],strict=True)}
        g=graph(row['width'],m,unpack(p['expr']),tree,y)
        h=sha(g.binary())
        require(record['arms'][name]['graph']==h,'replay')
        pool[h]=g
    return pool


def equivalence(row,pool):
    u,ys=reference(restore(row),row['width'])
    for h,g in pool.items():
        require(sha(g.binary())==h and u.load(g)==ys,'functional mismatch')
    return len(u.nodes)


def setup(book):return dict(engine=code(),inputs=sha(raw(book)),technology=stamp())


def trial(row,lib):
    t=cpu()
    w=time.monotonic()
    rec,pool=crossing(row,lib)
    rec['propose']=cpu()-t
    rec['sealed']=sha(raw(rec['arms']))
    rec['nodes']=equivalence(row,pool)
    v=cpu()
    rec.update(metrics=outcome(pool))
    rec.update(measure=cpu()-v,cpu=cpu()-t,wall=time.monotonic()-w)
    return rec


def collect(a):
    book=load(a.book)
    db=db_open(a.out,setup(book))
    lib=library()
    totals=Counter()
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        old=db.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if old:
            rec=json.loads(zlib.decompress(old[0]))
            require(rec['parent']==r['digest'],'wrong problem')
        else:
            require(not a.replay,'missing program')
            rec=trial(r,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',
                        (r['digest'],a.fold,i,zlib.compress(raw(rec),3)))
        if a.replay:
            pool=rebuild(r,rec)
            require(rec['nodes']==equivalence(r,pool),'different certificate')
        v=rec['metrics']
        pk=[v[rec['arms'][k]['graph']] for k in ORDER]
        totals.update(n=1,cpu=rec['cpu'],wall=rec['wall'],graphs=len(v),measure=rec['measure'],
                      bad=sum('error' in w for w in v.values()),distinct=int(len(v)==4))
        if all(w.get('slack',-1)>=0 for w in pk):
            q=contrasts([w['area'] for w in pk])
            totals.update(usable=1,strict=q['strict'],win=q['beneficial'],gain=100*q['gain'])
        if totals['n'] in (1,2,8) or totals['n']%20==0:print(i,dict(totals),flush=True)
    print('collected',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],default='train')
    for k,v in dict(lanes=1,lane=0,start=0,end=1536).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--replay',action='store_true')
    collect(p.parse_args())
