"""Off-line counterfactuals for the mode and wiring policy.

A trial predicts a state polarity per transition and jointly constructs
three outputs, subject to their exact truth constraints. A shared control
and a lane-local node have different multiplicities. The label records the
cost of each action conditional on the other decisions, including suboptimal
legal choices. No actual CPU instance contributes a training example.
"""
from experiments import (assign,Path,sha,raw,cpu,time,library,Counter,argparse,load,restore,Mode,
              programs,unique,validate,disjoint,Control,Graph,WIRES,require,resource,
              json,random,db_open,zlib,code as modes)
from capability import index,ORDERS
from matrix import parts
from workloads import vars_
import math


def code():return sha(Path(__file__).read_bytes()+modes().encode())


def phase_options(values,limit,rng):
    # Collapse indistinguishable control assignments before generating
    # signs. Independent opcodes with identical responses could also be
    # treated separately, at the cost of enlarging the search space.
    groups={}
    for i,t in enumerate(values):
        if t.transition:groups[t]=groups.get(t,0)|(1<<i)
    free=list(groups.values())
    active=sum(free)
    starts=list(dict.fromkeys([0,active,*free,*(active^j for j in free)]))
    if len(starts)>limit:
        mid=starts[2:]
        rng.shuffle(mid)
        starts=starts[:2]+mid[:limit-2]
    while len(starts)<min(limit,1<<len(free)):
        u=sum(a for a in free if rng.randrange(2))
        if u not in starts:starts.append(u)
    return tuple(starts)


def slice_cost(n,modes,signals):
    # Two copies distinguish local gates from all shared logic, without
    # materializing n copies of the same operator. The transition readout
    # gate is common across solutions and excluded here.
    m=(len(modes)-1).bit_length()
    g=Graph(m+4)
    c=Control(g,[k*2 for k in range(1,m+1)])
    out=c.column(signals,([2*m+2,2*m+4],[2*m+6,2*m+8]))
    levels=[g.level[v[0]>>1] for v in out]
    g.out=[v[0] for v in out]
    # The initial-state bit and output enable are real control costs.
    g.out.extend([c.signal(z.rule.origin for z in modes),c.signal(z.rule.flag for z in modes),
               c.signal((z.rule.emit>>4)!=(z.rule.emit&15) for z in modes)])
    one=g.prune().score()[0]
    g.out.extend(v[1] for v in out)
    two=g.prune().score()[0]
    lane=two-one
    common=one-lane
    require(min(lane,common)>=0,'sharing')
    early=max(levels[0]+1,levels[1])
    return [common+n*lane,early,levels[2],common,lane]


def score(v):
    return v[0]+1.65*v[1]+.3*v[2]


def plans(row,values,bits,a,lib):
    cfg=assign(values,bits)
    table,roles=programs(cfg,lib)
    # First retain the complete grammar's marginal costs. Then narrow
    # by three distinct tradeoffs before charging the global circuitry.
    best=[255]*len(WIRES)
    for q in table:
        best[q.wire]=min(best[q.wire],sum(q.prices))
    choices=[]
    seen=set()
    for weight in (0.,.27,1.):
        ranked=sorted(table,key=lambda r:(r.reward(weight),sum(r.depth),r.wire,r.order))
        for q,x in unique(ranked,roles,lib,cfg,a.take):
            if x in seen:continue
            seen.add(x)
            choices.append([q.wire,q.order,slice_cost(row['width'],cfg,x)])
    x=disjoint(cfg,lib)
    choices.append([len(WIRES),0,slice_cost(row['width'],cfg,x)])
    choices.sort(key=lambda q:(score(q[2]),q[0],q[1]))
    return dict(bits=bits,prices=best,options=choices,total=len(table))


def trial(r,a,lib):
    tick=cpu()
    wall=time.monotonic()
    values=restore(r)
    starts=phase_options(values,a.limit,random.Random(r['digest']))
    options=[plans(r,values,b,a,lib) for b in starts]
    best=min(score(t['options'][0][2]) for t in options)
    origin=score(options[0]['options'][0][2])
    return dict(digest=r['digest'],options=options,best=best,base=origin,
              cpu=cpu()-tick,wall=time.monotonic()-wall)


def config(book,a):return dict(engine=code(),book=sha(raw(book)),limit=a.limit,take=a.take)


def collect(a):
    book=load(a.book)
    lib=library()
    db=db_open(a.out,config(book,a))
    totals=Counter()
    for i,row in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        x=db.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if x:
            q=json.loads(zlib.decompress(x[0]))
            require(row['digest']==q['digest'],'different key')
        else:
            q=trial(row,a,lib)
            with db:db.execute('insert into attempts values(?,?,?,?)',
                   (q['digest'],a.fold,i,zlib.compress(raw(q),3)))
        totals.update(n=1,wall=q['wall'],cpu=q['cpu'],orientations=len(q['options']),
                      wires=sum(x['total'] for x in q['options']),win=int(q['best']<q['base']),
                      gain=100*(1.-q['best']/max(q['base'],1.)))
        if totals['n'] in (1,4,20) or totals['n']%128==0:print(i,dict(totals),flush=True)
    print('done',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],default='train')
    for k,v in dict(lanes=1,lane=0,limit=8,take=4,start=0,end=8192).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
