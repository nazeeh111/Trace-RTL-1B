"""Generate exact one- and two-step interventions on shared gates.

A step is a command replacing a gate with a new operation. Normalize
and rebind every scalar after the edit. Record every feasible edit
including ties and temporary regressions. Store a short trace, not
a complete copy of the expanded candidate matrix. Only the separately
measured interventions have synthesis supervision.
"""
from intervention import (Network,HERE,raw,sha,require,composition,cpu,time,argparse,np,Counter,
        lru_cache,json,reference,outcome,resource,random,stamp,fetch,zlib,db_open,restore,
        starts,read,library,Path,AND,XOR,MUX,WIRE,FEES,DELAY,dataclass,scalar,op,flip,variable,
        transform,semantic,basis,itertools,commands,assignment,screen,normalize,bind,
        code as semantics)
from schema import (contract,arm,static,Relation,Task,generate,gate_seeds,GATES)
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+semantics().encode())


def program(x):return Network(x[0],tuple(map(tuple,x[1])),tuple(x[2]))


def prepare(task,w,lib,limit=5):
    seq=[()]+[(i,) for i in range(len(GATES))]
    x=gate_seeds(task,seq,w,limit)
    if not x:return None
    from schema import rebuild
    b,t=min(x,key=lambda p:p[1]['proxy'])
    net,p=rebuild(b,task.rel.m)
    return net,b,t


def minimal(task,net):
    # Iterate instruction classes exactly once. Avoid indices depending
    # on input names, and prefer a low-variation broadcast word.
    masks,_,n=assignment(task,net)
    require(n==task.rel.n,'uncovered parent')
    legal=[np.flatnonzero((masks>>i)&1) for i in range(n)]
    q=task.rel
    pop=np.zeros((n,n),np.int32)
    for j,t in enumerate(q.indices):
        for b in range(q.m):pop[t,q.indices[j^(1<<b)]]+=1
    # Cost of broadcast disagreement on the adjacency graph of opcodes.
    # Include the actual incoming-state wire, not an arbitrary phase bit.
    origin=np.array([x.origin for x in q.rules])
    init=[(v>>2)*2+((v&1)^origin[j]) for j,v in enumerate(legal)]
    chose=np.zeros(n,np.int32)
    selected=np.array([a[0] for a in init])
    for _ in range(3):
        changed=0
        for j in range(n):
            if len(init[j])==1:continue
            d=np.bitwise_count(np.bitwise_xor(init[j][:,None],selected))
            c=d@(pop[j]*8+1)
            k=int(c.argmin())
            if c[k]<c[chose[j]]:
                chose[j]=k
                selected[j]=init[j][k]
                changed+=1
        if not changed:break
    return bind(task,net,lambda i,choices,prev:legal[i][chose[i]])


def score(unit):
    return unit[0]+.6*unit[1]+.2*unit[2]


def complete(task,net,w,binding='smooth'):
    if binding=='smooth':b,witness=minimal(task,net)
    else:b,witness=bind(task,net)
    return b,dict(control=witness,estimate=composition(b,w),price=net.price(),
                seal=sha(raw([b.cols,b.witness,b.initial,b.enable])))


def choices(task,net):
    if not net.rows:return {},0,'',0
    cmd=commands(net.q,len(net.rows))
    obs,bits=screen(task,net,cmd)
    ok=np.flatnonzero(obs[:,0]==task.rel.n)
    by=defaultdict(list)
    for i in ok:
        p=normalize(net,cmd[i])
        if p!=net:by[p].append(int(i))
    return dict(by),len(cmd),sha(obs.tobytes()+bits.tobytes()),len(ok)


def walk(task,net,w,binding='smooth'):
    by,n,seal,m=choices(task,net)
    nodes={}
    for u,ids in by.items():
        b,z=complete(task,u,w,binding)
        nodes[str(ids[0])]=dict(z,ways=ids,network=u.state())
    return dict(edits=n,feasible=m,seal=seal,results=nodes)


def branch(task,net,w,cap,salt,binding):
    root=walk(task,net,w,binding)
    ops=root['results']
    order=sorted(ops,key=lambda k:(score(ops[k]['estimate']),int(k)))
    if cap and order:
        # Mix attractive and adverse first moves. The second draw is
        # uniform among the remainder, including negative examples.
        count=1+(cap-1)//2
        rest=order[count:]
        random.Random(salt).shuffle(rest)
        sub=(order[:count]+rest)[:cap]
    else:sub=[]
    for k in sub:
        row=ops[k]
        row['more']=walk(task,program(row['network']),w,binding)
    return root


def rollout(row,k,a,lib):
    w=row['width']
    task,b,plan,net,pins=starts(row,lib,k,a.limit)
    m=task.rel.m
    require(max([0]+list(pins))<(1<<(1<<m)),'control value')
    seed=dict(network=net.state(),source=plan,pins=pins,price=net.price(),estimate=composition(b,w))
    alt,base=complete(task,net,w,a.binding)
    seed.update(rebound=base)
    trace=branch(task,net,w,a.steps,int(row['digest'][:13],16),a.binding)
    return dict(encoding=k,start=seed,trace=trace)


def observation(row,a,lib):
    t=cpu()
    wall=time.monotonic()
    data=[rollout(row,k,a,lib) for k in a.codes]
    return dict(parent=row['digest'],cpu=cpu()-t,wall=time.monotonic()-wall,cases=data,seal=sha(raw(data)))


def summarize(v,counts):
    require(sha(raw(v['cases']))==v['seal'],'rollout checksum')
    counts['cpu']+=v['cpu']
    for case in v['cases']:
        s=case['start']
        r=case['trace']
        hits=r['results']
        first=score(s['estimate'])
        base=score(s['rebound']['estimate'])
        best=min([base,first]+[score(q['estimate']) for q in hits.values()])
        total=best
        barrier=False
        nodes=len(hits)
        n=r['edits']
        ok=r['feasible']
        for q in hits.values():
            if 'more' not in q:continue
            z=q['more']
            n+=z['edits']
            nodes+=len(z['results'])
            ok+=z['feasible']
            value=min([best]+[score(item['estimate']) for item in z['results'].values()])
            if value<best and score(q['estimate'])>first:barrier=True
            total=min(total,value)
        counts.update(n=1,edits=n,legal=ok,programs=nodes,improved=best<first,
                      saved=100*(1-best/first),extra=total<best,barrier=barrier,
                      overall=100*(1-total/first))


def run(a):
    lib=library()
    b=read(a.book)
    cfg=dict(rollout=code(),book=sha(raw(b)),codes=a.codes,binding=a.binding,steps=a.steps,limit=a.limit)
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        row=b['parts']['train'][i]
        key=row['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=observation(row,a,lib)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),4)))
        require(v['parent']==key[0],'wrong parent')
        summarize(v,z)
        if i<a.start+2*a.stride or ((i-a.start)//a.stride)%32==31:
            print(i,{k:round(q,3) for k,q in z.items()},resource.getrusage(0).ru_maxrss,flush=True)
    print('total',dict(z),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--binding',choices=('first','smooth'),default='smooth')
    p.add_argument('--codes',nargs='+',type=int,default=[2])
    for k,v in dict(start=0,end=1024,stride=1,steps=3,limit=5).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
