"""Geometry of legal transport channels and independently built switch planes.

Features depend only on the two uncombined circuits and structural cuts.
No fused circuit is constructed, mapped or timed to compute a feature.
A variable-depth trellis represents every nondecreasing assignment.
"""
from additional_bus import open_data,code as evidence
from splice_bus import (Assembly,schedule_op,methods,Graph,Control,cpu,time,sha,raw,Counter,
              require,library,np,read,db_open,fetch,zlib,resource,Path,json,random,dataclass,
              argparse,stamp,code as compiler)
from consequences_bus import circuit,interventions,code as lessons
import gc,math,sqlite3


def code():return sha(Path(__file__).read_bytes()+(evidence()+compiler()+lessons()).encode())


def moments(a):
    low=np.min(a,0)
    high=np.max(a,0)
    return np.concatenate((np.mean(a,0),np.std(a,0),low,high))


def paths(g,m,w):
    """Forward and backward depths, fanout, support, inversion and slack."""
    n=len(g.gates)
    depth=np.array(g.level,np.float32)
    tail=np.zeros(n,np.float32)
    fan=np.zeros((n,2),np.float32)
    reach=[0]+[1<<j for j in range(g.n)]
    for a,b in g.gates[g.n+1:]:
        reach.append(reach[a>>1]|reach[b>>1])
        fan[a>>1,a&1]+=1
        fan[b>>1,b&1]+=1
    dest=[0]*n
    for i,v in enumerate(g.out):
        fan[v>>1,v&1]+=1
        dest[v>>1]|=1<<i
    for v in range(n-1,g.n,-1):
        for x in g.gates[v]:
            tail[x>>1]=max(tail[x>>1],tail[v]+1)
            dest[x>>1]|=dest[v]
    ac=(1<<m)-1
    am=((1<<w)-1)<<m
    bm=am<<w
    info=np.asarray([[(v&ac).bit_count()/m,(v&am).bit_count()/w,(v&bm).bit_count()/w,
                     u.bit_count()/w] for v,u in zip(reach,dest,strict=True)],np.float32)
    return np.column_stack((depth/32,tail/32,(depth.max()-depth-tail)/32,
                 np.log1p(fan)*.5,(fan.min(1)>0).astype(np.float32),info))


def surface(h):
    c=h.core
    x=paths(c,h.d.m,h.d.w)
    result=[]
    for j,line in enumerate(h.sites):
        i=np.asarray(line)
        s=(i&1)[:,None]
        on=x[i>>1]
        left=np.abs(np.diff(on,axis=0))
        flags=[j/max(1,len(h.sites)-1),j==0,j==len(h.sites)-1]
        result.append(np.concatenate((flags,moments(np.hstack((on,s))),left.mean(0))))
    return np.asarray(result,dtype=np.float32),moments(x[c.n+1:]).astype(np.float32)


def planes(d,net):
    """Count control overhead separately from data-carrying arcs.

    Give every layer independent symbolic payloads, sharing the same
    true count and opcode. The propagation through inserted arithmetic
    is left entirely to the predictor.
    """
    w=d.w
    n=net.depth()
    g=Graph(d.m+2*w+n*w)
    a,b,c=d.axes()
    ctrl=Control(g,tuple(2*i for i in c))
    words=tuple(tuple(2*i for i in group) for group in (a,b))
    stack=net.layers(g,ctrl,words,d)
    require(len(stack)==n,'layer count')
    arrays=[]
    for i,play in enumerate(stack):
        lo=1+d.m+2*w+i*w
        row=play(tuple(2*j for j in range(lo,lo+w)))
        arrays.append((row,lo))
    support=[0]*(d.m+w*2+1)+[1<<(j%w) for j in range(n*w)]
    lane_depth=[int(bool(k))-1 for k in support]
    for x,y in g.gates[g.n+1:]:
        p=support[x>>1]|support[y>>1]
        support.append(p)
        lane_depth.append(1+max(lane_depth[x>>1],lane_depth[y>>1]) if p else -1)
    rows=[]
    used=set()
    for i,(output,lo) in enumerate(arrays):
        cone=set(v>>1 for v in output)
        for j in range(len(g.gates)-1,g.n,-1):
            if j in cone:cone.update(t>>1 for t in g.gates[j])
        ids=[j for j in cone if j>g.n]
        counts=[sum(bool(support[j]) for j in ids)/w,len(ids)/w,
                len(set(ids)-used)/w]
        used.update(ids)
        signals=[]
        for j,x in enumerate(output):
            h=support[x>>1]
            spread=[abs(j-t)/w for t in range(w) if h>>t&1]
            signals.append([g.level[x>>1]/16,lane_depth[x>>1]/4,h.bit_count()/2,max(spread,default=0.),
                          int(x==2*(lo+j)),int(h>>j&1),x&1])
        pos=[i==0,i==n-1,i/(n-1),n/8,int(net.kind=='reverse'),net.cut/len(net.order)]
        rows.append(np.concatenate((pos,counts,moments(np.asarray(signals)))))
    return np.asarray(rows,dtype=np.float32)


def dense_context(d,parallel,flow,x):
    r=lambda z:sum(bool(t) for t in z)/len(z)
    meta=[d.w/32,d.m/6,len(set(d.values))/16,r(d.moves),r(d.narrow),
          r([t.flag for t in d.values]),
          r([t.transition for t in d.values]),len(flow.sites)/8]
    for a in (parallel,flow):
        n,h=a.core.score()
        meta+= [n/(32*d.w),h/48]
    return np.asarray([*meta,*x],dtype=np.float32)


@dataclass
class Design:
    parent:str
    width:int
    vectors:np.ndarray
    levels:dict
    context:np.ndarray
    labels:list
    main:tuple

    def dimensions(self):
        return self.vectors.shape[1],next(iter(self.levels.values())).shape[1],len(self.context)

    def size(self):
        return sum(1+math.comb(len(p)+len(self.vectors)-1,len(p)) for p in self.levels.values())


def structure(parent,d,parallel,flow,nets):
    v,x=surface(flow)
    y={k:planes(d,t) for k,t in nets.items()}
    return Design(parent,d.w,v,y,dense_context(d,parallel,flow,x),[],tuple())


def rebuild(row,v,extra,lib,further):
    d,m,tree,p,f=circuit(row,lib)
    note=v['detail']
    require(v['parent']==row['digest'],'inconsistent original')
    metrics=dict(v['metrics'])
    if further:
        require(further['before']==sha(raw(v)) and not set(further['metrics'])&set(metrics),'wrong extra proof')
        require(all(further['checks'][h]['checked']=='proved' for h in further['metrics']),'missing CEC')
        metrics.update(further['metrics'])
    sig=sha(raw([d.w,m,tree,p.identity,f.identity,f.sites,note['programs']]))
    require(sig==note['seal'],'different cores')
    program={}
    nets={}
    labels=[]
    for name,k,net,assembly,order in interventions(row,d,p,f,extra):
        tag=name+'/'+k
        task=note['programs'][tag]
        require(order==tuple(task['order']),'changed assignment')
        nets[name]=net
        h=task['graph']
        program[tag]=h
        if h not in metrics:continue
        target=metrics[h]
        if 'area' not in target:continue
        labels.append((name,k,order,target['area'],target['slack'],h,*task['score']))
    require(set(program)==set(note['programs']),'different intervention list')
    q=structure(row['digest'],d,p,f,nets)
    q.labels=labels
    q.main=tuple(sorted(k for k in nets if k in ('reverse0','rotate1.'+str((d.k+1)//2))))
    return q


def read_examples(book,ledger,supplement,n):
    data=read(book)
    d,cfg=open_data(data,ledger)
    corrections=None
    if supplement:
        corrections=db_open(supplement)
        config=json.loads(corrections.execute('select config from header').fetchone()[0])
        require(config['source']==cfg and config['engine']==evidence(),'recovery identity')
    lib=library()
    examples=[]
    ids=[]
    skipped=[]
    counts=Counter()
    for j in range(n):
        row=data['parts']['train'][j]
        key=row['digest'],'train',j
        v=fetch(d,key)
        require(v is not None,'missing training parent '+str(j))
        e=fetch(corrections,key) if corrections else None
        q=rebuild(row,v,cfg['extra'],lib,e)
        ids.append((j,q.parent,sha(raw(q.labels))))
        if len(q.main)!=2 or len(q.labels)<3 or sum(not x[2] for x in q.labels)!=2:
            skipped.append(j)
            continue
        counts.update(parents=1,observations=len(q.labels),graphs=len({x[5] for x in q.labels}),
              late=sum(x[4]<0 for x in q.labels),trellis=q.size(),
              recovered=len(e['metrics']) if e else 0)
        examples.append((j,q))
    info=dict(parents=n,identity=sha(raw(ids)),measured=counts,skipped=skipped)
    require(len({q.dimensions() for j,q in examples})==1,'inconsistent features')
    return examples,info


def test(a):
    t=cpu()
    deck,info=read_examples(a.book,a.ledger,a.extra,a.n)
    print(info,flush=True)
    for j,q in deck[:4]:
        print(j,q.width,q.dimensions(),q.vectors.shape,q.size(),q.main,flush=True)
    print('CPU',cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('ledger',type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--n',default=6,type=int)
    test(p.parse_args())

