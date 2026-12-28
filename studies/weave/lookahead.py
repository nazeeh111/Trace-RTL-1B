"""Generate gates under a common branch, completion and measurement budget.

The fixed and trained expansions use identical one-step constraint
solutions. Both can rank the same number of states by their completed
terminal expressions after the last step. A direct emission has one
priced final program. A beam run keeps a specified number of prefixes
at each step. The full logical area, mapping and layout remain hidden
from generators during the effort-limited version.
"""
from rollout import (root,branch,decode,Relation,GATES,library,options,restore,
                   Task,require,np,Counter,raw,sha,Path,cpu,time,math,random)
from outlook import Power,torch,recover,code as value_version
from signature import oracle
from arena import (load,direct,equivalence,measure,static,json,argparse,resource,
             db_open,fetch,report,status,zlib,stamp,write,code as earlier)


def code():return sha(Path(__file__).read_bytes()+(value_version()+earlier()).encode())


def predict(batch,strategy,net,mode):
    _,rows,x,f=batch
    price=rows[:,0].astype(np.float32)*.42
    floor=(rows[:,0]-rows[:,1]+rows[:,2]).astype(np.float32)*.42
    if net is None:
        if strategy=='catalogue':return price,price
        if strategy=='floor':return price,.35*price+.65*floor
        if strategy=='scalars':
            # Smoothness and shared wires.
            adj=f[:,111]+f[:,151]+f[:,191]
            share=f[:,39:57].reshape(-1,3,6)[:,:,4:].sum((1,2))
            direct=price+adj-.42*share
            return direct,direct
        raise ValueError('strategy')
    with torch.no_grad():
        direct,later,area,delay=net(torch.from_numpy(f)).numpy().T
    if mode=='proxy':return direct,direct
    if mode=='future':return direct,later
    if mode=='mapping':return area,area
    if mode=='mapping-future':return area,area+later-direct
    if mode=='mixed':return .5*area+.5*direct,.5*area+.5*direct+later-direct
    if mode=='trust':
        # Partial control against extrapolation and predictions outside
        # the logged distribution. No public design enters this tradeoff.
        result=.6*direct+.4*area
        centered=result-np.median(result)
        delta=price-np.median(price)
        guarded=delta+np.clip(centered-delta,-2.5,2.5)
        return guarded,guarded+later-direct
    raise ValueError('mode')


def shortlist(paths,y,belief,n,diverse):
    order=np.argsort(belief,kind='stable')
    if not diverse:return order[:n].tolist()
    seen=set()
    selected=[]
    others=[]
    for j in order:
        key=tuple(y[j,3:9])
        if key in seen:others.append(j)
        else:
            seen.add(key)
            selected.append(j)
        if len(selected)==n:break
    return selected+others[:max(0,n-len(selected))]


def branch_obs(task,width,active):
    p,y,x=branch(task,active,range(len(GATES)))
    valid=np.flatnonzero(y[:,0]>=0)
    q,y,x=p[valid],y[valid],x[valid]
    f,_=oracle(task,width,q,y,x)
    return len(p),(q,y,x,f)


def generate(task,width,name,net,mode,beam=1,depth=4,take=1,retain=1,diverse=True):
    require(1<=take<=retain and 1<=depth<=4,'generation budget')
    first=root(task)
    t=cpu()
    start=[first]
    # Score retained parents and new children together to keep the
    # reference of the learned prices comparable across all depths.
    all_=[first]
    used=0
    feasible=0
    for j in range(depth):
        calls,batch=branch_obs(task,width,start)
        used+=calls
        q,y,x,f=batch
        feasible+=len(y)
        _,belief=predict(batch,name,net,mode)
        require(np.isfinite(belief).all(),'prediction')
        keep=shortlist(q,y,belief,beam,diverse)
        start=[decode(tuple(q[j].tolist()),y[j]) for j in keep]
        all_.extend(start)
    paths=[v.path for v in all_]
    y,x=task.run(paths)
    f,_=oracle(task,width,paths,y,x)
    raw_score,_=predict((paths,y,x,f),name,net,mode)
    order=np.argsort(raw_score,kind='stable').tolist()
    candidates=[paths[j] for j in order[:retain]]
    stats=dict(states=used+1,feasible=feasible+1,closing=len(paths),
               expanded=depth,retained=len(paths),completed=len(candidates),cpu=cpu()-t)
    results=list(direct(task,candidates,width))
    if retain>1:
        # Rerank only in explicit search runs that pay for these
        # completions. Otherwise emit the unscreened primary program.
        results.sort(key=lambda item:item[3][0])
    return results[:take],stats


def strategies(task,width,nets,a,lib):
    for name,(net,mode) in nets.items():
        t=cpu()
        if name=='classic':
            price,b=static(task.rel,lib)
            yield name,[(None,b,price,None)],dict(trees=648,completed=1),cpu()-t
        else:
            outcomes,stats=generate(task,width,name,net,mode,a.beam,a.depth,a.take,a.retain,a.diverse)
            yield name,outcomes,stats,cpu()-t


def evaluate(r,lib,nets,a):
    start=time.monotonic()
    t=cpu()
    style=options(r)
    task=Task(Relation(restore(r),style),lib)
    programs={}
    pool={}
    for name,seq,stats,seconds in strategies(task,r['width'],nets,a,lib):
        actions=[]
        for path,block,price,forecast in seq:
            g=block.graph(r['width'],a.tree)
            h=sha(g.binary())
            actions.append(dict(path=path,graph=h,score=g.score(),cost=price,forecast=forecast))
            pool[h]=g
        programs[name]=dict(attempts=actions,stats=stats,cpu=seconds)
    pre=cpu()-t
    nodes=equivalence(r,pool)
    check=cpu()-t-pre
    labels=measure(pool) if a.map else {}
    return dict(parent=r['digest'],style=style,programs=programs,labels=labels,seal=sha(raw(programs)),
         graphs=len(pool),nodes=nodes,cpu=cpu()-t,generated=pre,proof=check,wall=time.monotonic()-start)


def models(a):
    meta={}
    cache={}
    nets={k:(None,None) for k in ['classic',*a.controls]}
    for desc in a.model:
        label,assignment=desc.split('=',1)
        mode,filename=assignment.split('@',1)
        require(label not in nets and label!='cost','duplicate')
        if filename not in cache:cache[filename]=recover(Path(filename))
        model,info=cache[filename]
        if mode not in ('proxy','future'):
            require(info['meta']['measured']>0 and info['meta']['method']=='joint','untrained label')
        meta[label]=dict(mode=mode,model=info,sha=sha(Path(filename).read_bytes()))
        nets[label]=(model,mode)
    return nets,meta


def run(a):
    torch.set_num_threads(1)
    b=load(a.book)
    lib=library()
    nets,meta=models(a)
    cfg=dict(engine=code(),inputs=sha(raw(b)),networks=meta,methods=list(nets),beam=a.beam,
           depth=a.depth,take=a.take,retain=a.retain,tree=a.tree,diverse=a.diverse,
           measure=stamp() if a.map else None)
    d=db_open(a.out,cfg)
    sums={k:Counter() for k in [*nets,'cost']}
    for i,r in enumerate(b['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],a.fold,i
        q=fetch(d,key)
        if not q:
            q=evaluate(r,lib,nets,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(q),5)))
        require(q['parent']==r['digest'] and sha(raw(q['programs']))==q['seal'],'changed run')
        report(q,sums)
        if sums['cost']['n'] in (1,4,16) or sums['cost']['n']%64==0:print(i,status(sums),flush=True)
    print('totals',status(sums),dict(sums['cost']),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--controls',nargs='*',choices=('catalogue','floor','scalars'),default=['catalogue'])
    p.add_argument('--fold',choices=('selection','train'),default='selection')
    p.add_argument('--tree',choices=('linear','bk','sk','ks'),default='bk')
    p.add_argument('--map',action='store_true')
    p.add_argument('--diverse',action=argparse.BooleanOptionalAction,default=True)
    for k,v in dict(beam=1,depth=4,take=1,retain=1,lanes=1,lane=0,start=0,end=384).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

