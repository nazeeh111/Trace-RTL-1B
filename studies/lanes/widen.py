"""Test out-of-range direct neural decoding against exact and bounded search."""
from accelerate import (time,require,torch,Counter,Path,np,raw,sha,propose,code as decode,
                         solve,library,load_model)
from antichain import solve as exact,code as chart
from stress import make,read,code as wide
from factorial import cpu,db_open,json,zlib,argparse,graph,stamp,outcome,code as price


def code():
    return sha(Path(__file__).read_bytes()+(decode()+chart()+wide()+price()).encode())


def methods(a):
    registry={}
    net={k.split('=',1)[0]:Path(k.split('=',1)[1]) for k in a.model}
    loaded={k:load_model(f)[0] for k,f in net.items()}
    registry['neutral']=('neutral',None,1)
    registry['exact']=('exact',None,0)
    for w in a.width:
        for k in ('beam','random','geometry','descent'):
            registry[k+'.'+str(w)]=(k,None,w)
        for k,v in loaded.items():
            registry[k+'.'+str(w)]=('descent',v,w)
            if a.pool:registry[k+'_pool.'+str(w)]=('network',v,w)
    return registry,{k:sha(f.read_bytes()) for k,f in net.items()}


def attempt(a,row,lib,registry):
    t=cpu()
    w=time.monotonic()
    c=make(row)
    record=dict(parent=row['digest'],decisions={},preparation=cpu()-t)
    seed=a.seed^int(row['digest'][:8],16)
    candidates={}
    best=None
    for k,(method,net,width) in registry.items():
        start=cpu()
        try:
            if method=='exact':
                expr,note=exact(c,lib)
                best=note['cost']
            elif method=='descent':expr,note=propose(c,net,width,a.steps,seed,lib)
            else:expr,note=solve(c,method,net,width=width,cap=a.cap,seed=seed,lib=lib)
        except ValueError as e:
            if str(e) not in ('polarity budget','cube budget'):raise
            record['decisions'][k]=dict(error=str(e),cpu=cpu()-start)
            continue
        note['full']=cpu()-start
        g=graph(expr,c,row['width'])
        key=sha(g.binary())
        note.update(graph=key,size=g.score(),total=cpu()-start)
        candidates[key]=g
        record['decisions'][k]=note
    if best is not None:
        require(all(x.get('cost',best)>=best for x in record['decisions'].values()),'exact bound')
    record.update(proposal=cpu()-t,candidates=len(candidates),
                  sealed=sha(raw({k:v.get('graph') for k,v in record['decisions'].items()})))
    if a.measure:
        mt=cpu()
        record.update(metrics=outcome(candidates))
        record['measurement']=cpu()-mt
    return dict(record,cpu=cpu()-t,wall=time.monotonic()-w)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=read(a.book)
    lib=library()
    registry,models=methods(a)
    settings=dict(engine=code(),book=sha(raw(data)),actors=list(registry),models=models,
                  cap=a.cap,seed=a.seed,steps=a.steps,lib=stamp(),end=a.end,measure=a.measure)
    db=db_open(a.out,settings)
    print('prepared',sha(raw(settings)),list(registry),flush=True)
    totals=Counter()
    counters={k:Counter() for k in registry}
    for i,r in enumerate(data['rows'][:a.end]):
        if i%a.lanes!=a.lane:continue
        hit=db.execute("select item from attempts where fold='wide' and idx=?",(i,)).fetchone()
        if hit:obj=json.loads(zlib.decompress(hit[0]))
        else:
            obj=attempt(a,r,lib,registry)
            with db:db.execute('insert into attempts values(?,?,?,?)',
                          (r['digest'],'wide',i,zlib.compress(raw(obj),3)))
        require(r['digest']==obj['parent'],'resume')
        t=obj['decisions']['exact'].get('cost')
        for k,v in obj['decisions'].items():
            ctr=counters[k]
            if 'error' in v:ctr.update(fail=1,cpu=v['cpu']);continue
            ctr.update(n=1,aig=v['size'][0],formula=v['cost'],trials=v['trials'],cpu=v['full'])
            if t is not None:ctr.update(hit=int(t==v['cost']),regret=v['cost']-t)
            m=obj.get('metrics',{}).get(v['graph'],{})
            if m.get('slack',-1)>=0:ctr.update(clean=1,area=m['area'])
        totals.update(n=1,cpu=obj['cpu'],wall=obj['wall'],measurement=obj.get('measurement',0.),
                      graphs=obj['candidates'],failures=int(t is None))
        if totals['n'] in (1,2,8) or totals['n']%32==0:print(i,dict(totals),flush=True)
    print('total',dict(totals))
    for k,v in counters.items():print(k,dict(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--width',nargs='+',type=int,default=[1,4])
    p.add_argument('--pool',action='store_true')
    p.add_argument('--measure',action='store_true')
    for k,v in dict(cap=128,seed=701,steps=24,end=384,lanes=1,lane=0).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
