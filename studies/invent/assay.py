"""One implementation per method, shared input relation and local program.

A learned or fixed operator synthesizes a new interval list via dynamic
programming. All decisions, including ordinary prefix generators and
a regression controller, are bound before any measurement. No method
can use synthesis for ranking within a design.
"""
from rival import optimize,code as additive
from synthesize import (Path,read_policy,torch,raw,cpu,json,features,sha,require,load,
                  predict,db_open,argparse,random,assign,restore,zlib,code as model)
from chunks import (base,tail,pack,expand,stamp,resource,graph,unpack,cells,library,Counter,
                    equivalence,time)
from duel import classical,neural,load_pair,code as circuits
from prefix import catalogue
from interventions import outcome


def code():return sha(Path(__file__).read_bytes()+(model()+additive()+circuits()).encode())


def settings(a):
    models={}
    weights={}
    for item in a.name:
        key,path=item.split('=',1)
        require(key.isidentifier() and key not in models,'name')
        src=Path(path)
        weights[key]=sha(src.read_bytes())
        if src.suffix=='.json':
            q=json.loads(src.read_bytes())
            require(q['engine']==additive(),'regression version')
            models[key]=q
        else:models[key]=read_policy(src)[0]
    if a.phase:
        weights['.phase']=sha(a.phase.read_bytes())
        phase=load_pair(a.phase)[0]
    else:phase=None
    return weights,models,phase


def traditional(n,key):
    if key in ('bk','sk','ks','linear'):tree=base(n,key)
    elif key=='partial':tree=tail(n,max(0,(n-16+1)//2))
    elif key=='min':
        # Size-depth optimum satisfying a fixed graph deadline when
        # available. Compare only graph statistics, without remapping.
        options=[(q.stats(),k) for k,q in catalogue(n).items()]
        def grade(r):
            s,k=r
            return max(0,s['depth']-15),s['size'],s['depth'],s['fanout'],k
        tree=catalogue(n)[min(options,key=grade)[1]]
    else:raise ValueError('traditional policy')
    return pack(tree,cells(tree,'mux',None)),{}


def program(w,m,x,actor,due):
    if isinstance(actor,str) and actor!='fixed':return traditional(w-1,actor)
    if isinstance(actor,dict):return optimize(features(w,m,x),w,actor,due)
    return predict(None if isinstance(actor,str) else actor,w,m,x,due)


def propose(r,a,lib,models,phase):
    start=cpu()
    wall=time.monotonic()
    w=r['width']
    ref=assign(restore(r),0)
    if phase is not None:m,x,q=neural(ref,w,lib,'edge',None,phase)
    else:m,x,q=classical(ref,w,lib,a.dag,random.Random(r['digest']))
    prep=cpu()-start
    pool={}
    programs={}
    actors={**{s:s for s in a.classic},**models}
    require(len(actors)==len(a.classic)+len(models),'duplicate actor')
    for k,actor in actors.items():
        for due in (a.deadline if k not in a.classic or k=='fixed' else [0.]):
            t=cpu()
            schedule,more=program(w,m,x,actor,due)
            g=graph(w,m,x,*expand(schedule))
            h=sha(g.binary())
            pool[h]=g
            key=k if not due else k+'_'+str(round(1000*due))
            require(key not in programs,'duplicate key')
            programs[key]=dict(graph=h,plan=schedule,more=more,size=g.score(),total=cpu()-t)
    return dict(parent=r['digest'],local=q,prep=prep,decisions=programs,
                seal=sha(raw({k:t['graph'] for k,t in programs.items()})),
                proposal=cpu()-start,wall=time.monotonic()-wall),pool


def replay(r,row):
    require(row['parent']==r['digest'] and
            sha(raw({k:t['graph'] for k,t in row['decisions'].items()}))==row['seal'],'seal')
    q=row['local']
    m=assign(restore(r),q['bits'])
    pool={}
    for s in row['decisions'].values():
        g=graph(r['width'],m,unpack(q['expr']),*expand(s['plan']))
        key=sha(g.binary())
        require(key==s['graph'] and unpack(s['size'])==g.score(),'wrong circuit')
        pool[key]=g
    require(set(pool)==set(row['metrics']) and equivalence(r,pool)==row['proof'],'mismatch')
    return pool


def collect(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    b=load(a.book)
    lib=library()
    weights,models,phase=settings(a)
    cfg=dict(engine=code(),book=sha(raw(b)),weights=weights,technology=stamp(),
             classic=a.classic,deadline=a.deadline,dag=a.dag,fold=a.fold)
    db=db_open(a.out,cfg)
    print('actors',sha(raw(cfg)),list(weights),flush=True)
    totals=Counter()
    for i,r in enumerate(b['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        old=db.execute('select item from attempts where fold=? and idx=?',(a.fold,i)).fetchone()
        if old:
            q=json.loads(zlib.decompress(old[0]))
            require(q['parent']==r['digest'],'different case')
        else:
            require(not a.replay,'missing case')
            t=cpu()
            start=time.monotonic()
            q,pool=propose(r,a,lib,models,phase)
            q['proof']=equivalence(r,pool)
            p=cpu()
            q['metrics']=outcome(pool)
            q.update(cpu=cpu()-t,wall=time.monotonic()-start,measurement=cpu()-p)
            with db:db.execute('insert into attempts values(?,?,?,?)',(r['digest'],a.fold,i,zlib.compress(raw(q),3)))
        if a.replay:replay(r,q)
        totals.update(n=1,cpu=q['cpu'],graphs=len(q['metrics']),verify=q['measurement'],wall=q['wall'],
                    bad=sum('error' in w for w in q['metrics'].values()))
        if totals['n'] in (1,3,10) or totals['n']%25==0:print(i,dict(totals),flush=True)
    print('all',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--dag',choices=['sweep','analytic','separate'],default='sweep')
    p.add_argument('--classic',nargs='+',default=['bk','linear','min','partial','fixed'])
    p.add_argument('--name',nargs='+',default=[])
    p.add_argument('--deadline',type=float,nargs='+',default=[1.8])
    p.add_argument('--phase',type=Path)
    p.add_argument('--fold',choices=['train','selection'],default='selection')
    for k,v in dict(start=0,end=192,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--replay',action='store_true')
    collect(p.parse_args())
