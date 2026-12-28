"""Closed-loop tests of neural gate generation, including all failures.

Weight-only policies consume a fixed sequence budget, call the relation
solver once per emitted sequence and never observe its quality while
generating gates. Classical policies from the same alphabet can access
the estimated terminal costs after every action. Their actual work and
CPU consumption are reported independently.
"""
from author import (Task,Relation,Analyzer,GATES,STOP,WIDTH,COUNT,torch,require,
           library,restore,author,recover,cpu,time,json,options,random,resource,
           raw,sha,Path,write,np,Counter,argparse,db_open,zlib,load,code as model)
from rollout import static,beam,composition,root,branch,retain,code as teacher
from consequence import fetch,measure,equivalence,stamp
from feedback import code as actual


def code():return sha(Path(__file__).read_bytes()+(model()+teacher()+actual()).encode())


def direct(task,programs,width):
    y,_=task.run(programs)
    require((y[:,0]>=0).all(),'writer generated impossible sequence')
    for p,r in zip(programs,y,strict=True):
        b=task.lower(p,r)
        yield tuple(p),b,int(r[0]),composition(b,width)


def fixed(task,width,method,a,seed):
    if method=='classic':
        price,block=static(task.rel,task.lib)
        return [(None,block,price,composition(block,width))],dict(trees=648,completed=1)
    if method=='root':return list(direct(task,[()],width)),dict(branches=1,completed=1)
    if method in ('greedy','beam'):
        w=1 if method=='greedy' else a.beam
        pool,n=beam(task,a.depth,w,range(len(GATES)))
        keep=sorted(pool.values(),key=lambda x:x.price)[:a.take]
        return list(direct(task,[q.path for q in keep],width)),dict(states=sum(v[0] for v in n)+1,
                    completed=len(keep),passes=len(n))
    require(method=='random','unknown ablation')
    rng=random.Random('random.2.'+seed)
    s=Analyzer(task,width)
    programs=[]
    steps=0
    for _ in range(a.take):
        p=()
        for k in range(rng.randint(1,a.depth)):
            w=s.observe(p)
            steps+=1
            p=p+(int(rng.choice(np.flatnonzero(w.valid[:STOP]))),)
        programs.append(p)
    return list(direct(task,programs,width)),dict(states=steps,completed=len(programs))


def strategies(task,width,nets,a,seed):
    for i,net in nets.items():
        t=cpu()
        if isinstance(net,str):
            results,stats=fixed(task,width,net,a,seed)
            yield i,results,stats,cpu()-t
            continue
        sensors=Analyzer(task,width)
        paths,q=author(net,sensors,a.depth,beam=a.beam if a.take>1 else 1,
                         mix=a.mix,keep=a.take)
        items=list(direct(task,paths,width))
        yield i,items,dict(q,completed=len(paths)),cpu()-t


def decode(r,nets,a,lib):
    style=options(r)
    task=Task(Relation(restore(r),style),lib)
    entries={}
    pool={}
    for key,items,stats,seconds in strategies(task,r['width'],nets,a,r['digest']):
        choices=[]
        for p,b,c,score in items:
            g=b.graph(r['width'],a.tree)
            h=sha(g.binary())
            choices.append(dict(path=p,cost=c,forecast=score,score=g.score(),graph=h))
            pool[h]=g
        entries[key]=dict(attempts=choices,stats=stats,cpu=seconds)
    return entries,pool


def evaluate(r,nets,a,lib):
    t=cpu()
    start=time.monotonic()
    programs,pool=decode(r,nets,a,lib)
    prepared=cpu()-t
    nodes=equivalence(r,pool)
    proof=cpu()-t-prepared
    labels=measure(pool) if a.map else {}
    return dict(parent=r['digest'],style=options(r),programs=programs,nodes=nodes,
            labels=labels,graphs=len(pool),generated=prepared,proof=proof,cpu=cpu()-t,
            wall=time.monotonic()-start,seal=sha(raw(programs)))


def report(q,results):
    ref=q['programs']['classic']['attempts'][0]
    base=ref['score'][0]
    default=q['labels'].get(ref['graph'])
    for name,rec in q['programs'].items():
        c=results[name]
        u=rec['attempts']
        small=min(t['score'][0] for t in u)
        start=u[0]['score'][0]
        c.update(n=1,first=100*(1-start/base),search=100*(1-small/base),win=int(small<base),
             loss=int(small>base),cpu=rec['cpu'],decisions=rec['stats'].get('states',0),
             visits=len(u),edits=len(u[0]['path'] or ()),empty=int(not u[0]['path']))
        if not q['labels']:continue
        obs=[q['labels'][v['graph']] for v in u]
        ok=[v for v in obs if v.get('slack',-1)>=0]
        c.update(miss=sum(v.get('slack',0)<0 for v in obs),error=sum('area' not in v for v in obs))
        if not default or default.get('slack',-1)<0:continue
        if ok:
            m=min(v['area'] for v in ok)
            gain=100*(1-m/default['area'])
            c.update(matched=1,mapped=gain,wins=int(gain>0),losses=int(gain<0),retained=max(gain,0.))
        else:c.update(fail=1)
    results['cost'].update(n=1,wall=q['wall'],cpu=q['cpu'],proof=q['proof'],nodes=q['nodes'],
                      unique=q['graphs'],build=q['generated'])


def status(data):
    def mean(r,k,d='n'):return round(r[k]/max(r[d],1),3)
    return {k:[v['n'],v['win'],v['loss'],mean(v,'first'),mean(v,'search'),mean(v,'edits'),
             v['matched'],mean(v,'mapped','matched'),mean(v,'retained'),round(v['cpu'],3)]
             for k,v in data.items() if k!='cost'}


def models(a):
    names={}
    nets={}
    for arg in ['classic','root',*a.controls]:
        require(arg not in nets,'duplicate')
        names[arg]=nets[arg]=arg
    for item in a.model:
        k,path=item.split('=',1)
        require(k not in nets and k!='cost','duplicate model')
        nets[k],info=recover(Path(path))
        names[k]=dict(digest=sha(Path(path).read_bytes()),config=info)
    return nets,names


def configuration(b,registered,a):
    return dict(engine=code(),book=sha(raw(b)),models=registered,tree=a.tree,depth=a.depth,
          beam=a.beam,take=a.take,mix=a.mix,mapping=stamp() if a.map else None)


def run(a):
    torch.set_num_threads(1)
    b=load(a.book)
    nets,names=models(a)
    lib=library()
    cfg=configuration(b,names,a)
    d=db_open(a.out,cfg)
    total={k:Counter() for k in [*nets,'cost']}
    print('start',a.fold,a.take,list(nets),flush=True)
    for i,r in enumerate(b['parts'][a.fold][a.start:a.end],a.start):
        if i%a.lanes!=a.lane:continue
        key=(r['digest'],a.fold,i)
        q=fetch(d,key)
        if not q:
            q=evaluate(r,nets,a,lib)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(q),4)))
        require(q['parent']==r['digest'] and q['seal']==sha(raw(q['programs'])),'identity')
        report(q,total)
        if total['cost']['n'] in (1,4,16) or total['cost']['n']%64==0:print(i,status(total),flush=True)
    print('totals',status(total),dict(total['cost']),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--controls',nargs='*',choices=('random','greedy','beam'),default=['random','greedy'])
    p.add_argument('--tree',choices=('bk','ks','sk','linear'),default='bk')
    p.add_argument('--fold',choices=('train','selection'),default='selection')
    p.add_argument('--map',action='store_true')
    for k,v in dict(beam=6,take=1,depth=4,lanes=1,lane=0,mix=0.,start=0,end=384).items():
        p.add_argument('--'+k,type=type(v),default=v)
    run(p.parse_args())
