"""Closed-loop observation on newly generated complete functions.

For each parent a specified policy writes typed gates. Sample additional
prefixes, reversed trajectories and a shared, price-driven beam. Emit the
complete function at each selected state. There are two instruments:
  (1) direct AIG input to the mapper with its original fixed recipe
  (2) the actual Yosys input, the expanded Verilog and full front end.
Both are mapping measurements. They are recorded separately.
"""
from banks import (cpu,sha,raw,time,random,require,resource,Counter,json,argparse,
                   Path,np,restore,read,code as generator)
from processor_shift import (measure,stamp,base,cells,library,code as backend)
from lookahead import (generate,Task,Relation,static,direct,GATES,recover,torch,
                   db_open,zlib,root,branch_obs,code as writer)
from rollout import beam,composition
from experiments import reference
from interventions import outcome
from routes import verilog
from consequence import fetch


def code():return sha(Path(__file__).read_bytes()+(generator()+backend()+writer()).encode())


def arm(r):
    rng=random.Random('experiment.1/'+r['digest'])
    return rng.choice(['steady']*3+['free']*2+['blank'])


def fix(task,w):
    p,b=static(task.rel,task.lib)
    return None,b,p,composition(b,w)


def program(task,w,path):
    if path is None:return fix(task,w)
    return next(direct(task,[path],w))


def complete(row,task,chosen,tree='bk',method='mux'):
    width=row['width']
    graph={}
    cert={}
    u,ys=reference(restore(row),width)
    split=base(width-1,tree)
    policy=cells(split,method,random.Random(270))
    elapsed=0.
    for k,(path,b,p,score) in chosen.items():
        g=b.graph(width,split,policy)
        h=sha(g.binary())
        if h not in graph:
            t=cpu()
            require(u.load(g)==ys,'incorrect semantic lowering')
            elapsed+=cpu()-t
            graph[h]=g
        cert[k]=dict(path=path,graph=h,local=p,seal=sha(raw([b.cols,b.witness])),
                     score=score,actual=g.score())
    return graph,cert,dict(nodes=len(u.nodes),cpu=elapsed)


def collect(row,lib,nets,take):
    # Every slot is selected without consulting mapping results. Include
    # both learned and classical actions to avoid policy-selection bias.
    w=row['width']
    rel=Relation(restore(row),arm(row))
    task=Task(rel,lib)
    rng=random.Random('contrast.1/'+row['digest'])
    proposals=dict(classic=fix(task,w),root=program(task,w,()))
    plans=dict(catalogue=(None,None),**nets)
    stats={}
    for name,(net,mode) in plans.items():
        sel,c=generate(task,w,name,net,mode)
        proposals[name]=sel[0]
        stats[name]=c
    t=cpu()
    pool,c=beam(task,4,6,range(len(GATES)),rng)
    ranked=sorted(pool.values(),key=lambda q:q.price)
    extras=list(direct(task,[q.path for q in ranked],w))
    stats['beam']=dict(states=sum(q[0] for q in c)+1,completed=len(extras),cpu=cpu()-t)
    proposals['beam']=min(extras,key=lambda v:v[3][0])
    traces=[q[0] for q in proposals.values() if q[0]]
    if not any(len(s)>=2 for s in traces):traces.append(rng.choice([s for s in pool if len(s)>=2]))
    path=rng.choice([s for s in traces if len(s)>=2])
    chosen=dict(proposals)
    def add(label,e):
        if len(set(t[1].cols for t in chosen.values()))>=take:return
        if e[0] in [v[0] for v in chosen.values()]:return
        chosen[label]=e
    add('first',program(task,w,path[:1]))
    add('before',program(task,w,path[:-1]))
    # Only legally executable interchanges.
    for key,seq in [('last',path[-1:]),('reverse',path[::-1])]:
        y,_=task.run([seq])
        if y[0,0]>=0:add(key,program(task,w,seq))
    add('deep',program(task,w,path))
    rng.shuffle(extras)
    for j,e in enumerate(extras):add('extra'+str(j),e)
    return task,chosen,stats


def modelparts(a):
    files={'policy':(a.frozen/'val50selfno-feedback','future'),
           'map':(a.frozen/'val50joint','mapping-future')}
    nets={}
    checkpoint={}
    for name,(path,mode) in files.items():
        f=path/'int8.safetensors'
        nets[name]=(recover(f)[0],mode)
        checkpoint[name]=[sha(f.read_bytes()),mode]
    return nets,checkpoint


def settings(book,a,checkpoint):
    return dict(engine=code(),book=sha(raw(book)),policies=checkpoint,take=a.take,
                technology=stamp(),emitted=a.rtl,tree='bk',cell='mux')


def execute(row,lib,nets,a):
    t=cpu()
    wall=time.monotonic()
    task,chosen,stats=collect(row,lib,nets,a.take)
    g,items,witness=complete(row,task,chosen)
    record=dict(source=row['digest'],style=task.rel.style,witness=witness,
                   actions=items,stats=stats,compile=cpu()-t)
    s=cpu()
    record.update(proxy=outcome(g),proxy_cpu=cpu()-s)
    if a.rtl:
        res={}
        s=cpu()
        for h,q in g.items():
            src=verilog(q)
            result=measure(src,'top')
            res[h]=dict(rtl=sha(src),metrics=result)
        record.update(emitted=res,rtl_cpu=cpu()-s)
    return dict(record,cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)


def main(a):
    torch.set_num_threads(1)
    book=read(a.parents)
    nets,checkpoint=modelparts(a)
    cfg=settings(book,a,checkpoint)
    print(sha(raw(cfg)),flush=True)
    d=db_open(a.out,cfg)
    lib=library()
    count=Counter()
    for idx,row in enumerate(book['parts']['train'][:a.end]):
        if idx<a.start or idx%a.lanes!=a.lane:continue
        key=row['digest'],'train',idx
        v=fetch(d,key)
        if not v:
            v=execute(row,lib,nets,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        rows=[v['emitted'][h]['metrics'] if a.rtl else z for h,z in v['proxy'].items()]
        good=[q for q in rows if q.get('area') and q['slack']>=0]
        count.update(n=1,maps=len(rows),failed=sum('area' not in q for q in rows),
                met=len(good),time=v['cpu'],compile=v['compile'],rtl=v.get('rtl_cpu',0))
        if count['n']<=3 or count['n']%8==0:print(idx,dict(count),flush=True)
    print(dict(count),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','frozen','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=768,lane=0,lanes=1,take=8).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--rtl',action='store_true')
    main(p.parse_args())
