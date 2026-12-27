"""Create circuits from scratch before mapping any candidate on the same parent.

The blind transfer partition additionally requires a frozen plan. The
diagnostic selection partition and transfer partition are disjoint.
"""
from generate import (proxy,predict,energy,build,view,code as decoder,raw,sha,require,ints,
                      inflate,np,Path)
from potential import restore as energy_model,code as energy_code,torch
from negotiation import restore as policy_model,Batch,code as policy_code,read
from fabric import load,config
from interventions import (outcome,db_open,cpu,stamp,validate,edits,code as evaluator)
from future import decisions,force
from collections import Counter
import argparse,json,zlib,time,resource,sys,re,os


METHODS={
    'tree':dict(passes=1),
    'reprice':dict(passes=5),
    'greedy':dict(passes=5,steps=12,macro=False,pairs=False),
    'repeated':dict(passes=5,steps=12,pairs=False),
    'pair':dict(passes=5,steps=12,macro=False),
    'joint':dict(passes=5,steps=12),
}
BASE=('dp','discounted','shortest','local','lookahead','mip')


def code():
    return sha(Path(__file__).read_bytes()+(Path(__file__).parent/'linear.py').read_bytes()+
           (decoder()+energy_code()+policy_code()+evaluator()).encode())


def models(specs):
    identity={}
    pool={}
    for entry in specs:
        key,path=entry.split('=',1)
        require(re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,31}',key) and key not in BASE
                and key not in pool and key not in ('fixed','source'),'identifier')
        path=Path(path)
        row,_=read(path)
        if row['kind']=='conditional-equations':
            net,meta=energy_model(path)
        else:net,meta=policy_model(path)
        pool[key]=(row['kind'],net)
        identity[key]=dict(sha256=sha(path.read_bytes()),metadata=meta)
    return pool,identity


def policy(net,r):
    b=Batch([r])
    with torch.no_grad():
        z=net(b)[-1][0]
        require(bool(torch.isfinite(z).all()),'numerics')
        return b.decision(z)


def classical(r,enabled):
    f=inflate(r)
    costs={}
    if any(k in enabled for k in ('local','lookahead','mip')):
        tick=cpu()
        info,trace,_=f.explore(r['dp'],steps=12,limit=24000)
        local=trace[-1]
        base=cpu()-tick
    for key in enabled:
        tick=cpu()
        if key in ('dp','discounted','shortest'):
            yield key,r[key],dict(cpu=cpu()-tick,calls=1)
        elif key=='local':yield key,local,dict(cpu=base,calls=int(info[-1,2]))
        elif key=='lookahead':
            trials,log=decisions(f,local)
            j=log['selected'].get('all')
            plan=local if j is None or trials[j,6]>=log['base'] else force(local,trials[j])[1]
            yield key,plan,dict(cpu=base+cpu()-tick,
                   calls=int(info[-1,2])+log['first']+log.get('second',0))
        elif key=='mip':
            from linear import optimum
            solution,record=optimum(f,local)
            yield key,solution if solution is not None else local,dict(cpu=base+cpu()-tick,certificate=record)
        else:raise ValueError('method')


def propose(row,network,a):
    start=cpu()
    c=config(row)
    r=view(c)
    f=inflate(r)
    stamp=c.signature()
    prepared=cpu()-start
    proposals={}
    graphs={row['hash']:c.g}
    def submit(name,p,receipt):
        tick=cpu()
        g,info=c.realize(f.plan(p))
        graphs[info['digest']]=g
        info['edits']=[[int(i),int(p[i])] for i in np.flatnonzero(p!=r['dp'])]
        require(name not in proposals,'duplicate receipt')
        proposals[name]=dict(info=info,trace=receipt,
                   proposal=prepared+receipt['cpu']+cpu()-tick)
    for key,plan,report in classical(r,a.baselines):submit(key,plan,report)
    for key,(kind,net) in (dict(fixed=('proxy',None))|network).items():
        tick=cpu()
        if kind=='residual-code':
            chosen=policy(net,r)
            submit(key,chosen,dict(cpu=cpu()-tick,calls=1))
            continue
        factors=predict(net,r) if net else proxy(r)
        predict_cost=cpu()-tick
        for method in a.strategies:
            tick=cpu()
            plans,trace=build(r,factors,**METHODS[method],limit=a.budget,breadth=a.width)
            trace.update(cpu=cpu()-tick+predict_cost,inference=predict_cost,
                         trace=sha(plans.tobytes()))
            submit(key+'.'+method,plans[-1],trace)
    return dict(parent=row['digest'],chart=stamp,prepare=prepared,proposals=proposals,
                source=row['hash'],stats=c.stats,cpu=cpu()-start),graphs


def replay(row,item):
    c=config(row)
    r=view(c)
    f=inflate(r)
    pool={row['hash']:c.g}
    require(item['parent']==row['digest'] and item['source']==row['hash'] and
            item['chart']==c.signature(),'wrong chart')
    for name,z in item['proposals'].items():
        g,report=c.realize(f.plan(edits(r,z['info'])))
        require(report=={k:v for k,v in z['info'].items() if k!='edits'},'changed circuit')
        pool[report['digest']]=g
    return pool


def protocol(a,book,weights):
    return dict(protocol=code(),manifest=sha(raw(book)),part=a.part,limit=a.limit,weights=weights,
        strategies=a.strategies,baselines=a.baselines,budget=a.budget,width=a.width,toolchain=stamp())


def generate(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    nets,weights=models(a.model)
    cfg=protocol(a,book,weights)
    if a.plan:
        if a.write_plan:
            with a.plan.open('xb') as f:f.write(raw(cfg))
            print('plan',sha(raw(cfg)))
            return
        require(raw(cfg)==a.plan.read_bytes(),'not the registered run')
    require(a.part=='selection' or a.plan,'transfer requires preregistration')
    require(not a.write_plan,'missing plan filename')
    db=db_open(a.out,cfg)
    counts=Counter()
    print('protocol',sha(raw(cfg)),a.part,list(nets))
    for j,row in enumerate(book['parts'][a.part][:a.limit]):
        if j%a.lanes!=a.lane:continue
        name=row['digest']
        prev=db.execute('select item from attempts where parent=? and fold=? and idx=?',
                        (name,a.part,j)).fetchone()
        if prev:
            item=json.loads(zlib.decompress(prev[0]))
            require(item['parent']==name,'parent mismatch')
            if a.audit and 'failure' not in item:replay(row,item)
        else:
            require(not a.audit,'incomplete')
            start=time.monotonic()
            tick=cpu()
            try:
                item,graphs=propose(row,nets,a)
            except ValueError as e:
                if str(e) not in ('production cap','predicate cap','decision node cap','operation cap',
                                  'no partition'):raise
                item=dict(parent=name,failure=str(e),cpu=cpu()-tick)
            else:
                item['wiring']=sha(raw({k:r['info'] for k,r in item['proposals'].items()}))
                t=cpu()
                # All programs on the circuit are committed in memory
                # before any implementation result is returned.
                item['metrics']=outcome(graphs)
                item['measure_cpu']=cpu()-t
            item['wall']=time.monotonic()-start
            with db:db.execute('insert into attempts values(?,?,?,?)',(name,a.part,j,zlib.compress(raw(item))))
        metrics=item.get('metrics',{})
        counts.update(n=1,programs=len(item.get('proposals',{})),distinct=len(metrics),
                      fail=int('failure' in item),cpu=item['cpu'],mapping=item.get('measure_cpu',0.),
                      errors=sum('error' in v for v in metrics.values()))
        if counts['n']<=2 or counts['n']%10==0:print(j,dict(counts),flush=True)
    print('done',dict(counts),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--strategies',nargs='+',choices=list(METHODS),default=['tree','reprice','joint'])
    p.add_argument('--baselines',nargs='*',choices=BASE,default=list(BASE[:-1]))
    p.add_argument('--part',choices=['selection','transfer'],default='selection')
    p.add_argument('--plan',type=Path)
    p.add_argument('--write-plan',action='store_true')
    p.add_argument('--audit',action='store_true')
    for k,v in dict(lane=0,lanes=1,budget=4096,width=8,limit=138).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.lane<a.lanes and a.limit>=1 and 1<=a.budget<=1000000 and 0<=a.width<=128,'bounds')
    generate(a)

