"""Budgeted tests of intervening at the first divergent gate.

Generate all proposals for a block before dispatching any implementation.
The cut-cover and neural price treatments share the same exact pool.
For every nomination, save whether a forced gate survived, and record
the complete verified graph identity after four-copy instantiation.
"""
from recurrent import (sha,raw,check,cpu,resource,Counter,defaultdict,json,Path,
    BASE,freeze,decoder,landscape,open_source,price_model,create,read,commit,order,
    task,program,tools,validate,prices,argparse,closing)
from fork_search import solve,Plan,METHODS
from dataclasses import asdict
import fork_search


def code():return sha(Path(__file__).read_bytes()+fork_search.code().encode())


def generate(items,actor,parent,critic,config,a):
    tasks=[(task(q['profile'])[1],10) for q in items]
    rows=[dict(key=sha(raw(item['profile'][:2])),choices={},generated={}) for item in items]
    graphs={}
    stats={}
    attribution={}
    for mode in a.modes:
        pool,book,tally=solve(tasks,actor,mode,config,parent)
        attribution[mode]=book
        for rank in a.rank:
            key=mode+'_'+rank
            t=cpu()
            orders=order(tasks,pool,critic,rank)
            seconds=cpu()-t
            stats[key]=dict(tally,charged=tally['cpu']+seconds,rank_cpu=seconds,
                            submitted=sum(map(len,orders)))
            for row,(p,_),answers,origin,solutions in zip(rows,tasks,orders,book,pool,strict=True):
                check(len(answers)==len(set(answers))<=3,'submission count')
                offers=[]
                flags=[]
                for w in answers:
                    entry,g=program(p,w)
                    if g:graphs[entry['graph']]=g
                    offers.append(entry)
                    flags.append(int(solutions.index(w)>=origin['initial']))
                row['choices'][key]=offers
                row['generated'][key]=flags
    t=cpu()
    metrics=prices(graphs,48)
    return dict(rows=rows,counts=stats,metrics=metrics,provenance=attribution,implementation_cpu=cpu()-t)


def evaluate(batch,items,keys):
    result=validate(batch,items,keys)
    for row in batch['rows']:
        for key in keys:
            items=row['choices'][key]
            flags=row['generated'][key]
            check(len(flags)==len(items) and all(v in (0,1) for v in flags),'provenance')
            result[key]['new']+=sum(flags)
            if not items:continue
            values=[batch['metrics'][t['graph']][:2] if t['graph'] else [0.,2.] for t in items]
            met=[(area,j) for j,(area,slack) in enumerate(values) if slack>=0]
            if not met:continue
            best=min(met)[1]
            result[key].update(new_first=flags[0],new_best=flags[best])
    return result


def run(a):
    freeze()
    start=cpu()
    src,h=open_source(a.root/'forest/pool85.sqlite')
    check(h['code']==landscape.code() and h['settings']==dict(
      seed=6703,slots=128,start=1024,step=8,steps=10,stop=1216,take=16,width=64),'challenge archive')
    check(1<=a.groups<=24 and len(set(a.modes))==len(a.modes) and
          len(set(a.rank))==len(a.rank),'budget')
    settings=Plan(width=a.width,chunk=a.chunk,schedule=tuple(a.depth),novel=not a.allow_repeat)
    settings.validate()
    actor=parent=None
    if set(a.modes)-{'structural','uniform'}:
        actor=decoder(a.parts,a.writer,v4=a.root/'outcomes/full87',update=a.update,
                 expected=a.index,capacity=a.capacity,scale=a.scale,shift=a.shift)
    if set(a.modes)&{'ratio','delta'}:
        check(actor is not None and a.writer=='v5','difference requires a new writer')
        parent=decoder(a.parts,'v4',v4=a.root/'outcomes/full87',capacity=a.capacity)
    critic=price_model(a.root)
    arms={q+'_'+k for q in a.modes for k in a.rank}
    session=dict(engine=code(),source=h,arm=a.writer if actor else None,
        writer=actor.model.metadata if actor else None,reference=parent.model.metadata if parent else None,
        rank=a.rank,models=critic.refs,hardware=tools(),development=True,modes=a.modes,
        config=asdict(settings),groups=a.groups,capacity=a.capacity)
    print('config',sha(raw(session)),cpu()-start,resource.getrusage(0).ru_maxrss,flush=True)
    summary=defaultdict(Counter)
    with closing(src),closing(create(a.output,session)) as target:
        for i in range(1024,1024+8*a.groups,8):
            items=read(src,i)['rows']
            batch=read(target,i)
            if batch is None:
                batch=generate(items,actor,parent,critic,settings,a)
                evaluate(batch,items,arms)
                commit(target,i,batch)
            for key,values in evaluate(batch,items,arms).items():summary[key].update(values)
            print(i,len(batch['metrics']),{k:(v['answered'],round(v['best'],3),
                    v['new_best'],round(v['cpu'],3)) for k,v in summary.items()},
                  round(cpu()-start,4),resource.getrusage(0).ru_maxrss,flush=True)
    for name,v in summary.items():print(name,dict(v),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):ap.add_argument(key,type=Path)
    ap.add_argument('--parts',type=Path,default=BASE/'policy')
    ap.add_argument('--writer',choices=['off','permuted','v3','v4','v5'],required=True)
    ap.add_argument('--update',type=Path)
    ap.add_argument('--index')
    ap.add_argument('--shift',action='store_true')
    ap.add_argument('--scale',type=float,default=1.)
    ap.add_argument('--allow-repeat',action='store_true')
    ap.add_argument('--modes',nargs='+',choices=METHODS,default=['posterior'])
    ap.add_argument('--rank',nargs='+',choices=['network','cut4'],default=['network','cut4'])
    ap.add_argument('--depth',nargs='+',type=int,default=list(Plan().schedule))
    for key,d in dict(width=64,chunk=8,groups=24,capacity=96).items():
        ap.add_argument('--'+key,type=int,default=d)
    run(ap.parse_args())
