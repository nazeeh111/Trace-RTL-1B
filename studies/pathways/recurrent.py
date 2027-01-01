"""Unroll INT8 sparse writers without access to teacher programs or outcomes.

This uses the previously exposed 384-function diagnosis, never the
processor test files. The old beam pool is used only to read the task
relation. The policy and rank controls see no labels. One evaluation
records first nominations, up to three submissions and unserved tasks.
"""
import commute,bench,policybeam
from commute import (BASE,Problem,Counter,defaultdict,check,raw,sha,cpu,Path,json,argparse,
        build,decoder,freeze,accelerated,torch,file_sha)
from bench import (program,validate,price_model,create,commit,read,tools,task,solution,
        prices,open_source,landscape,resource)
import rivals,nominate
from contextlib import closing


def code():return sha(Path(__file__).read_bytes()+(commute.code()+bench.code()).encode())


def simulate(requests,writer,mode,width,scope,extra,audit=False):
    begin=cpu()
    if mode=='serial':
        check(scope=='minimum','serial supports')
        with accelerated():
            solutions,work,tally=policybeam.search(requests,writer,width,extra)
        tally['frontiers']=sum(work)
        tally['programs']=sum(map(len,solutions))
    else:solutions,work,tally=build(requests,writer,width,mode,scope,extra,audit)
    check(len(solutions)==len(work)==len(requests) and
          sum(work)==tally['frontiers'] and tally['queries']==len(requests),'search charges')
    tally['cpu']=cpu()-begin
    return solutions,work,tally


def order(requests,pool,critic,strategy,copies=4):
    if strategy=='policy' or not any(pool):return [z[:3] for z in pool]
    if strategy=='cut4':return rivals.order(requests,pool,pool,4,copies,3)
    check(strategy=='network' and critic is not None,'missing ranker')
    return nominate.order(requests,pool,pool,'network',critic,copies,3)


def generate(items,actor,critic,a):
    tasks=[(task(q['profile'])[1],10) for q in items]
    rows=[dict(key=sha(raw(item['profile'][:2])),choices={}) for item in items]
    graphs={}
    stats={}
    computation=[]
    for mode in a.modes:
        scope='minimum' if mode=='serial' else a.scope
        pool,work,tally=simulate(tasks,actor,mode,a.width,scope,a.extra,a.audit)
        computation.append(dict(mode=mode,work=work,stats=tally,
                  digest=sha(raw([[[w.gates,w.roots] for w in s] for s in pool]))))
        for rank in a.rank:
            key=mode+'_'+rank
            t=cpu()
            orders=order(tasks,pool,critic,rank)
            seconds=cpu()-t
            stats[key]=dict(tally,charged=tally['cpu']+seconds,rank_cpu=seconds,submitted=sum(map(len,orders)))
            for row,(p,_),answers in zip(rows,tasks,orders,strict=True):
                check(len(answers)==len(set(answers))<=3,'submission count')
                offers=[]
                for w in answers:
                    receipt,g=program(p,w)
                    if g:graphs[receipt['graph']]=g
                    offers.append(receipt)
                row['choices'][key]=offers
    exposed=cpu()
    metrics=prices(graphs,48)
    return dict(rows=rows,counts=stats,metrics=metrics,search=computation,implementation_cpu=cpu()-exposed)


def run(a):
    freeze()
    start=cpu()
    data,h=open_source(a.root/'forest/pool85.sqlite')
    check(h['code']==landscape.code() and h['settings']==dict(
      seed=6703,slots=128,start=1024,step=8,steps=10,stop=1216,take=16,width=64),'challenge archive')
    check(1<=a.groups<=24 and 1<=a.width<=24 and 0<=a.extra<=2 and
        len(set(a.modes))==len(a.modes) and len(set(a.rank))==len(a.rank),'budget')
    writer=decoder(a.parts,a.writer,v4=a.root/'outcomes/full87',update=a.update,
             expected=a.index,capacity=a.capacity,scale=a.scale,shift=a.shift)
    critic=price_model(a.root)
    arms={q+'_'+k for q in a.modes for k in a.rank}
    config=dict(engine=code(),source=h,arm=a.writer,writer=writer.model.metadata,
            rank=a.rank,models=critic.refs,hardware=tools(),development=True,
            modes=a.modes,scope=a.scope,width=a.width,extra=a.extra,groups=a.groups,
            audit=a.audit,capacity=a.capacity)
    print('config',sha(raw(config)),cpu()-start,resource.getrusage(0).ru_maxrss,flush=True)
    summary=defaultdict(Counter)
    with closing(data),closing(create(a.output,config)) as target:
        for i in range(1024,1024+8*a.groups,8):
            items=read(data,i)['rows']
            batch=read(target,i)
            if batch is None:
                batch=generate(items,writer,critic,a)
                validate(batch,items,arms)
                commit(target,i,batch)
            for key,values in validate(batch,items,arms).items():summary[key].update(values)
            print(i,len(batch['metrics']),{k:(v['answered'],round(v['best'],3),round(v['cpu'],3))
                  for k,v in summary.items()},[(q['mode'],q['stats'].get('commutations',0),
                     q['stats']['frontiers']) for q in batch['search']],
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
    ap.add_argument('--scope',choices=['minimum','all','both'],default='all')
    ap.add_argument('--modes',nargs='+',choices=['serial','mass','max'],default=['mass'])
    ap.add_argument('--rank',nargs='+',choices=['policy','network','cut4'],default=['policy','network','cut4'])
    ap.add_argument('--audit',action='store_true')
    for key,d in dict(width=6,extra=2,groups=24,capacity=128).items():
        ap.add_argument('--'+key,type=int,default=d)
    run(ap.parse_args())
