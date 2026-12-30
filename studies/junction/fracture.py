"""Ask a frozen sparse policy for simultaneous replacements to a generated ALU."""
from refactor import (sha,raw,require,gen,bind,Path,sys,STUDY,Counter,cpu,torch,
          np,gates,boot,read,restore,build,argparse,resource,Author,Policy,digest,
          fixed,certify,oracle,outcome,stamp,Witness,questions,replay)
from operators import fixture,Graph,Control
from lessons_join import variation
from types import SimpleNamespace
from collections import defaultdict
import zlib,sqlite3,json
sys.path.insert(0,str(STUDY/'transfer'))
from continuation import experiment,solver,identity


def settings(root,mode):
    variant={'unchanged':'','teacher':'sft87','counter':'cex87','implementation':'imp87',
            'shuffle':'scr87'}.get(mode,'full87')
    method='cut4' if mode in ('cut','independent') else 'network'
    influence=0 if mode in ('independent','graph') else 16
    active=variant and influence
    spec=experiment(index=root/'outcomes'/variant/'index.json' if active else None,
          graph=[root/'forest/crit85'/f'joint-{s}.int8.safetensors' for s in
                  [5131,6901,9539]] if method=='network' else [],
          config=dict(method=method,width=64,root=influence))
    base=SimpleNamespace(writer='current',file=STUDY/'liveness/results/v3',
         shards=root/'liveness/common56/policy',beam=3,limit=10,extra=0,cache=96,precision='int8')
    return base,spec


def opportunities(ops,moves,width,writer,budget,which='carry'):
    goals=moves.demands(ops,which)
    offers,_=writer.decode(goals,width,True)
    if not offers:return
    x=offers[0][0]
    instance,meta=bind(goals,x)
    witness=Witness(goals,instance.rule,meta['assign'])
    require(witness.cell==instance,'changed seed')
    tasks=list(questions(witness,budget))
    return witness,tasks


def collect(source,index,w,a):
    if index<0:return (*fixture(w),w,'fixture')
    row=source['parts']['train'][index]
    return (*variation(row),row['width'],row['digest'])


def variant(ops,moves,width,cell):
    block,shape=gates(cell,'bk',width)
    return build(ops,moves,block,shape,width,fixed(width,width.bit_length()//2),'carry')


def investigate(opportunity,ops,moves,w,solve,a):
    base,qs=opportunity
    t=cpu()
    batch={q.id:q.request for q in qs}
    require(len(batch)==len(qs) and batch,'empty or duplicate query')
    print('requests',len(batch),Counter(len(x.rule.inputs) for x in qs),
          Counter(x.rule.mask.bit_length() for x in qs),flush=True)
    response=solve(batch)
    print('answers',response['cpu'],response['stats'],len(response.get('experts',{})),flush=True)
    stats=Counter(answers=0,novel=0,queries=len(qs),coupled=sum(not q.rule.cartesian() for q in qs))
    texts={}
    store={}
    def add(cell,trace):
        g=variant(ops,moves,w,cell)
        h=sha(g.binary())
        store[h]=g
        texts.setdefault(h,dict(trace=trace,cell=cell.rule.state(),raw=g.score()))
        return h
    origin=add(base.cell,None)
    for q in qs:
        solutions=replay(base,q,response['out'][q.id])
        for cell,desc in solutions:
            stats.update(answers=1,cheaper=int(cell.rule.cost<base.cell.rule.cost))
            add(cell,desc)
    stats.update(novel=len(texts)-1)
    chosen=sorted((h for h in texts if h!=origin),key=lambda h:(texts[h]['raw'],h))[:a.limit]
    ref=oracle(ops,moves,w)
    for g in store.values():certify(ref,g)
    prices=outcome({h:store[h] for h in [origin,*chosen]}) if a.map else {}
    best=sorted((p['area'],p['slack'],h==origin) for h,p in prices.items() if p.get('slack',-1)>=0.)
    print(dict(stats),texts[origin]['raw'],[texts[h]['raw'] for h in chosen],
          prices.get(origin,{}).get('area'),best[:2],cpu()-t,flush=True)
    return dict(origin=origin,records=texts,prices=prices,batch=batch,inference=response,cpu=cpu()-t,
                tasks=[dict(key=q.id,pair=q.pair,basis=q.basis) for q in qs],stats=dict(stats))


def run(a):
    boot()
    t=cpu()
    args,spec=settings(a.root,a.mode)
    net=Author(a.root/a.writer,Policy(width=64,limit=1))
    data=read(a.root/'microcode/banks52.json.gz')
    output=dict(policy=identity(spec),teacher=net.identity,mode=a.mode,technology=stamp(),
             tasks={},procedures={f:digest(Path(__file__).with_name(f)) for f in
                    ['fracture.py','refactor.py','lessons_join.py','operators.py','intersections.py']})
    with solver(args,spec) as (header,solve):
        print('sparse loaded',identity(spec),cpu()-t,header['setup'],flush=True)
        for i in a.only:
            ops,moves,w,identifier=collect(data,i,a.width,a)
            z=opportunities(ops,moves,w,net,a.budget)
            print(i,identifier,w,cpu()-t,flush=True)
            if not z:
                output['tasks'][identifier]={'failed':'no generated cell'}
                continue
            output['tasks'][identifier]=investigate(z,ops,moves,w,solve,a)
    output['total']=cpu()-t
    a.output.write_bytes(raw(output)+b'\n')
    print('complete',digest(a.output),cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','output'):p.add_argument(k,type=Path)
    p.add_argument('--writer',default='foundry/fit91A/final.int8.safetensors')
    p.add_argument('--mode',default='full')
    p.add_argument('--only',type=int,nargs='+',default=[-1])
    p.add_argument('--map',action='store_true')
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--budget',type=int,default=24)
    p.add_argument('--limit',type=int,default=3)
    run(p.parse_args())
