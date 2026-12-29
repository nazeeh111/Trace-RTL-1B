"""Install the signed-literal writer inside a whole-decoder synthesizer."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'whole'))
from members import solver,torch,cpu,code as policy,stamp,outcome,db_open,fetch,zlib
from whole_word import settings
from adapt_word import Compiler,defaults
sys.path.insert(0,str(HERE))
from states import (Path,sys,sha,raw,require,Graph,eval_all,axes,random,product,Counter,
      defaultdict,time,resource,json,argparse,ROOT,HERE,Catalog,plans,synthetic,
      code as choices)




def code():return sha(Path(__file__).read_bytes()+(choices()+policy()).encode())


def batch(catalogs,solve,limit,invert):
    questions=[list(q.queries(limit,invert)) if solve else [] for q in catalogs]
    ask={q.key:q.compact for row in questions for q in row}
    if not ask:return [dict(queries=0,solutions=0,fresh=0) for q in catalogs]
    require(len(ask)<=512,'query budget')
    ans=solve(ask)
    require(set(ans['out'])==set(ask),'missing responses')
    reports=[]
    for pool,requests in zip(catalogs,questions,strict=True):
        stats=Counter(queries=0,solutions=0,fresh=0,latent=0,expanded=0,solved=0)
        identities=[]
        for q in requests:
            result=ans['out'][q.key]
            stats.update(queries=1,solved=int(bool(result['candidates'])),expanded=result['expanded'])
            for r in result['candidates']:
                fresh=q.install(pool,r,'writer')
                stats.update(solutions=1,fresh=fresh,latent=q.kind!='direct')
                identities.append((q.key,q.kind,sha(raw(r))))
        reports.append(dict(stats,ledger=sha(raw(identities)),batch=sha(raw(ask)),
              response=sha(raw(ans['out'])),decoder_cpu=ans['cpu'],experts=len(ans.get('experts',{}))))
    return reports


def initialize(g,strength=True):
    pool=Catalog(g)
    if strength:pool.strengthen()
    return pool


def rebuild(pool,stats,full=True):
    if full:pool.close()
    stats.update(functions=len(pool.nodes),expressions=sum(len(x) for x in pool.operators.values()),
               test_vectors=pool.mask.bit_length(),outputs=len(pool.outputs))
    return list(plans(pool))


def supports(mod):
    widths=Counter()
    for row in mod['ports'].values():widths[row['direction']]+=len(row['bits'])
    return 2<=widths['input']<=10 and 1<=widths['output']<=32


def emit(top,mod,a,authorize):
    require(supports(mod),'unsupported controls')
    clean,proof=defaults(top,mod)
    graph=Compiler(clean).run()
    t=cpu()
    group=initialize(graph)
    with solver(a) as (m,solve):
        authorize(m)
        note=batch([group],solve,a.questions,a.latent)[0]
    options=rebuild(group,note)
    out=[]
    for g,r in options:
        # Recheck the emitted order using an independently compiled
        # primary DAG in addition to evaluating every output in the pool.
        original=Compiler(clean).run()
        require(eval_all(g)==eval_all(original),'exhaustive comparison failed')
        text=g.verilog(top,clean['ports'],recover=False).encode()
        out.append((text,dict(program=r['program'],candidate=r['candidate'],graph=r['graph'],
            seed_graphs=[graph.score()],stats=dict(note,cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss,
                  normalizations=proof.get('rewrites',0)),choices={k:r[k] for k in
                    ('selected','provenance','price')})))
    return out


def check_relations():
    from latent_nodes import function,recover
    total=0
    for k in ['direct','xor','order','sum','split']:
        for a,b in product(range(2),repeat=2):
            try:ok=function(1,a,b,k)
            except ValueError:continue
            for i,row in enumerate(ok):
                def add(*args):pass
                add.mask=1
                require(bool(row)==(recover(k,i&1,i>>1,add)==(a,b)),'wrong inverse')
                total+=1
    return total


def test(a):
    torch.set_num_threads(1)
    print(code(),check_relations(),'inverse checks',flush=True)
    tick=cpu()
    z=Counter()
    with solver(a) as (header,solve):
        for j in range(a.start,a.end,a.batch):
            blocks=[synthetic(i,4+i%4) for i in range(j,min(a.end,j+a.batch))]
            pools=[initialize(g) for g in blocks]
            stats=batch(pools,solve,a.questions,a.latent)
            for q,g,s in zip(pools,blocks,stats,strict=True):
                y=rebuild(q,s)
                z.update(parents=1,plans=len(y),programs=s.get('solutions',0),terms=s.get('fresh',0),
                          queries=s['queries'],latent=s.get('latent',0))
                for w,v in y:
                    require(eval_all(w)==eval_all(g),'changed result')
                    z.update(active=bool(v['selected'].get('writer',0)),smaller=w.score()[0]<g.score()[0],
                       exact=int(v['price']['complete']),minimum=int(v['price']['optimal']))
            print(j,dict(z),round(cpu()-tick,4),resource.getrusage(0).ru_maxrss,flush=True)
    require(z['parents'] and z['plans']>=z['parents'],'no proposals')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    settings(p)
    p.add_argument('--latent',action=argparse.BooleanOptionalAction,default=True)
    for name,v in dict(start=0,end=12,batch=4).items():p.add_argument('--'+name,type=int,default=v)
    test(p.parse_args())
