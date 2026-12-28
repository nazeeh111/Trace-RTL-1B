"""Run the released billion-parameter program writers on every junction.

Run in its own interpreter so the expert's frozen compiler imports and
the downstream construction library cannot shadow each other. This code
creates a query from the semantics alone. No classical witness is used.
"""
import sys,json,time,argparse,hashlib,resource,itertools
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXPERT=HERE.parent/'expert'
sys.path.insert(0,str(EXPERT))
from guidance import (build,visits,check,torch,Counter,code as expert)
from policybeam import search,best
from write_audit import verify
from specification import Problem,Graph


LABELS=('0121','012-','210-','120-','0012','0120','0112','0122','0221','02--')


def sha(x):return hashlib.sha256(x).hexdigest()


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def code():return sha(Path(__file__).read_bytes()+expert().encode())


def program(name):
    if name in ('conditional','quantized','disabled','permuted'):
        root=EXPERT/'results'/'sparse2'
        return '@'.join([name,str(root/'base.safetensors'),str(root/'policy.safetensors')])
    return name


def subject(a,b,c):
    allowed=[0]*4
    for t in range(16):
        x=LABELS[a][t&3]
        y=LABELS[b][t>>2]
        active=x if y=='1' else y
        for i,z in enumerate(LABELS[c]):
            if '-' in (x,y) or z==active:allowed[i]|=1<<t
    return Problem((43690,52428,61680,65280),tuple(allowed),65535)


def questions():
    return [(i,j,k) for i in range(10) for j in range(9) for k in range(10)
            if (i==9)==(k==9)]


def lower(p,answer):
    verify(p,answer)
    g=Graph(4)
    g.out=list(answer.emit(g,[2,4,6,8]))
    g=g.prune()
    return dict(gates=answer.gates,roots=answer.roots,
             bits=g.gates[5:],outputs=g.out,score=g.score())


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(1981)
    start=time.process_time()
    clock=time.monotonic()
    model,source=build(program(a.method))
    config=dict(engine=code(),method=a.method,weights=source,labels=LABELS,
                    width=a.width,limit=a.limit,extra=a.extra,block=a.block)
    a.out.mkdir(parents=True,exist_ok=True)
    data=questions()
    counts=Counter()
    for pos in range(0,min(len(data),a.end),a.block):
        path=a.out/(str(pos)+'.json')
        sites=data[pos:pos+a.block]
        items=[(subject(*x),a.limit) for x in sites]
        if path.exists():
            rec=json.loads(path.read_bytes())
            check(raw(rec['config'])==raw(config),'incompatible checkpoint')
            check([tuple(r['label']) for r in rec['rows']]==sites,'order')
        else:
            tick=time.process_time()
            wall=time.monotonic()
            prev=model.stats.copy()
            old=visits(model)
            plans,nodes,stats=search(items,model,a.width,a.extra)
            winners=best(items,plans)
            rows=[]
            for key,(p,_),seq,(win,cost),seen in zip(sites,items,plans,winners,nodes,strict=True):
                proposals=[lower(p,t) for t in seq]
                rows.append(dict(label=key,proposals=proposals,cost=cost,expanded=seen,
                           winner=None if win is None else seq.index(win)))
            rec=dict(config=config,rows=rows,steps=dict(model.stats-prev),
                  stats=dict(stats),experts={str(int(k)):int(v) for k,v in (visits(model)-old).items()},
                  cpu=time.process_time()-tick,wall=time.monotonic()-wall)
            tmp=path.with_suffix('.tmp')
            tmp.write_bytes(raw(rec))
            tmp.replace(path)
        counts.update(n=len(sites),solved=sum(bool(r['proposals']) for r in rec['rows']),
                issued=sum(len(r['proposals']) for r in rec['rows']),cpu=rec['cpu'],
                attributed=sum(rec['experts'].values()))
        print(pos,dict(counts),resource.getrusage(0).ru_maxrss,flush=True)
    print('total',a.method,dict(counts),time.process_time()-start,time.monotonic()-clock)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=('conditional','quantized','permuted','disabled','support','coverage','switch','early','contract'))
    p.add_argument('out',type=Path)
    for k,v in dict(block=96,limit=7,width=4,extra=0,end=738).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
