"""Isolated signed-literal policy server for bounded two-wire queries.

Requests carry truth tables only. Processing never executes supplied
code or reads paths contained in a request. Weight names are fixed.
An answer is always reinterpreted by another circuit evaluator.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rails'))
from writer import (build,program,visits,check,torch,search,verify,Problem,sha,raw,
               json,resource,time,Counter,argparse,code as engine)


def code():return sha(Path(__file__).read_bytes()+engine().encode())


def evaluate(model,problems,beam,limit,extra):
    start=time.process_time()
    clock=time.monotonic()
    queries=[]
    for k,(x,y,m) in problems.items():
        check(k==sha(raw([x,y,m])) and 2<=len(x)<=12 and 1<=m.bit_length()<=256 and
              0<=min(x)<=max(x)<=m==(1<<m.bit_length())-1,'query')
        queries.append((Problem(tuple(x),tuple(y),m),limit))
    before=visits(model)
    start_stats=model.stats.copy()
    solutions,effort,counts=search(queries,model,beam,extra)
    results={}
    for k,(p,_),n,rows in zip(problems,queries,effort,solutions,strict=True):
        candidates=[]
        for z in rows:
            verify(p,z)
            candidates.append(dict(gates=z.gates,roots=z.roots))
        results[k]=dict(expanded=n,candidates=candidates)
    return dict(out=results,stats=dict(counts),inference=dict(model.stats-start_stats),
             experts={str(int(k)):int(v) for k,v in (visits(model)-before).items()},
             cpu=time.process_time()-start,wall=time.monotonic()-clock,peak=resource.getrusage(0).ru_maxrss)


def serve(a):
    torch.set_num_threads(1)
    torch.manual_seed(419)
    t=time.process_time()
    model,assets=build(program(a.name))
    cfg=dict(engine=code(),policy=a.name,assets=assets,beam=a.beam,limit=a.limit,extra=a.extra)
    print(raw(dict(cfg=cfg,setup=time.process_time()-t)).decode(),flush=True)
    for s in sys.stdin:
        tasks=json.loads(s)
        print(raw(evaluate(model,tasks,a.beam,a.limit,a.extra)).decode(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name',choices=['quantized','conditional','disabled','permuted','contract','support',
                                                    'ordered','wide','early','coverage'])
    p.add_argument('--beam',type=int,default=3)
    p.add_argument('--limit',type=int,default=7)
    p.add_argument('--extra',type=int,default=0)
    serve(p.parse_args())
