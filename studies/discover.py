"""Use the frozen operand Transformer to propose new internal supply paths.

One query can instantiate Boolean programs across an entire repeated bus.
Never overwrite the original roots. The downstream extractor can use an
added definition only via a separately proved equivalent literal. The final
product still needs independent whole-module verification.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import time
import collections
import math
import resource

PANEL=Path(__file__).resolve().parents[1]/'forge'/'evaluation'
sys.path.insert(0,str(PANEL))
from models import Models
from proof import cpu
from lock import verify
from graph import Graph
from windows import Enumerate
from search import solve
from bounded import interruptible
import torch


def check(ok,why):
    if not ok:raise ValueError(why)


def sha(data):return hashlib.sha256(data).hexdigest()


def policy(name):
    if name=='skip':return None
    config=verify()['recipe']['plans'][name][0]
    check(name in ('trace','int8','off','shuffle','fixed','compact'),'policy')
    decoder=Models().net(config['pair'],'pair',config.get('int8',False),config.get('ablation',''))
    return ('contract',1,decoder)


def canonical(src):
    g=Graph(src.n)
    table=list(range(0,2*(src.n+1),2))
    def lit(x):return table[x//2]^(x&1)
    for a,b in src.gates[src.n+1:]:
        table.append(g.AND(lit(a),lit(b)))
    g.out=list(map(lit,src.out))
    result=g.prune()
    result.hash={tuple(sorted(z)):2*i for i,z in enumerate(result.gates) if z}
    return result


def implant(g,patch,solution,view):
    """Rebuild observable values with jointly substituted intermediate bits."""
    answer=solution.verify(patch.problem)
    signals=dict(zip(patch.roots,answer.emit(g,patch.divisors),strict=True))
    def lit(x):return signals.get(x>>1,x&~1)^(x&1)
    boundary=[]
    for i in sorted(patch.tail):
        if i not in signals:
            lhs,rhs=g.gates[i]
            signals[i]=g.AND(lit(lhs),lit(rhs))
        if i in view.sinks or not view.used[i]<=patch.tail:
            boundary.append((i,signals[i]))
    check(boundary,'unobserved patch')
    return boundary


def expand(src,model,*,queries=96,width=8,alternatives=4,cap=6000,depth=3):
    check(1<=queries<=1024 and 1<=width<=32 and 1<=alternatives<=32 and
          1<=cap<=40000 and 0<=depth<=6,'search bounds')
    g=canonical(src)
    check(len(g.gates)<=20000,'discovery size')
    original=list(g.out)
    m=len(g.gates)
    stats=collections.Counter(original=m-1-g.n)
    if model is None:return g,dict(stats),[]
    view=Enumerate(g)
    jobs=view.proposals(queries,depth=depth,cap=8)
    requests=[(p,min(7,max(q.cost for q in group)+1)) for p,group in jobs]
    child=model[2]
    before=child.visits.copy() if hasattr(child,'visits') else None
    results,visits=solve(requests,model,beam=width,limit=7)
    stats.update(queries=len(jobs),expanded=sum(visits),solved=sum(map(bool,results)),
                 occurrences=sum(len(v) for _,v in jobs))
    if before is not None:
        traffic=child.visits-before
        total=sum(traffic.values())
        stats.update(states=total,experts=len(traffic),
                    effective=math.exp(-sum(x/total*math.log(x/total) for x in traffic.values())) if total else 0.)
    limits=set()
    plans=[]
    # Interleave solutions by rank. A large repeated subproblem can
    # otherwise consume the entire supply budget with its least useful beams.
    for rank in range(alternatives):
        for (problem,group),solutions in zip(jobs,results,strict=True):
            if rank>=len(solutions):continue
            solution=solutions[rank]
            for patch in group:
                start=len(g.gates)
                if start-m>=cap:break
                signature=(patch.roots,patch.divisors,solution.gates,solution.roots)
                if signature in limits:continue
                limits.add(signature)
                changed=implant(g,patch,solution,view)
                stats.update(instances=1,observable=len(changed),coupled=int(patch.nonlocal_change(solution)))
                if len(g.gates)>start:
                    plans.append(dict(begin=start,end=len(g.gates),rank=rank,inputs=patch.divisors,
                                      roots=patch.roots,boundary=changed))
    check(g.out==original,'source altered')
    stats.update(programs=len(plans),added=len(g.gates)-m)
    return g,dict(stats),plans


def protocol(src,output,name,*,queries=96,width=8,alternatives=4,cap=6000,depth=3):
    t=cpu()
    w=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(643)
    raw=src.read_bytes()
    check(0<len(raw)<=4_000_000,'too large')
    head=raw.split(b'\n',1)[0].split()
    check(len(head)==6 and head[0]==b'aig' and 0<int(head[1])<=20000 and
          int(head[3])==0 and 0<int(head[4])<=65536,'not a bounded combinational input')
    graph=Graph.load(raw,int(head[2]),int(head[4]))
    output.mkdir(parents=True,exist_ok=False)
    model=policy(name)
    ready=cpu()
    g,stats,plans=expand(graph,model,queries=queries,width=width,alternatives=alternatives,cap=cap,depth=depth)
    encoded=g.binary()
    record=dict(source=sha(raw),result=sha(encoded),mode=name,creation=stats,queries=queries,
                width=width,alternatives=alternatives,cap=cap,depth=depth,setup=ready-t,
                cpu=cpu()-t,wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss,
                gpu_seconds=0,proof_required=True)
    (output/'suppliers.aig').write_bytes(encoded)
    (output/'patches.json').write_text(json.dumps(plans)+'\n')
    (output/'stats.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('name',choices=('skip','trace','int8','off','shuffle','compact','fixed'))
    for key,value in dict(queries=96,width=8,alternatives=4,cap=6000,depth=3).items():
        p.add_argument('--'+key,type=int,default=value)
    args=vars(p.parse_args())
    print(json.dumps(interruptible(lambda:protocol(**args),cpu,cpu()+150.)))
