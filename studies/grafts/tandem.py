"""Compare two-sided word construction with one-sided controls."""
from inward import (sha,Path,raw,require,cpu,Extended,ask,propose,library,argparse,Counter,
                    code as cells)
from unittest.mock import patch
import commission as trial


def code():return sha(Path(__file__).read_bytes()+cells().encode())


def generate(values,w,lib,brain,a):
    t=cpu()
    ctx=Extended.make(values,w,lib)
    actions=ctx.proposed(brain,a.seed,a.budget)
    targets,queries,contexts=ask(ctx,actions,a.questions,a.inputs,not a.erase)
    note=dict(nominations=actions,requests=list(queries),instances=len(contexts),parents=len(targets),
              preparation=cpu()-t)
    return (targets,lib),contexts,queries,note


def synthesize(w,commands,q,batch,solve,a):
    answer=solve(batch)
    require(set(answer['out'])==set(batch),'requests')
    targets,lib=commands
    choices,summary=propose(targets,q,answer['out'],w,lib,a.tree)
    return choices,dict(shared=summary),answer


def count(v,z,groups):
    y=v['decoder']
    require(sha(raw([v['controls'],v['decisions'],y['out']]))==v['seal'],'request receipt')
    m=v['metrics']
    z.update(n=1,cpu=v['cpu'],graphs=v['graphs'],queries=len(y['out']),proof=v['proof'],
            late=sum(b.get('slack',0)<0 for b in m.values()),mapped=len(m),inference=y['cpu'],
            failures=sum('area' not in b for b in m.values()))
    z.update(v['stats']['shared'])
    def area(t):
        if not t:return
        if not m:return t['score'][0]
        h=m[t['graph']]
        if h.get('slack',-1)>=0:return h['area']
    refs=list(map(area,v['controls'].values()))
    if not all(refs):return
    z['eligible']+=1
    bound=min(refs)
    seeds=[area(t) for name,t in v['decisions'].items() if name.startswith(('original','polish_seed'))]
    for name,q in v['decisions'].items():
        a=area(q)
        g=groups.setdefault(name,Counter())
        if not a:continue
        delta=100*(1-a/bound)
        g.update(valid=1,wins=a<bound,signed=delta,gain=max(0,delta),
                 new=q['note']['retained']>0)
        if all(seeds):
            g.update(pairs=1,both=a<min(seeds),both_delta=100*(1-a/min(seeds)))


def show(z,groups):
    print({k:round(x,4) for k,x in z.items()},flush=True)
    for k,g in groups.items():
        print(k,g['valid'],g['wins'],g['new'],round(g['gain']/z['n'],3),round(g['signed']/max(g['valid'],1),3),
              g['pairs'],g['both'],round(g['both_delta']/max(1,g['pairs']),3),flush=True)


def run(a):
    # Reuse the identical execution, pricing and proof path. Inject
    # the new generator and bind its own source digest to each run.
    with patch.multiple(trial,code=code,seeds=generate,synthesize=synthesize,tally=count,display=show):
        trial.run(a)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('writer')
    for k in ('file','shards','model'):p.add_argument('--'+k,type=Path)
    p.add_argument('--fixed',default='common')
    p.add_argument('--precision',default='int8',choices=['int8'])
    p.add_argument('--only',nargs='+')
    p.add_argument('--flags',default='auto')
    p.add_argument('--motion',default='reverse')
    p.add_argument('--part',default='train',choices=['train','selection','transfer'])
    p.add_argument('--tree',default='bk')
    p.add_argument('--map',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--prior',default='quantized')
    for k,v in dict(start=1472,end=1504,stride=1,budget=6,seed=3159,mode=0,
                 questions=18,inputs=8,beam=3,limit=10,extra=0,cache=96).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--erase',action='store_true')
    run(p.parse_args())

