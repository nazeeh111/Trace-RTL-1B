"""Give the analytical mapper an additional independent construction search.

The primary and alternate passes see different pin orders and input
phases. Undo that transform exactly, verify every resulting program over
the original domain, then use one common price predictor on the union.
Both passes are charged. The number of physical submissions is fixed by
the same unmodified primary search, including its misses.
"""
from programs import (Config,compact,Problem,Settings,empty,search,check,sha,raw,torch,json,cpu,
        file_sha,Counter,freeze,expanded,task,solution,argparse,Path,order,definition,code as primary)
from rivals import order as cover,code as analytical
from terminals import Solution
from dataclasses import dataclass,asdict
import random


def code():return sha(Path(__file__).read_bytes()+(primary()+analytical()).encode())


@dataclass(frozen=True)
class Budget:
    width:int=64
    additional:int=24
    slots:int=128
    top:int=0
    rank:str='cut4'
    transform:str='reflect'

    def check(self):
        check(1<=self.width<=64 and 0<=self.additional<=64 and 1<=self.slots<=512 and
              0<=self.top<=3 and self.transform in ('reflect','reverse','shuffle','dual') and
              self.rank in ('cut3','cut4','network','weighted','aig','gates'),'budget')


def change(p,variant):
    n=len(p.inputs)
    mask=p.mask
    pins=list(range(n))
    if variant=='shuffle':
        random.Random(248321).shuffle(pins)
    else:pins.reverse()
    phase=[int(variant!='reverse' and i%2==1) for i in range(n)]
    trans=[2*i+v for i,v in zip(pins,phase,strict=True)]
    xs=tuple((mask if t&1 else 0)^p.inputs[t>>1] for t in trans)
    # Canonical complement of both outputs optionally exchanges their
    # roles. The output vector is always interpreted jointly.
    mapping=[3,1,2,0] if variant=='dual' else [0,1,2,3]
    q=Problem(xs,tuple(p.allowed[i] for i in mapping),mask)
    def unframe(z):
        gates=[]
        where=trans.copy()
        for i,j,k in z.gates:
            a,b=where[i],where[j]
            if a>b:
                a,b=b,a
                if k<4:k=(k&1)*2+(k>>1)
            inv=(a^b)&1 if k==4 else 0
            op=4 if k==4 else k^(a&1)^((b&1)<<1)
            where.append(2*len(where)+inv)
            gates.append((a>>1,b>>1,op))
        out=tuple(where[s>>1]^(s&1) if s>=0 else s for s in z.roots)
        if variant=='dual':out=out[1]^1,out[0]^1
        return Solution(tuple(gates),out).verify(p)
    return q,unframe


def solve(requests,budget,critic=None,copies=4):
    budget.check()
    check(1<=len(requests)<=512 and (critic is not None)==(budget.rank=='network') and
          copies in (1,4),'duel input')
    part=[(compact(p),l) for p,l in requests]
    def settings(n):return Settings(n,0,0,0,0,(0,1))
    pools,incumbents,work,stats=search(part,settings(budget.width),None,empty(),budget.slots)
    stats=Counter(stats)
    if budget.additional:
        mapset=[change(p,budget.transform) for p,l in part]
        shadow=[(q,l) for (q,f),(p,l) in zip(mapset,part,strict=True)]
        extra,_,steps,info=search(shadow,settings(budget.additional),None,empty(),budget.slots)
        for j,(q,back) in enumerate(mapset):
            options=[back(z).verify(requests[j][0]) for z in extra[j]]
            joined=list(dict.fromkeys(pools[j]+options))
            stats.update(additions=len(joined)-len(pools[j]),
                       conditional_miss=int(bool(joined) and not pools[j]))
            # This diagnostic is conditional on primary solvability.
            # No extra slot, even when the alternate solver succeeds.
            if pools[j]:pools[j]=joined
            work[j]+=steps[j]
        for k in ('calls','expanded','scored','terminal','truncated'):stats[k]+=info[k]
    if budget.rank in ('cut3','cut4'):
        out=cover(part,pools,incumbents,int(budget.rank[-1]),copies,budget.top)
    else:
        out=order(part,pools,incumbents,budget.rank,critic,copies,budget.top)
    for (p,l),offered,ref in zip(requests,out,incumbents,strict=True):
        check((budget.top or len(offered)==len(ref)) and all(len(s.gates)<=l and s.verify(p)
             for s in offered),'budget or verification')
    stats.update(plans=sum(map(len,out)),offers=sum(map(len,pools)))
    return out,work,dict(stats)


def main(a):
    freeze()
    policy=Budget(**{k:getattr(a,k) for k in vars(Budget())})
    policy.check()
    context=definition(a.estimator)
    meta=dict(policy=asdict(policy),estimator=context.refs if context else None)
    def trial(requests):
        out,work,stats=solve(requests,policy,context)
        return out,stats
    expanded.run(a,code(),meta,trial)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('--estimator',nargs='+',type=Path,default=[])
    for k,v in dict(take=16,seed=6703,**vars(Budget())).items():
        p.add_argument('--'+k,type=type(v),default=v)
    main(p.parse_args())
