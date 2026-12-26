"""Load a support-conditioned expert with only its eight changing layers.

This runtime can be used with both generations. Verify against the slow
reference over exact input batches, including permutations, quantization
and evictions. Capacity counts active experts, never a truncated router.
"""
import guidance
import cached_switch
import rollout
from guidance import C,Path,torch,np,check,sha,Counter
from unittest.mock import patch
import time
import argparse


class Policy(cached_switch.Policy,C.Policy):
    """Use the V2 initializer, support representation and output adapter."""


def code():
    return sha(Path(__file__).read_bytes()+Path(cached_switch.__file__).read_bytes()+
               guidance.code().encode())


def build(spec):
    with patch.object(C,'Policy',Policy),patch.object(rollout,'Sparse',cached_switch.Policy):
        advisor,meta=guidance.build(spec)
    return advisor,dict(runtime=code(),**meta)


def compare(source,count,spec):
    import beam_trial
    rows,sig=beam_trial.data(source,count)
    groups={}
    for _,_,p,_,_ in rows:
        groups.setdefault(len(p.inputs),[]).append((tuple(p.inputs),p))
    ticks=time.process_time()
    fast,meta=build(spec)
    slow,other=guidance.build(spec)
    check(meta==dict(runtime=code(),**other),'different policies')
    costs=Counter()
    costs['setup']=time.process_time()-ticks
    n=0
    for step in range(2):
        for batch in (groups.values() if not step else reversed(list(groups.values()))):
            methods=[]
            for key,model in [('cached',fast),('original',slow)]:
                tick=time.process_time()
                result=model.score(batch)
                costs[key]+=time.process_time()-tick
                methods.append(result)
            for a,b in zip(*methods,strict=True):
                check((a is None)==(b is None) and (a is None or np.array_equal(a,b)),'different logits')
            n+=len(batch)
    check(n==2*count and fast.model.visits==slow.model.visits and
          count<=sum(fast.model.visits.values()),'route coverage')
    print(spec.split('@')[0],sig,n,len(fast.model.visits),fast.model.loads,dict(costs),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('policies',nargs='+')
    p.add_argument('--count',type=int,default=96)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in a.policies:compare(a.source,a.count,spec)


if __name__=='__main__':main()
