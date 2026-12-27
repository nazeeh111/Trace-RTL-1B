"""Causal, on-demand state code construction using the actual decoder.

When adding a state predicate the charge is exactly the additional
unshared cone in the next decoder, including any mandatory output.
A price on each possible new bit models the gates saved downstream.
The ratio test, the unpriced variant and the analytical price are
classical algorithms. The graph model can predict the prices instead.
All inputs to the decision are functions of the given relation.
"""
from programs import (raw,sha,Path,np,torch,require,construct,score_graph,represent,search,
        alternatives,math,Counter,possibilities,belongs,code as synthesis,time)
from oracle import pairs,separates,expand
from coordinates import decode,ints,active_ids,base,coding
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+synthesis().encode())


@dataclass(slots=True)
class Cones:
    masks:tuple
    gates:list
    outputs:int
    cover:list
    todo:int
    size:int
    # Store each application's gates in a packed bit set with area
    # multiplicity. Set union and popcount give exact incremental cost.
    def charge(self,chosen):
        live=self.outputs
        for mask in chosen:live|=self.gates[mask//2-1]
        return live.bit_count()


def cones(stage,incoming):
    n=stage.following
    masks=possibilities(n)
    ids=ints(active_ids(stage,()))
    _,_,graph,roots=decode(stage,incoming,(ints([0,len(ids)]),ids),True)
    table=[0]*(1+len(incoming)+stage.n)
    offset=0
    for op,a,b,c in graph[len(table):].tolist():
        k=(0,3,6,7)[op]
        table.append(table[a//2]|table[b//2]|table[c//2]|(((1<<k)-1)<<offset))
        offset+=k
    signals=[table[x//2] for x in roots.tolist()]
    live=0
    for h in signals[:len(ids)]:live|=h
    gates=signals[len(ids):len(ids)+len(masks)]
    require(len(gates)==len(masks),'gate labels')
    cut=[separates(n,j) for j in masks]
    return Cones(masks,gates,live,cut,(1<<len(pairs(n)))-1,n)


def ratio(r,price=None,alpha=.72,fee=1.,extra=0,rng=None,scale=0.):
    need=r.todo
    live=r.outputs
    if not need:return ()
    if price is None:price=[0.]*len(r.masks)
    if rng is not None and scale:price=price+scale*rng.gumbel(size=len(r.masks))
    require(len(price)==len(r.masks),'downstream prices')
    # Price applies to the next decoder. It does not change the
    # accounting of area, and has no effect on verification.
    choices=[]
    while need:
        best=None
        for j,mask in enumerate(r.masks):
            hit=(need&r.cover[j]).bit_count()
            if not hit:continue
            raw_cost=(r.gates[j]&~live).bit_count()
            cost=raw_cost+fee-float(price[j])
            # Avoid a sign inversion that would favor lower coverage.
            score=cost/hit**alpha if cost>0 else cost*hit**alpha
            key=(score,-hit,raw_cost,mask,j)
            if best is None or key<best:best=key
        require(best is not None,'insufficient signals')
        j=best[-1]
        need&=~r.cover[j]
        live|=r.gates[j]
        choices.append(r.masks[j])
    for _ in range(min(extra,r.size-len(choices))):
        best=min([((r.gates[j]&~live).bit_count()+fee-price[j],j)
                     for j,mask in enumerate(r.masks) if mask not in choices],default=(0,0))
        if best[0]>=0:break
        j=best[-1]
        live|=r.gates[j]
        choices.append(r.masks[j])
    result=tuple(sorted(choices))
    require(belongs(r.size,result),'uncovered')
    return result


def prices(chain,method,net=None,features=None):
    if method=='ratio':return [None]*len(chain.stages)
    if features is None:features=represent(chain)
    require(method in ('analytic','logits','tail','mixed'),'price method')
    require((net is None)==(method=='analytic'),'actor required')
    z=score_graph(net,features)
    if method=='tail':
        # The network learns an additive continuation price on top
        # of the neutral width prior used by the classifier.
        from predictor import Inputs
        prior=Inputs([features]).prior.numpy()
        z=(z-prior)*4.
    result=[]
    for t,k in zip(chain.stages,features['positions'][1:],strict=True):
        d=len(possibilities(t.following))
        values=z[k:k+d]
        if d:
            if method in ('analytic','logits'):values=4.*(values-values.mean())
            elif method=='mixed':values=4.*values
        result.append(values)
    return result


def stream(chain,method,net=None,weight=1.,alpha=.72,fee=1.,extra=0,features=None):
    tick=time.process_time()
    price=prices(chain,method,net,features)
    program=[()]
    bill=[]
    for t,p in zip(chain.stages,price,strict=True):
        supply=cones(t,program[-1])
        choice=ratio(supply,None if p is None else p*weight,alpha,fee,extra)
        program.append(choice)
        bill.append(supply.charge(choice))
    g,q=construct(chain,program)
    require(bill==q['stages'],'accounting')
    return g,dict(program=program,result=q,cpu=time.process_time()-tick,calls=len(bill),
                  transitions=len(bill),price=method,alpha=alpha,fee=fee,weight=weight,extra=extra)

