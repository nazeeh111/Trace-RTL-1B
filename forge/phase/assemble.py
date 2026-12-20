"""Construct a fresh DAG from proved alternatives and signed cell demand.

The ten initial DAGs are not a fixed output menu. The policy creates a
functionally aligned choice for each internal gate, prices the reconstructed
DAG in its new context, and feeds it back for another round of extraction.
No call to a technology mapper, place-and-route or STA is made in this search.
"""
from pathlib import Path
from collections import Counter
import sys,math,hashlib
ROOT=Path(__file__).resolve().parents[1]
for d in ('choice','credit','engine','recover','agent','lift','phase','scope','pairs','relation'):
    if str(ROOT/d) not in sys.path:sys.path.append(str(ROOT/d))
if str(ROOT) not in sys.path:sys.path.append(str(ROOT))
from mix import build
from study import abc
from unify import typed_prices
from extract import realize,flow
from screen import sha

class Typed:
    def __init__(self,unit=False):self.unit=unit
    def __call__(self,g):
        costs=[0.]*(g.n+1)+[1.]*g.score()[0] if self.unit else typed_prices(g)
        return sum(costs),None,costs
    def batch(self,graphs):return [self(g) for g in graphs]

def risk(g,a,d):
    # A common structural backstop discourages extreme depth. Only measured
    # timing on the real implementation can make an output eligible.
    level=g.score()[1]
    if a is None or not math.isfinite(a):raise ArithmeticError('area estimate')
    value=float(a)
    if d is not None:
        if not math.isfinite(d):raise ArithmeticError('delay estimate')
        value*=1.+.78*max(0.,float(d)-1.72)
    return value*(1.+max(0,level-38)*.003)

def mosaic(pool,price,penalty):
    assignments=flow(pool,price,rounds=4,penalty=penalty)
    g,bad=realize(pool,assignments)
    if bad:raise ArithmeticError('invalid extraction')
    hist=Counter()
    count=0
    for k,op in assignments.items():
        if len(pool.candidates[k])>1:count+=1
        hist.update(pool.candidates[k][op][3])
    return g,dict(flexible=count,assigned=len(assignments),
            outside_largest=len(assignments)-max(hist.values(),default=0),
            overlap=dict(sorted(hist.items())),price=price,depth_penalty=penalty)

def construct(mod,top,guard,word,scorer,*,beam=12,limit=18,cycles=2,rank=0,
              specialized=None,sites=96,refresh=True,exclude=(),observer=None,
              intervention='reference',iterations=3,divisor=None,cover=1,learned_cost=None,
              ordering=None,order_width=9):
    if not 1<=cycles<=4 or rank<0:raise ValueError('assembly bounds')
    pool,items,obs=build(mod,guard,word,scorer,beam=beam,limit=limit)
    try:
        retained={};lines=[];pending={};queries=0
        def enter(name,h,a,d,matched,details):
            if matched!=len(h.out):return
            token=sha(h.binary())
            if token in retained:return
            retained[token]=h
            lines.append(dict(name=name,sha=token,risk=round(risk(h,a,d),7),
                    predicted_area=round(float(a),6),predicted_delay=round(float(d),6) if d is not None else None,
                    size=h.score(),**details))
        for (name,h),row in zip(items,obs):
            enter(name,h,row['predicted_area'],row['predicted_delay'],row['matched'],dict(stage=0))
        def submit(label,h,details):
            key=sha(h.binary())
            if key not in retained:pending.setdefault(key,(label,h,details))
        def price_all(add):
            nonlocal queries
            group=list(pending.values())
            pending.clear()
            if not group:return
            results=scorer.batch([h for _,h,_ in group])
            queries+=len(group)
            for (name,h,note),(a,d,c) in zip(group,results,strict=True):
                k=pool.insert(h,name,c) if add else len(h.out)
                enter(name,h,a,d,k,note)
        if ordering is not None:
            from reorder import bind as ordered
            for j in (0,5):
                out,record=ordered(items[0][1],ordering,capacity=order_width,stages=j,limit=sites)
                tag='ordered-'+str(j)
                submit(tag,out,dict(stage=0,statistics=record))
                submit(tag+'-abc',abc(out,1),dict(stage=0,statistics=record))
            price_all(True)
        if divisor is not None:
            from recompose import synthesize
            # Use factoring as a source of alternatives. A group of
            # gates can be useful even when the whole cover is larger.
            source=items[0][1]
            for mode in ([0,cover] if cover else [0]):
                factored,record=synthesize(source,divisor,cover_mode=mode)
                tag='factor-'+str(mode)
                submit(tag,factored,dict(stage=0,statistics=record))
                submit(tag+'-abc',abc(factored,1),dict(stage=0,statistics=record))
            price_all(True)
        if specialized is not None:
            from observe import apply
            if intervention=='reference':
                source=next((h for n,h in items if n=='compiler'),items[0][1])
            elif intervention=='preferred':
                source=retained[min(lines,key=lambda e:(e['risk'],e['size'],e['name']))['sha']]
            else:raise ValueError('unknown starting graph')
            base=abc(source,1)
            submit('window-start',base,dict(stage=0))
            if learned_cost is None:
                new,stats,edits=apply(base,specialized,amount=sites,feedback='counterexample',
                          beam=4,iterations=iterations,samples=192)
            else:
                from guided_change import apply as change
                new,stats,edits=change(base,specialized,learned_cost,amount=sites)
            submit('neural-window',new,dict(stage=0,statistics=stats,patches=edits))
            price_all(True)
        seeds=len(retained)
        # Alternate shallow and area-oriented extractions. Realized graphs
        # must still be acyclic and disjoint from unproved boundaries.
        for turn in range(cycles):
            grid=[(.7,.14),(1.,.01),(.35,.28)] if turn%2==0 else [(.9,.15),(.56,.03),(.78,.44)]
            proposals=[]
            for i,(mix,depth) in enumerate(grid):
                h,details=mosaic(pool,mix,depth)
                label=f'compose-{turn}-{i}'
                submit(label,h,dict(stage=turn+1,extraction=details))
                proposals.append((label,h,details))
            # A technology-independent balance and rewrite can create more
            # boundaries that are equivalent to existing functions.
            for label,h,details in proposals:
                submit(label+'-abc',abc(h,1 if turn%2==0 else 3),
                           dict(stage=turn+1,extraction=details))
            price_all(refresh)
        if not lines:raise ArithmeticError('empty search')
        order=sorted([r for r in lines if r['sha'] not in exclude],key=lambda e:(e['risk'],e['size'],e['name']))
        if rank>=len(order):raise ValueError('no further distinct proposal')
        winner=order[rank]
        output=retained[winner['sha']].verilog(top,mod['ports']).encode()
        trace=dict(approach='assemble',beam=beam,limit=limit,cycles=cycles,refresh=refresh,
                  seed_graphs=seeds,count=len(lines),queries=queries+len(obs),programs=lines,
                  selection=winner['name'],rank=rank,graph=winner['size'],merged=pool.report(),candidate=sha(output))
        if observer:
            trace['moments']=observer.record(retained[winner['sha']])
            if trace['moments']['graph']!=winner['sha']:raise ArithmeticError('wrong conditioned graph')
        return output,trace
    finally:pool.close()
