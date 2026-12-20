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

class Together:
    """Price each gate from its own cone and competing implementations."""
    def __init__(self,primary,relative,mix):
        if not 0<=mix<=1:raise ValueError('price blend')
        self.primary,self.relative,self.mix=primary,relative,mix
        self.compare_all=True
    def batch(self,graphs):
        import numpy as np
        local=self.primary.batch(graphs)
        relative=self.relative.batch(graphs)
        rows=[]
        for (a,d,v),(b,t,w) in zip(local,relative,strict=True):
            u=self.mix
            if min(a,b)<=0:raise ArithmeticError('empty price')
            total=math.exp((1.-u)*math.log(a)+u*math.log(b))
            charges=(1.-u)*np.asarray(v,np.float64)/a+u*np.asarray(w,np.float64)/b
            charges*=total/charges.sum()
            rows.append((total,t if d is None else (1.-u)*d+u*t,charges))
        return rows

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

def mosaic(pool,price,penalty,new=None,relax=None,allocation=None):
    assignments=flow(pool,price,rounds=4,penalty=penalty)
    demand_stats={}
    if relax is not None:
        from demand import optimize
        assignments,demand_stats=optimize(pool,assignments,price,penalty,**relax)
    divided={}
    if allocation is not None:
        if relax:raise ValueError('choose one solver')
        from allocation import optimize
        assignments,divided=optimize(pool,assignments,price,penalty,**allocation)
    g,bad=realize(pool,assignments)
    if bad:raise ArithmeticError('invalid extraction')
    hist=Counter()
    count=0
    for k,op in assignments.items():
        if len(pool.candidates[k])>1:count+=1
        hist.update(pool.candidates[k][op][3])
    return g,dict(flexible=count,assigned=len(assignments),demand=demand_stats,
            created=sum((j,k) in new for j,k in assignments.items()) if new else 0,
            outside_largest=len(assignments)-max(hist.values(),default=0),
            **(dict(allocation=divided) if allocation is not None else {}),
            overlap=dict(sorted(hist.items())),price=price,depth_penalty=penalty)

def construct(mod,top,guard,word,scorer,*,beam=12,limit=18,cycles=2,rank=0,
              specialized=None,sites=96,refresh=True,exclude=(),observer=None,
              intervention='reference',iterations=3,divisor=None,cover=1,learned_cost=None,
              ordering=None,order_width=9,encoding=None,cross=None,relax=None,allocation=None,planner=None,bank=None,bundles=None):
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
        created=None
        if cross is not None:
            from crosscut import expand
            pair,opts,origin=cross
            ids={name:j for j,(name,h) in enumerate(items)}
            if origin=='preferred':
                chosen=min(lines,key=lambda e:(e['risk'],e['size'],e['name']))['name']
                index=ids[chosen]
            elif origin in ('program','compiler'):index=ids.get(origin,0)
            else:raise ValueError('unknown cut source')
            label,src=items[index]
            cross_stats,created=expand(pool,src,pool.models[index],pair,**opts)
            cross_stats['source']=label
        if planner is not None:
            from evolve_scan import compiler as with_scan
            from quotient import Synthesis
            from study import Plan
            from radix import lower
            obj=with_scan(Synthesis,planner)(mod,Plan(),guard,beam=beam,scorer=word,limit=limit)
            obj.plus=True
            h=obj.run()
            if planner.calls:
                submit('scan',h,dict(stage=0))
                h,count=lower(h,1)
                if count:submit('scan-planes',h,dict(stage=0))
                submit('scan-abc',abc(h,1),dict(stage=0))
                price_all(True)
        if bank is not None:
            rectangles,model,options=bank
            source=next((h for n,h in items if n=='compiler'),items[0][1])
            y,sheet_stats=rectangles(source,model,**options)
            submit('broadcast',y,dict(stage=0,statistics=sheet_stats))
            submit('broadcast-abc',abc(y,1),dict(stage=0,statistics=sheet_stats))
            price_all(True)
        if encoding is not None:
            from encoding import design
            source=items[0][1]
            encoder,options=encoding
            y,report=design(source,encoder,**options)
            submit('encoded',y,dict(stage=0,statistics=report))
            submit('encoded-abc',abc(y,1),dict(stage=0,statistics=report))
            price_all(True)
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
        if bundles is not None:
            from bundles import expand as group
            circuits,bundle_stats=group(pool,created,**bundles)
            bundle_stats['choices']=[]
            for index,(h,details) in enumerate(circuits):
                label='cells-'+str(index)
                submit(label,h,dict(stage=0,bundle=details))
                submit(label+'-abc',abc(h,1),dict(stage=0,bundle=details))
                bundle_stats['choices'].append(details)
            price_all(True)
        seeds=len(retained)
        # Alternate shallow and area-oriented extractions. Realized graphs
        # must still be acyclic and disjoint from unproved boundaries.
        for turn in range(cycles):
            grid=[(.7,.14),(1.,.01),(.35,.28)] if turn%2==0 else [(.9,.15),(.56,.03),(.78,.44)]
            proposals=[]
            for i,(mix,depth) in enumerate(grid):
                h,details=mosaic(pool,mix,depth,created,relax,allocation)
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
        if getattr(scorer,'compare_all',False):
            # Build one comparable context for the final decision. The
            # earlier contexts priced gates when they entered the pool.
            prices=scorer.batch([retained[r['sha']] for r in lines])
            queries+=len(lines)
            for r,(area,delay,_) in zip(lines,prices,strict=True):
                r.update(risk=round(risk(retained[r['sha']],area,delay),7),predicted_area=round(float(area),6),
                         predicted_delay=round(float(delay),6) if delay is not None else None)
        order=sorted([r for r in lines if r['sha'] not in exclude],key=lambda e:(e['risk'],e['size'],e['name']))
        if rank>=len(order):raise ValueError('no further distinct proposal')
        winner=order[rank]
        output=retained[winner['sha']].verilog(top,mod['ports']).encode()
        trace=dict(approach='assemble',beam=beam,limit=limit,cycles=cycles,refresh=refresh,
                  seed_graphs=seeds,count=len(lines),queries=queries+len(obs),programs=lines,
                  selection=winner['name'],rank=rank,graph=winner['size'],merged=pool.report(),candidate=sha(output))
        if planner is not None:trace['prefix_stats']=planner.stats()
        if bundles is not None:trace['bundle_stats']=bundle_stats
        if bank is not None:trace['sheet_stats']=sheet_stats
        if encoding is not None:trace['encoding_stats']=report
        if cross is not None:
            cross_stats['used']=max((t.get('extraction',{}).get('created',0) for t in lines),default=0)
            cross_stats['before_abc']=winner.get('extraction',{}).get('created',0)
            trace['cross_stats']=cross_stats
        if observer:
            trace['moments']=observer.record(retained[winner['sha']])
            if trace['moments']['graph']!=winner['sha']:raise ArithmeticError('wrong conditioned graph')
        return output,trace
    finally:pool.close()
