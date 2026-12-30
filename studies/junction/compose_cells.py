"""Construct the entire ALU, then revisit two interacting wires of its program.

Slot one has no search. Remaining slots share a fixed pool generated without
mapping feedback. The planner sees the complete module graph, including the
movement network and output cones, before making either submission.
"""
from fracture import (settings,identity,solver,sha,raw,require,bind,STUDY,Path,
         cpu,Author,Policy,Witness,questions,replay,gates,fixed,Counter,json,torch,np)
from transplant import identify,whole
from wordcraft import Tap
from operators import factors
from intersections import encode
import lanes
from pathgrad import features,pack as batch
import math


from fusion_plan import Options,assumptions


def forecast(pool,ids):
    model=lanes.load(lanes.WEIGHT,'dequant')[0]
    pred={}
    with torch.no_grad():
        for i in range(0,len(ids),8):
            group=ids[i:i+8]
            x=batch([features(pool[h][0]) for h in group])
            prices=model(x)
            for h,y in zip(group,prices.tolist(),strict=True):
                a,d=y[1]
                require(a>0 and d>0 and math.isfinite(a+d),'estimator')
                pred[h]=[a,d]
    return pred


def choose(pool,opts,skip):
    ids=[h for h in pool if h!=skip]
    if not ids:return [],{}
    estimates=forecast(pool,ids) if opts.compare=='timing' else {}
    def quality(h):
        g,_,data=pool[h]
        a,d=g.score()
        if opts.compare=='timing':
            area,delay=estimates[h]
            return (math.log(area)+.08*np.logaddexp(0.,(delay-1.94)/.045),delay,h)
        if opts.compare=='symbolic':return (a+max(0,d-44)**2,d,h)
        if opts.compare=='short':return (d,a,h)
        return (a,d,h)
    order=sorted(ids,key=quality)
    top=order[0]
    # Require a second construction when possible. The timing rescue
    # value is the fastest predicted whole-module implementation.
    def priority(h):
        if opts.compare=='timing' and estimates[top][1]>=1.88:
            return estimates[h][1],quality(h)
        return (pool[h][2]['cell']==pool[top][2]['cell'],quality(h))
    return [top,*sorted(order[1:],key=priority)[:1]],estimates


class Scene:
    def __init__(self,site,opts):
        self.rec,self.taps,self.certificate=site
        self.s=s=self.rec.subject
        self.width=w=len(s.primary.word.c.result)
        self.base=tuple(x.rule for x in s.modes)
        self.moves=identify(self.rec,self.taps)
        self.mode=opts.movement if self.moves else 'original'
        self.need=self.moves.demands(self.base,self.mode) if self.moves else self.base
        self.pool={}
        self.distinct=set()
        self.k=w.bit_length()-1
        self.depth=w.bit_length()//2

    def add(self,inst,style,offset,depth,recipe):
        from cpu_scan import complete
        key=sha(raw([inst.rule.state(),inst.settings,inst.initial,inst.terminal]))
        code=(key,style,offset,depth)
        if code in self.distinct:return
        self.distinct.add(code)
        block,shape=gates(inst,style,self.width,offset)
        if self.moves:
            cut=fixed(self.width,depth)
            g,shared=whole(self.rec,self.moves,block,shape,cut,self.mode)
            position=encode(cut)
        else:
            result=Tap(block) if self.taps else block
            g,shared=complete(self.rec,self.taps,result,shape,'reverse')
            position=None
        h=sha(g.binary())
        desc=dict(recipe,cell=sha(raw(inst.rule.state())),cost=int(inst.rule.cost),
            style=style,offset=offset,cut=position,mode=self.mode)
        self.pool.setdefault(h,(g,len(shared),desc))
        return h

    def expand(self,cell,recipe,short):
        boundary=int(bool(factors(cell.rule)))
        d=self.depth
        self.add(cell,'bk',0,d,recipe)
        self.add(cell,'2',0,d,recipe)
        if not short:
            self.add(cell,'3',boundary,d,recipe)
            if self.moves and self.mode not in ('pass','reverse'):
                self.add(cell,'2',boundary,max(0,d-1),recipe)
                self.add(cell,'bk',0,min(self.k,d+1),recipe)


def alternatives(actor,state,scene,opts):
    t=cpu()
    w=scene.width
    values=scene.need
    first,greedy=actor.decode(values,w,False)
    slot=None
    if first:
        key=first[0][0]
        cell,_=bind(values,key)
        slot=scene.add(cell,'bk',0,scene.depth,dict(origin='greedy',rank=0,source=key.hex()))
    info=dict(greedy=greedy,first_cpu=cpu()-t,mode=scene.mode,width=w,taps=int(bool(scene.taps)))
    rest,counts=actor.decode(values,w,True)
    info.update(search=counts,proposals=len(rest))
    proposals=[]
    for i,(key,*_) in enumerate(rest):
        inst,meta=bind(values,key)
        scene.expand(inst,dict(origin='beam',rank=i,source=key.hex()),False)
        proposals.append((inst,meta['assign'],key))
    if proposals and state is not None and opts.budget:
        args,spec=state
        inst,assign,key=proposals[0]
        witness=Witness(values,inst.rule,assign)
        qs=list(questions(witness,opts.budget))
        if qs:
            with solver(args,spec) as (header,solve):
                outcome=solve({q.id:q.request for q in qs})
            summaries=Counter(requests=len(qs))
            for q in qs:
                for inst,data in replay(witness,q,outcome['out'][q.id]):
                    summaries.update(valid=1,cheaper=int(inst.rule.cost<witness.rule.cost))
                    scene.expand(inst,dict(origin='rewrite',rank=0,edit=data,source=key.hex()),True)
            info.update(rewrites=dict(summaries),solver=outcome['stats'],
                  experts=len(outcome.get('experts',{})),study=identity(spec),
                  requests=sha(raw([q.id for q in qs])),answers=sha(raw(outcome['out'])))
    rest,prices=choose(scene.pool,opts,slot)
    info.update(graphs=len(scene.pool),forms=len(scene.distinct),program_pool=sha(raw(list(scene.pool))),
             origins=dict(Counter(d['origin'] for g,_,d in scene.pool.values())),
             decisions=sha(raw([slot,rest,prices])),proposal_cpu=cpu()-t)
    return [slot,*rest,*([None]*(2-len(rest)))],prices,info


def construct(site,opts,material,expect=None):
    from cpu_scan import verify,rtl
    assumptions_record,files,state=assumptions(material,opts,settings,identity,STUDY,sha)
    tag=sha(raw(assumptions_record))
    if expect:require(tag==expect,'changed model')
    net=Author(files['weights'],Policy(source=opts.source,width=opts.width,limit=opts.limit))
    scene=Scene(site,opts)
    if not (2<=scene.width<=64 and 2<=len(scene.need)<=256
            and not len(scene.need)&(len(scene.need)-1)):return []
    slots,prices,stats=alternatives(net,state,scene,opts)
    stats.update(weights=tag)
    out=[]
    for i,h in enumerate(slots,1):
        if h is None:
            out.append((None,dict(error='no complete cell',stats=stats)))
            continue
        g,shared,desc=scene.pool[h]
        meta=dict(desc,slot=i,graph=h)
        if h in prices:meta['predicted']=prices[h]
        evidence=verify(scene.s,g)
        text=rtl(scene.s,g)
        trace=dict(graph=g.score(),candidate=h,program=sha(raw([tag,h])),choices=meta,
            seed_graphs=[scene.s.g.score()],stats=dict(stats,proof=evidence,outputs_shared=shared))
        out.append((text,trace))
    require(len(out)==3,'slot count')
    return out

