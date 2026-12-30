"""Generate an entire state-and-result cell and insert it in a proved word.

First and search are separate: emit exactly one greedy graph for the first
slot (or abstain), then fill up to two remaining slots from the same
bounded search. The expensive mapper never runs in this module. Each
candidate remains subject to complete module proof and fresh implementation.
"""
from choices import (Path,sha,raw,json,require,np,cpu,boot,resource,gen,torch,Counter,digest,
                  signature,bind,pack,unpack,challenge,validate,restore,read)
from curriculum import Index,Library,normalize
from decode_cells import Decoder,Scan,factors,tree
from dataclasses import dataclass,asdict
from unittest.mock import patch
from functools import lru_cache
from pathlib import Path
import beam,math
import time


@dataclass(frozen=True)
class Policy:
    source:str='write'
    width:int=64
    limit:int=12
    seed:int=7187
    jitter:float=.35
    guard:int=46
    decision:str='scale'
    estimation:str=''
    profile:str='flat'

    def check(self):
        require(self.source in ('write','library','blind','uniform','flip') and
            1<=self.width<=256 and 1<=self.limit<=32 and 30<=self.guard<=64 and
            0<=self.jitter<=5 and self.decision in ('first','size','scale','timing','transfer') and
            self.profile in ('flat','physical','cost') and
            bool(self.estimation)==(self.decision=='transfer'),'word policy')


class Tap:
    """Supply the flag bus with the exact last state, also for shared DAGs."""
    encoding=1
    def __init__(self,block):
        self.block=block
        self.cell=block.cell if isinstance(block,Scan) else block
        self.initial=self.cell.initial
        self.terminal=self.cell.terminal

    def wires(self,ctrl,words,layout):
        y,states=self.block.wires(ctrl,words,layout)
        a,b=words
        pins=[ctrl.lower(item) for item in self.cell.settings]
        final=self.cell.rule.emit(ctrl.g,a[-1],b[-1],states[-1],pins)[1]
        # execute(g,1,0,final,previous) == final. This computes one
        # extra transition, never a state for a stateless instruction.
        return y,[0],[final],states

    def render(self,*args):return self.block.render(*args)


def goal_for(rules,values):
    ops=set(map(challenge,values))
    return rules.demand(ops) if ops<=set(rules.modes) else 0


class Author:
    def __init__(self,file,policy,estimator=None):
        self.policy=policy
        policy.check()
        self.identity=digest(file)
        self.cost=None
        self.net=None
        if policy.source=='library':
            idx,_=Index.restore(file)
            self.rules=idx.rules
            self.library=Library(idx)
        else:
            self.net=Decoder(file)
            self.rules=self.net.rules
        if policy.decision in ('timing','transfer'):
            import lanes
            self.timing=lanes.load(lanes.WEIGHT,'dequant')[0]
        if policy.decision=='transfer':
            from refinement import load as reload
            require(estimator and digest(estimator)==policy.estimation,'estimator must be pinned')
            self.cost=reload(estimator)[0]

    def decode(self,values,width,search):
        pol=self.policy
        target=goal_for(self.rules,values)
        if not target:return [],dict(uncovered=1)
        if not self.net:
            candidates=self.library.offers(target,pol.limit if search else 1)
            return [(k,i,fee,None) for i,(k,fee) in enumerate(candidates)],dict(lookups=len(candidates))
        args=beam.Policy(width=pol.width if search else 1,lanes=1,ceiling=pol.guard,
                noise=pol.jitter if search else 0.,temperature=1.,
                view=pol.source if pol.source!='write' else 'normal')
        aux=signature(self.rules.modes,values,width) if pol.profile=='physical' else [0.,0.,0.]
        origin=beam.prompts
        def situated(inputs,modes,policy):
            t=origin(inputs,modes,policy)
            if pol.profile!='cost':t[:,-3:]=torch.tensor(aux)
            return t
        with patch.object(beam,'prompts',situated):
            (rows,),stats=beam.solve(self.net,[target],args,pol.seed)
        seq=[(k,*a) for k,a in rows.items()]
        require(search or len(seq)<=1,'greedy count')
        return seq[:pol.limit],stats


    def options(self,values,width,offers,first):
        output={}
        for key,rank,price,logp in offers:
            instance,pins=bind(values,key)
            steps=len(factors(instance.rule))
            # No state transition is changed. A suffix can be computed
            # immediately after a prefix combination instead of before it.
            variants=[('2',steps)]
            if not first:
                variants.extend([('linear',steps),('bk',steps)])
                if steps:variants.extend([('2',steps-1),('3',steps-1)])
                else:variants.append(('3',0))
            for style,pos in variants:
                shape=tree(width-1,style)
                block=Scan(instance,pos,1) if steps else instance
                g=block.graph(width,shape)
                h=sha(g.binary())
                if h in output:continue
                choice=dict(rank=rank,log_probability=logp,price=price,graph=h,
                    cell=sha(key),style=style,offset=steps-pos,binding=pins['price'])
                output[h]=(g,block,shape,choice)
        return output

    def rank(self,bag):
        if not bag:return [],{}
        goals=list(bag)
        style=self.policy.decision
        if style=='first':return goals,{}
        if style in ('size','scale'):
            def criterion(k):
                a,d=bag[k][0].score()
                return (a+max(0,d-44)**2 if style=='scale' else a,d)
            return sorted(goals,key=criterion),{}
        import lanes
        prices=[]
        for i in range(0,len(goals),12):
            batch={k:bag[k][0] for k in goals[i:i+12]}
            vectors=lanes.encode(batch,self.timing)
            if self.cost is not None:
                from refinement import estimate
                pred=estimate(self.cost,vectors)
            else:pred={k:b[1] for k,(b,x,s) in vectors.items()}
            for k in batch:
                a,d=map(float,pred[k])
                require(math.isfinite(a+d) and min(a,d)>0,'price model')
                score=math.log(a)+.08*np.logaddexp(0.,(d-1.94)/.045)
                prices.append((score,k,a,d))
        prices.sort()
        return [r[1] for r in prices],{k:[a,d] for s,k,a,d in prices}

    def candidates(self,values,width,verify=True):
        require(2<=width<=64 and 2<=len(values)<=256 and not len(values)&(len(values)-1),
             'unsupported shape')
        info={}
        t=cpu()
        first,stats=self.decode(values,width,False)
        head=self.options(values,width,first,True)
        info.update(greedy=stats,first_cpu=cpu()-t)
        rest,counts=self.decode(values,width,True)
        all_options=self.options(values,width,rest,False)
        for h in head:all_options.pop(h,None)
        order,prices=self.rank(all_options)
        bag={**head,**all_options}
        call=[next(iter(head),None),*order[:2]]
        while len(call)<3:call.append(None)
        if verify and bag:
            validate(values,width,{h:bag[h][0] for h in bag})
        info.update(search=counts,graphs=len(bag),words=len(rest),width=width,
                    program_pool=sha(raw(list(bag))),weights=self.identity,time=cpu()-t)
        choices=[]
        for h in call:
            if not h:
                choices.append(None)
                continue
            graph,block,shape,desc=bag[h]
            if h in prices:desc=dict(desc,predicted=prices[h])
            choices.append((block,shape,graph,desc))
        return choices,info


def compose(engine,site):
    from cpu_scan import complete,verify,rtl
    rec,taps,proof=site
    s=rec.subject
    width=len(s.primary.word.c.result)
    values=tuple(x.rule for x in s.modes)
    if not (2<=width<=64 and 2<=len(values)<=256 and not len(values)&(len(values)-1)):
        return []
    choices,stats=engine.candidates(values,width)
    out=[]
    stats.update(taps=int(bool(taps)),normalizations=proof.get('rewrites',0))
    for j,item in enumerate(choices,1):
        if item is None:
            out.append((None,dict(error='no complete cell',stats=stats)))
            continue
        block,shape,graph,meta=item
        model=Tap(block) if taps else block
        g,shared=complete(rec,taps,model,shape,'reverse')
        evidence=verify(s,g)
        text=rtl(s,g)
        tag=sha(raw([engine.identity,asdict(engine.policy),meta['graph']]))
        trace=dict(graph=g.score(),candidate=sha(g.binary()),seed_graphs=[s.g.score()],
              program=tag,stats=dict(stats,proof=evidence,outputs_shared=len(shared)),
              choices=dict(meta,slot=j))
        out.append((text,trace))
    return out

