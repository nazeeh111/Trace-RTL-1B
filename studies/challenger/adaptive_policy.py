"""Sixty construction attempts, three measured proposals, optional causal feedback.

A graph can occupy at most one submitted slot. Invalid constructions consume
attempts. An invalid proof consumes its slot without a report. No method
receives any other method's observations. All scores are predictions.
"""
from dataclasses import dataclass,astuple,replace
from itertools import product
from pathlib import Path
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json,math,random,resource,subprocess
import numpy as np
import torch
from adaptive_program import Action,hand,uniform,LEVELS
from adaptive_network import Writer,Value,load,hot,ask,raw_tokens,profile,code as architecture
from adaptive_signals import source,observe,proxies
from adaptive_factor import generate as compose,code as energy,CARDS
from adaptive_proof import prove,code as checker
from adaptive_universal import OpenBuilder,code as backend
from dual_word import sha,raw,cpu,require,rtl,outcome
from rtl_replay import render,synthesis


def code():
    return sha(Path(__file__).read_bytes()+(architecture()+backend()+checker()+energy()).encode())


PER_ROUND=20
OFFERS=3
SUPPORTED=(8,12,16,24,32)
CAUGHT=(ValueError,ArithmeticError,RecursionError,subprocess.TimeoutExpired)


@dataclass(frozen=True)
class Method:
    generator:str='writer'
    ranking:str='value'
    adapt:bool=True
    goal:bool=True
    shuffled:bool=False
    writer_feedback:bool=True
    rank_feedback:bool=True
    reverse_target:bool=False
    emitted:bool=False
    greedy:bool=False
    calibrate:bool=False
    lead:bool=False


FACTOR_KEYS=('factor','factor-initial','shuffle-factor','global-factor','isolated-factor')
MODES={
    'factor':Method(generator='factor'),
    'factor_direct':Method(generator='factor',ranking='direct'),
    'factor_direct_blind':Method(generator='factor',ranking='direct',adapt=False),
    'factor_blind':Method(generator='factor',adapt=False),
    'factor_observed':Method(generator='factor',rank_feedback=False),
    'factor_fixed':Method(generator='factor',writer_feedback=False),
    'factor_greedy':Method(generator='factor',greedy=True),
    'factor_ridge':Method(generator='factor',ranking='full'),
    'factor_analytic':Method(generator='factor',ranking='analytic'),
    'factor_initial':Method(generator='factor-initial'),
    'factor_shuffle':Method(generator='shuffle-factor'),
    'factor_global':Method(generator='global-factor'),
    'factor_independent':Method(generator='isolated-factor'),
    'factor_shuffle_direct':Method(generator='shuffle-factor',ranking='direct'),
    'factor_global_direct':Method(generator='global-factor',ranking='direct'),
    'factor_independent_direct':Method(generator='isolated-factor',ranking='direct'),
    'factor_initial_direct':Method(generator='factor-initial',ranking='direct'),
    'rtl_factor':Method(generator='factor',emitted=True),
    'rtl_factor_blind':Method(generator='factor',emitted=True,adapt=False),
    'rtl_factor_initial':Method(generator='factor-initial',emitted=True),
    'repair':Method(),
    'rtl_repair':Method(emitted=True),
    'rtl_blind':Method(emitted=True,adapt=False),
    'rtl_ridge':Method(generator='regular',ranking='full',emitted=True,adapt=False),
    'rtl_uniform':Method(generator='uniform',emitted=True,adapt=False),
    'blind':Method(adapt=False),
    'rank_feedback':Method(writer_feedback=False),
    'writer_feedback':Method(rank_feedback=False),
    'inverted':Method(reverse_target=True),
    'unconditional':Method(goal=False),
    'direct':Method(ranking='direct'),
    'direct_blind':Method(ranking='direct',adapt=False),
    'initial':Method(generator='initial'),
    'shuffle':Method(shuffled=True),
    'shuffle_writer':Method(generator='shuffle'),
    'uniform':Method(generator='uniform',adapt=False),
    'regular':Method(generator='regular',adapt=False),
    'analytic':Method(generator='regular',ranking='analytic',adapt=False),
    'analytic_adapt':Method(generator='regular',ranking='analytic',calibrate=True),
    'coordinate':Method(generator='coordinate',ranking='analytic',calibrate=True),
    'coordinate_guided':Method(generator='coordinate',ranking='analytic',calibrate=True,lead=True),
    'coordinate_value':Method(generator='coordinate'),
    'factor_calibrated':Method(generator='factor',ranking='analytic',calibrate=True),
    'size':Method(generator='regular',ranking='size',adapt=False),
    'ridge':Method(generator='regular',ranking='full',adapt=False),
    'small_ridge':Method(generator='regular',ranking='slim',adapt=False),
    'cover_fit':Method(generator='regular',ranking='px',adapt=False),
    'cover_adapt':Method(generator='regular',ranking='px',calibrate=True),
    'coordinate_fit':Method(generator='coordinate',ranking='px',calibrate=True),
    'factor_cover':Method(generator='factor',ranking='px'),
    'repair_cover':Method(ranking='px'),
    'rtl_cover':Method(generator='regular',ranking='px',emitted=True,adapt=False),
    'repair_ridge':Method(ranking='full'),
    'repair_analytic':Method(ranking='analytic'),
    'conventional':Method(generator='fixed',ranking='direct',adapt=False),
    'hand':Method(generator='hand',ranking='direct',adapt=False),
    'ring_hand':Method(generator='ring_hand',ranking='direct',adapt=False),
    'timing_hand':Method(generator='timing_hand',ranking='direct',adapt=False),
    'coarse_hand':Method(generator='coarse_hand',ranking='direct',adapt=False),
    'expert':Method(generator='expert',ranking='direct'),
}


def supported(site):
    if site.w not in SUPPORTED:return 'unsupported data width'
    if not 2<=len(site.values)<=64 or len(site.values)&(len(site.values)-1):return 'unsupported opcode shape'
    if site.d:
        if site.taps:return 'mixed movement taps'
        if site.w not in (16,32):return 'unsupported movement width'
    return None


def normalize_action(action,site):
    if site.d:return action
    return replace(action,path=0,shape=0,handoff=0)


def anchor(history):
    available=[v for v in history if v is not None]
    if not available:return None
    return min(available,key=lambda v:(v[2]>2.,v[2] if v[2]>2. else v[1],v[1]))


def observation(action,value):
    if not value or ('area' not in value and 'slack' not in value):return None
    require(isinstance(value,dict) and all(type(value.get(k)) in (int,float) for k in ('area','slack')),
        'invalid report')
    area,slack=float(value['area']),float(value['slack'])
    delay=round(2.-slack,7)
    require(math.isfinite(area) and math.isfinite(delay) and area>0 and delay>0 and
        value.get('cec',True) and bool(value.get('met',slack>=0))==(slack>=0),'invalid implementation')
    return action,area,delay


def classical(site):
    # Each block of 20 crosses a response choice and carry schedule with
    # five distinct wiring alternatives. The ordering is fixed globally.
    routes=((0,0,0),(1,1,0),(2,0,0),(3,3,0),(5,3,0))
    if not site.d:
        for t in (1,0,2):
            for i in range(20):
                yield Action(decoder=(i//4)%4,axis=i%2,negative=(i//16)%2,
                            algebra=(i//2)%2,tree=t)
        return
    for t in (1,0,2):
        for dec,axis in ((0,0),(0,1),(1,0),(2,0)):
            for path,shape,pos in routes:
                yield Action(decoder=dec,axis=axis,tree=t,path=path,shape=shape,handoff=pos)


def manual(site,style):
    if not site.d:return hand()
    if style=='coarse_hand':
        return tuple(Action(tree=1,path=5,shape=j) for j in (3,0,1))
    if style=='ring_hand':
        return (Action(tree=1,path=4),Action(tree=2,path=3,shape=3),Action(tree=0,path=4))
    if style=='timing_hand':
        return tuple(Action(tree=t,path=1,shape=1) for t in (1,2,0))
    # Development-informed upper hurdle. Hold decoder and bypasses fixed.
    # Compare the unpruned top pair with the pruned binary and top pair.
    return tuple(Action(tree=1,path=j,shape=i) for j,i in ((2,0),(1,1),(1,0)))


def coordinates(site,prior,slot):
    # Independent search over the same grammar. Seed every comparator
    # from the development-informed hand portfolio. A measured incumbent
    # yields one-coordinate neighbours, including all shape changes.
    best=anchor(prior)
    base=best[0] if best is not None else manual(site,'hand')[0]
    if not slot:
        for key in ('hand','coarse_hand','timing_hand','ring_hand'):
            yield from manual(site,key)
        yield from hand()
    values=astuple(base)
    edits=[]
    for j in (9,10,11,6,0,1,2,3,4,5,7,8):
        options=[base.edit(j,(values[j]+u)%LEVELS[j]) for u in range(1,LEVELS[j])]
        edits.append(options)
    for tick in range(max(map(len,edits))):
        for field in edits:
            if tick<len(field):yield field[tick]
    yield from classical(site)


def adjusted(guess,lookup,reports):
    # A nonlearned in-context correction. Transfer log-ratios from the
    # preceding observations with weights based on edit distance.
    ids={a:h for h,a in lookup.items()}
    shifts=[]
    for item in reports:
        if item is None:continue
        a,area,delay=item
        raw_area,raw_delay=guess[ids[a]]
        shifts.append((astuple(a),math.log(area/raw_area),math.log(delay/raw_delay)))
    if not shifts:return guess
    out={}
    for h,(area,delay) in guess.items():
        fields=astuple(lookup[h])
        u=v=z=0.
        for w,p,q in shifts:
            distance=sum(a!=b for a,b in zip(fields,w,strict=True))
            weight=1./(1.+distance)
            u+=weight*p
            v+=weight*q
            z+=weight
        cap=lambda x:max(-.45,min(.45,x/z))
        out[h]=(area*math.exp(cap(u)),delay*math.exp(cap(v)))
    return out


def actions(models,mode,site,encoded,prior,slot,seen,seed):
    cfg=MODES[mode]
    rng=random.Random(seed+3257*slot)
    if cfg.generator in FACTOR_KEYS:
        items,_=compose(models[cfg.generator],site,encoded[0].numpy(),prior,slot,seen,seed,
                 count=PER_ROUND,adaptive=cfg.adapt and cfg.writer_feedback,
                 greedy=cfg.greedy or cfg.ranking=='direct')
        return items
    if cfg.generator=='coordinate':
        selected={}
        for a in coordinates(site,prior,slot):
            a=normalize_action(a,site)
            if a not in seen:selected[a]=None
            if len(selected)==PER_ROUND:break
        for _ in range(6*PER_ROUND):
            if len(selected)==PER_ROUND:break
            a=normalize_action(uniform(rng),site)
            if a not in seen:selected[a]=None
        require(len(selected)==PER_ROUND,'coordinate budget')
        return list(selected)
    if cfg.generator=='regular':
        return list(classical(site))[slot*PER_ROUND:(slot+1)*PER_ROUND]
    if cfg.generator=='fixed':return [hand()[slot]]
    if cfg.generator in ('hand','ring_hand','timing_hand','coarse_hand'):
        return [manual(site,cfg.generator)[slot]]
    if cfg.generator=='expert':
        if not site.d:return [hand()[slot]]
        best=anchor(prior)
        if not slot:return [manual(site,'hand')[0]]
        if not best or best[2]>2.:
            return [Action(tree=1 if slot==1 else 2,path=5,shape=3 if slot==1 else 0)]
        return [manual(site,'hand')[slot]]
    pool=[]
    if cfg.generator!='uniform':
        state,goal=ask(site.w,anchor(prior) if cfg.adapt and cfg.writer_feedback else None,slot)
        if not cfg.goal:goal.zero_()
        if cfg.reverse_target:goal[:,1:]*=-1
        key={'writer':'writer','initial':'writer-initial','shuffle':'shuffle-writer'}[cfg.generator]
        if cfg.shuffled:key='shuffle-writer'
        nets=models[key]
        # Interleave independent seeds at a fixed total program budget.
        proposals=[net.generate(encoded,state,goal,n=96,seed=seed+slot*1049+j*5813,
              temperature=(.86,.96,1.12)[slot]) for j,net in enumerate(nets)]
        pool=[a for row in zip(*proposals,strict=True) for a,_ in row]
    pool.extend(uniform(rng) for _ in range(6*PER_ROUND))
    available={}
    for p in pool:
        a=normalize_action(p,site)
        if a not in seen:available[a]=None
        if len(available)==PER_ROUND:break
    require(len(available)==PER_ROUND,'action space exhausted')
    return list(available)


def analytically(x):
    # Untrained, same pinned cell library as the learned methods.
    costs=proxies(x)
    return np.column_stack((costs[:,4],np.minimum(costs[:,5],costs[:,7])))


@torch.no_grad()
def forecast(models,mode,source_vector,acts,features):
    cfg=MODES[mode]
    if cfg.ranking=='analytic':return analytically(features)
    if cfg.ranking=='size':
        return np.column_stack((features[:,0],.016*features[:,1]+.76))
    px,slim,full=profile(source_vector,raw_tokens(acts),features)
    name='shuffle-value' if cfg.shuffled else cfg.ranking
    estimators=models[name]
    if cfg.ranking=='value':
        values=torch.stack([m(full,px) for m in estimators])
    else:
        x={'slim':slim,'full':full,'px':px}[cfg.ranking]
        values=torch.stack([m(x) for m in estimators])
    target=values.mean(0)
    if cfg.emitted:
        delta=torch.stack([f(slim) for f in models['adjust']]).mean(0)
        target=target+delta.clamp(-.25,.25)
    return target.exp().numpy()


def select(pool,forecast,prior,slot):
    # Slack reserve when no timely result has been seen. If the first
    # report is late, prioritize timing recovery. Once a timely circuit
    # exists use the remaining offers to seek a smaller alternative.
    best=anchor(prior)
    late=best is not None and best[2]>2.
    ok=best is not None and not late
    target=(1.80,1.66,1.88)[slot]
    if late:target=(1.72 if slot==1 else 1.55)
    if ok:target=(1.93 if slot==1 else 2.00)
    def price(h):
        area,delay=forecast[h]
        return (math.log(area)+(1.8 if late else .9)*max(0.,delay-target),area,delay,h)
    return min(pool,key=price)

class Controller:
    """Memory-only policy. Construct via adaptive_packet.open_controller for release use."""
    def __init__(self,models,mode='repair',seed=1373,identity=None):
        require(mode in MODES,'unknown policy')
        self.models=models
        self.mode=mode
        self.seed=seed
        self.identity=identity
        self.active=MODES[mode].adapt

    def submit(self,site,lib=None,*,report=None,normalizations=0,history=(),next_only=False,
               limit_cpu=145.):
        require(not supported(site),'unsupported grammar')
        require(not history or next_only,'history requires one replayed offer')
        require(not next_only or self.active and 0<=len(history)<OFFERS,'bad history')
        require(not self.active or next_only or report is not None,'adaptive measurements required')
        require(not report or callable(report) or report=='isolated' or
            (not site.rec and report=='rtl'),'unsupported measurement')
        cfg=MODES[self.mode]
        t=cpu()
        source_vector=source(site)
        encoded=torch.as_tensor(source_vector[None],dtype=torch.float32)
        f=OpenBuilder(site)
        features={}
        guesses={}
        lookup={}
        prior=[]
        sent=set()
        visited=set()
        outcomes=[]
        attempts=[]
        initial=code()
        errors=Counter()
        flags='in-domain shape' if site.w in (16,32) and site.d else 'extrapolated shape'
        charges=0.
        sequences=0
        factor_terms=0
        factor_outputs=0
        count=len(history)+1 if next_only else OFFERS
        for slot in range(count):
            begin=cpu()
            if begin-t-charges>limit_cpu:raise TimeoutError('proposal CPU cap')
            asked=actions(self.models,self.mode,site,encoded,prior,slot,visited,self.seed)
            if cfg.generator in FACTOR_KEYS:
                factor_outputs+=len(asked)
                factor_terms+=CARDS[1]*(CARDS[0]+(CARDS[2] if site.d else 1))*len(self.models[cfg.generator])
            if cfg.generator in ('writer','initial','shuffle'):
                label='shuffle-writer' if cfg.shuffled or cfg.generator=='shuffle' else (
                    'writer-initial' if cfg.generator=='initial' else 'writer')
                sequences+=96*len(self.models[label])
            new={}
            for a in asked:
                before=len(attempts)
                visited.add(a)
                if cpu()-t-charges>limit_cpu:raise TimeoutError('proposal CPU cap')
                digest=sha(raw(astuple(a)))
                try:
                    plan=a.plan(site)
                    h=f.add(plan)
                    attempts.append((digest,h))
                    if h in lookup:continue
                    lookup[h]=a
                    if cfg.ranking!='direct':
                        features[h]=observe(site,f.graph[h])
                    new[h]=a
                    # Direct factor decoding is exact, with lower-scored
                    # assignments used only to get past unsupported or
                    # already generated graphs within the same ceiling.
                    if cfg.ranking=='direct' and cfg.generator in FACTOR_KEYS:break
                except CAUGHT as e:
                    errors[type(e).__name__]+=1
                    if len(attempts)==before:attempts.append((digest,None))
            if cfg.ranking!='direct' and new:
                pred=forecast(self.models,self.mode,source_vector,list(new.values()),
                        np.stack([features[h] for h in new]))
                require(np.isfinite(pred).all() and (pred>0).all(),'bad predictions')
                guesses.update({h:tuple(map(float,z)) for h,z in zip(new,pred,strict=True)})
            pool=[h for h in (new if cfg.ranking=='direct' else guesses) if h not in sent]
            fingerprint=sha(raw(attempts))
            choices=dict(slot=slot+1,seed=self.seed,policy=self.mode,seal=fingerprint,weights=self.identity)
            stats=dict(width=site.w,modes=len(site.values),functions=len(set(site.values)),
                normalizations=normalizations,taps=int(bool(site.taps)),mobile=int(bool(site.d)),
                queries=len(attempts),unique=len(f.graph),errors=dict(errors),screened=len(pool),
                sequences=sequences,token_draws=sequences*12,factor_terms=factor_terms,factor_outputs=factor_outputs,
                planning_cpu=cpu()-begin,history=slot if cfg.adapt else 0,coverage=flags)
            if not pool:
                trace=dict(engine=initial,program=sha(raw([slot,fingerprint,'uncovered'])),
                    stats=stats,choices=choices,error='no new supported construction')
                h=None
                text=None
            else:
                visible=prior if cfg.adapt and cfg.rank_feedback else []
                scored=adjusted(guesses,lookup,visible) if cfg.calibrate else guesses
                h=pool[0] if cfg.ranking=='direct' or (cfg.lead and slot==0) else select(pool,scored,visible,slot)
                sent.add(h)
                g=f.graph[h]
                key=sha(raw(f.plan[h]))
                dec,flow=f.route[key]
                choices.update(decoder=dec,assembly=flow,action=astuple(lookup[h]),predicted=scored.get(h))
                trace=dict(engine=initial,program=key,candidate=h,graph=g.score(),stats=stats,choices=choices)
                if site.rec:trace['seed_graphs']=[site.rec.subject.g.score()]
                text=None
                if slot>=len(history):
                    start=cpu()
                    try:
                        if site.rec:proof=dict(f.check([h]))[h]
                        else:
                            require(sha(f.emit(f.plan[h]).binary())==h,'rebuild drift')
                            proof=prove(site,{h:g})[h] if site.d else dict(f.check([h]))[h]
                        require(proof and sha(g.binary())==h,'unproved graph')
                        stats['proof']=proof
                        text=rtl(site.rec.subject,g) if site.rec else render(g)
                        trace['rtl']=sha(text)
                    except CAUGHT as exc:
                        trace['error']='proof '+type(exc).__name__
                        text=None
                    stats['proof_cpu']=cpu()-start
            if slot<len(history):
                previous=history[slot]
                require(previous['program']==trace['program'],'history mismatch')
                prior.append(observation(lookup[h],previous) if h is not None else None)
                continue
            if report:
                now=cpu()
                try:
                    if text is None:value=None
                    elif report=='isolated':value=outcome({h:f.graph[h]})[h]
                    elif report=='rtl':value=synthesis(f.graph[h])
                    else:value=report(text,deepcopy(trace))
                except CAUGHT:value=None
                obs=observation(lookup[h],value) if h is not None else None
                elapsed=cpu()-now
                charges+=elapsed
                stats['measurement_cpu']=elapsed
                trace['measurement']=dict(area=obs[1],slack=round(2.-obs[2],7)) if obs else None
                if cfg.adapt:prior.append(obs)
            outcomes.append((text,trace))
        total=cpu()-t-charges
        if total>limit_cpu:raise TimeoutError('proposal CPU cap')
        require(len(attempts)<=PER_ROUND*count,'query budget')
        for _,trace in outcomes:
            trace['stats'].update(peak=resource.getrusage(0).ru_maxrss,batch=total,
                computed=len(attempts),replayed=len(history))
        return outcomes

