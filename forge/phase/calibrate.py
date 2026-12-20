"""Use graph measurements from this request only to adjust extraction costs."""
import math
import numpy as np
from posterior import Score
from assemble import construct

class Blend:
    """Blend two prices only after calibrating their area units."""
    def __init__(self,prior,adaptive,fraction=.55):
        if not 0<=fraction<=1:raise ValueError('price blend')
        self.prior=prior;self.adaptive=adaptive;self.fraction=fraction
    def batch(self,graphs):
        left=self.prior.batch(graphs)
        right=self.adaptive.estimate(graphs)
        out=[]
        for (a,d,p),(b,e,q,sigma) in zip(left,right,strict=True):
            if min(a,b)<=0:raise ValueError('price')
            # Conditional uncertainty can limit the contribution of
            # the feedback model. Rebalance to the area after mixing.
            u=self.fraction*min(1.,.12/max(sigma,.01))
            total=math.exp((1.-u)*math.log(a)+u*math.log(b))
            charges=(1.-u)*np.asarray(p,np.float64)/a+u*q/b
            charges*=total/charges.sum()
            delay=e if d is None else d*(1.-u)+e*u
            out.append((total,delay,charges))
        return out

def guided(mod,top,cfg,nets,history):
    model=nets['predictor']
    model.clear()
    enabled=cfg.get('use_observations',True)
    skip=set()
    for item in history:
        if item.get('graph_id'):skip.add(item['graph_id'])
        if (not enabled or 'area' not in item or 'moments' not in item or
                item.get('observer')!=cfg['predictor'] or item.get('observer_q8')!=bool(cfg.get('int8'))):
            continue
        if item.get('graph_id')!=item['moments']['graph']:raise ValueError('stale graph')
        model.receive(item['moments'],item['area'])
    price=Blend(nets['price'],model,cfg.get('fraction',.55))
    pair=('contract',cfg.get('contraction',2),nets['pair']) if 'pair' in nets else None
    output,trace=construct(mod,top,nets['guard'],nets['word'],price,
            beam=cfg.get('beam',12),limit=cfg.get('limit',18),cycles=cfg.get('cycles',2),
            specialized=pair,sites=cfg.get('sites',96),refresh=cfg.get('refresh',True),
            intervention=cfg.get('intervention','preferred'),iterations=cfg.get('iterations',3),
            observer=model,exclude=skip)
    trace.update(approach='calibrated',observations=len(model.seen),observer=cfg['predictor'],
                 observer_q8=bool(cfg.get('int8')),ignored_observations=not enabled,excluded=len(skip))
    return output,trace
