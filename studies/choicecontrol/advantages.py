"""Predict the incremental bill for deviating from a fixed local choice."""
from base64 import b64encode
from pathlib import Path
import json
import numpy as np
from domain import checked, sha
from contrasts import STRUCT,WIDTH,describe,neighboring
from price import Price

ARCH = (WIDTH,24,12,1)
BOUND = 2.


class Effect:
    paired = True

    def __init__(self,path):
        self.path = Path(path)
        self.key = sha(self.path.read_bytes())
        with np.load(path,allow_pickle=False) as data:
            self.meta = json.loads(data['header'].tobytes())
            self.normal = data['normal']
            self.weights = [(data[f'w{i}'],data[f'b{i}']) for i in range(3)]
        checked(self.normal.shape==(2,WIDTH) and np.isfinite(self.normal).all(),'input scaling')
        for (w,b),p,q in zip(self.weights,ARCH[:-1],ARCH[1:],strict=True):
            checked(w.shape==(p,q) and b.shape==(q,) and np.isfinite(w).all()
                    and np.isfinite(b).all(),'intervention parameters')

    def __call__(self,rows):
        x = (np.asarray(rows,np.float32)-self.normal[0])*self.normal[1]
        for j,(w,b) in enumerate(self.weights):
            x = x@w+b
            if j<2:
                np.maximum(x,0.,out=x)
        return np.clip(x[:,0],-BOUND,BOUND)


def policy(path):
    path = Path(path)
    if path.parent.name.startswith('query-'):
        from opportunity import Opportunity
        return Opportunity(path)
    if path.parent.name.startswith('forecast-'):
        from provisional import Forecast
        return Forecast(path)
    if path.parent.name.startswith('pair-'):
        return Effect(path)
    return Price(path)


def contrast(model,method,style,obs,pending,t,care,actions,cost,rng,events):
    """Adjust only nearby choices. The factual action keeps its original price."""
    prior = [x[0] for x in cost]
    ids = neighboring(obs.g,pending,t,actions,prior)
    if not ids:
        return
    menu = [actions[i] for i in ids]
    prices = [prior[i] for i in ids]
    rows,possible,scale = describe(obs,pending,t,care,menu,prices,style)
    events.update(paired_menus=1,paired_actions=len(menu),joint_tests=sum(x>0 for x in possible))
    if model is None:
        delta = [-method.joint*x for x in possible]
    else:
        events['scored'] += len(ids)
        delta = [scale*float(x)*method.strength for x in model(rows)]
        if method.scramble:
            rng.shuffle(delta)
    if method.flexible_only and not any(v[STRUCT+1] for v in rows):
        events['deferred'] += 1
        return
    if method.margin>0.:
        benefit = max(prices[0]-p+delta[0]-d for p,d in zip(prices,delta))
        if benefit<=method.margin*scale:
            events['deferred'] += 1
            return
    for pos,k in enumerate(ids[1:],1):
        h,_,fee = cost[k]
        cost[k] = h,h+(delta[pos]-delta[0]),fee
    return ids,rows,scale,prices,method.margin


def evidence(context,left,right):
    ids,rows,scale,prices,margin = context
    inputs = np.asarray(rows,dtype='<f4')
    pair = [ids.index(j) if j in ids else -1 for j in (left,right)]
    return dict(pair=pair,scale=scale,prior=prices,margin=margin,features=b64encode(inputs.tobytes()).decode('ascii'))
