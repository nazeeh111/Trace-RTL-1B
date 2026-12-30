"""Estimate the isolated price of a new hidden truth function.

The network is queried for unexplored functions, before they have gate
implementations. Inputs are cheap tree estimates and residual geometry
under literal and two-input predictors. No previously mapped value for
the function is looked up.
"""
from itertools import combinations
from math import log1p, log, exp
from pathlib import Path
import json
import numpy as np
from domain import axes, checked, sha
from hand import Costs, Grammar


def describe(costs,t):
    g = costs.g
    m,pins = g.m,g.pins
    n = len(g.support(t))
    checked(n>=4,'small cone')
    count = 1<<g.n
    size = 1<<n
    cols = g.support(t)
    pivots = [pins[i] for i in cols]
    one = t.bit_count()
    few = min(one,count-one)
    tree = costs.tree(t)
    edges = costs.nonlinear(t)
    full = .5*(tree+edges)
    cofs,prices,deltas,bias,arity,sign = [],[],[],[],[],[]
    for i,p in zip(cols,pivots,strict=True):
        a,b = g.cof(t,i)
        cofs.append((a,b))
        u,v = g.norm(a),g.norm(b)
        prices.append(costs.tree(u)+(costs.tree(v) if v!=u else 0.))
        arity.append(len(g.support(u))+len(g.support(v)))
        d = a^b
        deltas.append(d.bit_count()/count)
        sign.append(not (a&~b) or not (b&~a))
        bias.append(abs(a.bit_count()-b.bit_count())/count)
    def moments(nums):
        return (min(nums),max(nums),sum(nums)/len(nums))
    nominal = [n/7.,log1p(tree),log1p(edges),edges/tree]
    nominal += moments([x/tree for x in prices])
    nominal += moments([x/(2*n) for x in arity])
    errors = [2.*few/count,*moments(deltas),*moments(bias),sum(sign)/n]
    # Four assignments per pair partition all rows into constant,
    # singleton/complement, literal or diagonal/XOR restrictions.
    shape = []
    xerr = []
    aerr = []
    implies = []
    pair_factors = []
    for u,v in combinations(range(n),2):
        i,j = cols[u],cols[v]
        a,b = cofs[u]
        lo,hi = g.cof(a,j)
        left,right = g.cof(b,j)
        singleton = lo^hi^left^right
        parity = (lo^hi)&(lo^left)&~(lo^right)
        same = m^((lo^hi)|(lo^left)|(lo^right))
        shape.append(tuple(q.bit_count()/count for q in (same,singleton,parity)))
        x,y = pins[i],pins[j]
        delta = (t^x^y).bit_count()
        xerr.append(min(delta,count-delta)/count)
        a,b = x&y, x&~y
        for q in [a,b,y&~x,m^(x|y)]:
            delta = (t^q).bit_count()
            aerr.append(min(delta,count-delta)/count)
            implies.append(not (t&~q) or not (q&~t) or not (q&t) or (q|t)==m)
        pair_factors.append(len({lo,hi,left,right})<=2)
    for vec in zip(*shape):
        errors.extend(moments(vec))
    errors.extend((*moments(xerr),*moments(aerr),sum(implies)/len(implies),
                   sum(pair_factors)/len(pair_factors)))
    checked(len(nominal)==10 and len(errors)==25,'characteristics')
    return nominal+errors,full


class Value:
    def __init__(self,path):
        self.key = sha(Path(path).read_bytes())
        self.cache = {}
        with np.load(path,allow_pickle=False) as file:
            self.header = json.loads(file['header'].tobytes())
            self.center,self.scale = file['normal']
            self.w = [file[f'w{j}'] for j in range(3)]
            self.b = [file[f'b{j}'] for j in range(3)]

    def infer(self,x):
        a = (x-self.center)*self.scale
        for i,(w,b) in enumerate(zip(self.w,self.b)):
            a = a@w+b
            if i<2:
                np.maximum(a,0.,out=a)
        return np.exp(np.clip(a.ravel(),-1.7,.7))

    def fill(self,costs,unknown):
        pending = []
        for h in unknown:
            if h in self.cache:
                continue
            if len(costs.g.support(h))<4:
                self.cache[h] = 1.
            else:
                pending.append(h)
        if pending:
            facts = np.array([describe(costs,h)[0] for h in pending],np.float32)
            vals = self.infer(facts)/.84
            for h,v in zip(pending,vals):
                self.cache[h] = float(v)

    def reset(self):
        self.cache.clear()
