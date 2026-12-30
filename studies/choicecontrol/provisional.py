"""Observe the cost of an unfinished program under one deterministic completion.

For every internal AIG signal, compute all counterexamples to changing
only that signal. Reconvergent fanouts of a wire are flipped together,
in their own copy of the network. These and conventional cut-cover
features can inform a choice earlier in the program.
"""
from math import log1p
from pathlib import Path
import json
import sys
import numpy as np
from domain import axes, REPO, sha, checked

NOMINAL = 35
DYNAMIC = 20
WIDTH = NOMINAL+DYNAMIC
ARCH = (WIDTH,24,12,1)


def probe(graph):
    mask,pins = axes(graph.n)
    n = graph.n
    start = n+1
    count = len(graph.gates)-start
    checked(count>0,'empty graph')
    step = 1<<n
    full = (1<<(count*step))-1
    repeat = full//mask
    true = [0,*pins]
    copies = [v*repeat for v in true]
    def value(w):
        return true[w//2] ^ (mask if w&1 else 0)
    def inverted(w):
        return copies[w//2] ^ (full if w&1 else 0)
    for i,(a,b) in enumerate(graph.gates[start:]):
        true.append(value(a)&value(b))
        copies.append((inverted(a)&inverted(b))^(mask<<(i*step)))
    diff = 0
    for y in graph.out:
        diff |= inverted(y)^(value(y)*repeat)
    care = [(diff>>(i*step))&mask for i in range(count)]
    return true,care


def describe(graph):
    folder = str(REPO/'forge/phase')
    if folder not in sys.path:
        sys.path.append(folder)
    from virtual import coverage
    vals,_ = coverage(graph)
    base = float(vals[:,:,0].sum())
    n = graph.n
    mask,pins = axes(n)
    rows = 1<<n
    count,depth = graph.score()
    start = n+1
    den = 1./count
    truths,cares = probe(graph)
    def wire(w):
        return truths[w//2] ^ (mask if w&1 else 0)
    fanout = [0]*(2*len(graph.gates))
    for w in graph.out:
        fanout[w] += 1
    for a,b in graph.gates[start:]:
        fanout[a] += 1
        fanout[b] += 1
    # Structural counts stay available in the masked model.
    structural = []
    sensitive = []
    for i,(pair,c) in enumerate(zip(graph.gates[start:],cares,strict=True)):
        a,b = pair
        u,v = wire(a),wire(b)
        y = u&v
        x = 2*(start+i)
        pos,neg = fanout[x:x+2]
        load = pos+neg
        p,q = (a//2<=n),(b//2<=n)
        inv = (a&1)+(b&1)
        common = 0
        if not p and not q and inv==2:
            left,right = graph.gates[a//2],graph.gates[b//2]
            common = sum(int((w^1) in right) for w in left)
        delta = abs(graph.level[a//2]-graph.level[b//2])
        structural.append((load>1,load>2,bool(pos and neg),bool(neg and not pos),neg,
                           p+q,p and q,inv,inv==2,common==1,common>1,
                           delta,graph.level[x//2]/depth))
        size = c.bit_count()
        zero = (y&c).bit_count()
        one = size-zero
        first,second = ((u^y)&c).bit_count(),((v^y)&c).bit_count()
        skip = min(zero,one,first,second)
        nearest = skip
        high = c&y
        low = c^high
        active = mandatory = edges = 0
        for j,pin in enumerate(pins):
            off = 1<<j
            active += bool((y^(y<<off))&pin)
            e = (((high<<off)&low)|((low<<off)&high))&pin
            mandatory += bool(e)
            edges += e.bit_count()
            h = ((y^pin)&c).bit_count()
            nearest = min(nearest,h,size-h)
        few = min(zero,one)
        sensitive.append((size/rows,size==0,size==rows,few/rows,zero/rows,one/rows,
                          first/rows,second/rows,skip/rows,nearest/rows,
                          skip==0,nearest==0,min(first,second)==0,
                          active/n,mandatory/n,mandatory==0,active==mandatory,
                          edges/(n*rows),size/rows*(load>1),nearest/rows*(common>0)))
    kept = vals[:,:,1]
    crossed = np.sum(kept[:,0]*kept[:,1])
    sums = np.sum(vals*kept[:,:,None],axis=(0,1))
    head = [log1p(count),log1p(depth),n,len(graph.out),depth*den,
            base*den,float(crossed)*den,float(kept[:,1].sum())*den,
            float(kept[:start].sum())*den]
    head += np.asarray(structural,np.float32).mean(0).tolist()
    head += [float(sums[i])*den for i in (1,3,4,5,6,7,8,9,10,11,12,13,15)]
    tail = np.asarray(sensitive,np.float32).mean(0).tolist()
    checked(len(head)==NOMINAL and len(tail)==DYNAMIC,'provisional input size')
    return head+tail,base,count


class Forecast:
    def __init__(self,path):
        self.key = sha(Path(path).read_bytes())
        with np.load(path,allow_pickle=False) as d:
            self.meta = json.loads(d['header'].tobytes())
            self.normal = d['normal']
            self.params = [(d[f'w{k}'],d[f'b{k}']) for k in range(3)]
        checked(self.normal.shape==(2,WIDTH),'provisional scaling')
        for (w,b),n,m in zip(self.params,ARCH[:-1],ARCH[1:],strict=True):
            checked(w.shape==(n,m) and b.shape==(m,),'provisional shape')

    def __call__(self,values):
        z = (np.asarray(values,np.float32)-self.normal[0])*self.normal[1]
        for k,(w,b) in enumerate(self.params):
            z = z@w+b
            if k<2:
                np.maximum(z,0.,out=z)
        return np.clip(z[:,0],-.8,.8)
