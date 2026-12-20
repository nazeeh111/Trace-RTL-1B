"""Predict mapped area differences by simulating interventions on each signal.

In a small cut, toggling one node over every input at once gives its
observable effect, even through reconvergence. Neither the technology map
of a candidate nor an identifier of its parent is an input to the model.
"""
from specification import ROOT,axes
import sys,math
from pathlib import Path
for folder in ('phase','choice'):
    if str(ROOT/folder) not in sys.path:sys.path.append(str(ROOT/folder))
from virtual import coverage,describe,sha,LIB_HASH
from representation import DIM,Step,join
from unify import typed_prices
from package import read,quantize_model
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KIND='intervention-value-v1'
INFLUENCE=16
DIMENSION=DIM+32+3+INFLUENCE

def fingerprint():
    files=[Path(__file__),ROOT/'phase/virtual.py',ROOT/'phase/cover.cpp',ROOT/'credit/representation.py',
           ROOT/'choice/unify.py',ROOT/'relation/specification.py']
    return sha(b''.join(f.read_bytes() for f in files)+LIB_HASH.encode())

def responses(g):
    """Exact node toggles, represented by indicators of changed sink bits."""
    if not 1<=g.n<=8 or not g.out:raise ValueError('cut boundary')
    m,x=axes(g.n)
    start=g.n+1
    values=[0,*x]
    def read(v):return values[v>>1]^(m if v&1 else 0)
    for a,b in g.gates[start:]:values.append(read(a)&read(b))
    goals=[read(v) for v in g.out]
    for j in range(len(values)):
        saved=values
        values=saved[:j]+[saved[j]^m]+saved[j+1:]
        for i in range(max(start,j+1),len(g.gates)):
            a,b=g.gates[i]
            values[i]=read(a)&read(b)
        yield saved[j],tuple(before^read(v) for v,before in zip(g.out,goals)),goals,m
        values=saved

def intervention(g):
    rows=[]
    for signal,observed,goals,m in responses(g):
        any_change=more=rise=fall=0
        hits=total=peak=0
        for mask,goal in zip(observed,goals,strict=True):
            more|=any_change&mask
            any_change|=mask
            rise|=mask&~goal
            fall|=mask&goal
            n=mask.bit_count()
            total+=n
            peak=max(peak,n)
            hits+=int(n>0)
        r=m.bit_count();w=len(goals)
        count=any_change.bit_count()
        pos=(signal&any_change).bit_count()
        rows.append([signal.bit_count()/r,count/r,more.bit_count()/r,total/(r*w),peak/r,
                     (rise&fall).bit_count()/r,rise.bit_count()/r,fall.bit_count()/r,
                     pos/r,(count-pos)/r,pos/max(1,count),hits/w,
                     float(any_change==0),float(any_change==m),float(hits>1),float(hits==1)])
    return np.asarray(rows,dtype=np.float32)

def features(g):
    x,e,crit,active=describe(g)
    lab,_=coverage(g)
    prices=np.asarray(typed_prices(g),np.float32)
    wgt=lab[:,:,0].sum(1)
    prior=.55*wgt+.45*prices
    vals=np.column_stack((x,lab.reshape(len(e),-1),wgt,prices,prior,intervention(g)))
    if vals.shape!=(len(e),DIMENSION) or not np.isfinite(vals).all():raise ArithmeticError('features')
    return vals,e,crit,active

class Value(nn.Module):
    def __init__(self,width=24,steps=2,mode='effect'):
        super().__init__()
        if mode not in ('effect','structure','regression','nominal','shuffle'):raise ValueError('mode')
        if not 8<=width<=128 or width%2 or not 0<=steps<=4:raise ValueError('dimensions')
        self.mode=mode
        self.embed=nn.Sequential(nn.Linear(DIMENSION,width),nn.SiLU())
        self.blocks=nn.ModuleList(Step(width) for _ in range(steps))
        self.read=nn.Sequential(nn.Linear(DIMENSION+width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x,leaf,phase,crit,active,group,mask=False):
        if mask or self.mode=='structure':
            x=torch.cat([x[:,:-INFLUENCE],torch.zeros_like(x[:,-INFLUENCE:])],-1)
        h=self.embed(x)
        for block in self.blocks:h=block(h,leaf,phase,x)
        z=self.read(torch.cat([h,x],1)).squeeze(1)
        prior=x[:,DIMENSION-INFLUENCE-1]
        # Learn a bounded, positive residual at each node, including inputs.
        weight=(prior+.045)*torch.exp(2.25*torch.tanh(z*.5))*active
        area=weight.new_zeros(int(group[-1])+1).index_add_(0,group,weight)
        return area,weight

class Score:
    def __init__(self,path,q8=False,mask=False):
        meta,state=read(path)
        if meta.get('kind')!=KIND or meta.get('features')!=fingerprint():
            raise ValueError('intervention value weights')
        model=Value(**meta['config'])
        model.load_state_dict(state)
        self.model=quantize_model(model) if q8 else model.eval()
        self.mask=mask

    @torch.inference_mode()
    def batch(self,graphs):
        if not graphs:return []
        area,weight=self.model(*join([features(g) for g in graphs]),mask=self.mask)
        if not torch.isfinite(area).all() or not (area>0).all():raise ArithmeticError('invalid area')
        return area.tolist()

def costs(graphs,method):
    if method=='typed':return [sum(typed_prices(g)) for g in graphs]
    if method=='nodes':return [g.score()[0] for g in graphs]
    if method=='virtual':return [float(coverage(g)[0][:,:,0].sum()) for g in graphs]
    if method=='blend':
        return [.55*a+.45*b for a,b in zip(costs(graphs,'virtual'),costs(graphs,'typed'),strict=True)]
    return method.batch(graphs)
