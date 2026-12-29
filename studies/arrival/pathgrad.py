"""Differentiate the contribution of every gate to end-to-end timing.

The reverse signal is the marginal probability that each gate lies on a
path, under a Gibbs distribution whose energy is minus learned delay.
Criticality is global. A node reached by several nearly critical paths
receives their combined gradient. Implemented as two linear-time sweeps.
"""
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch,ctypes as C
import argparse,hashlib
HERE=Path(__file__).resolve().parent
DIM=44


def code():
    return hashlib.sha256(Path(__file__).read_bytes()+(HERE/'path.cpp').read_bytes()).hexdigest()


def check(x,note):
    if not x:raise ValueError(note)


@lru_cache(1)
def native():
    q=C.CDLL(str(HERE/'_path.so'))
    q.features.argtypes=[C.c_int]*2+[C.c_void_p]*2
    q.sweep.argtypes=[C.c_int]*3+[C.c_float]+[C.c_void_p]*7
    q.features.restype=q.sweep.restype=C.c_int
    return q


def fields(s,m):
    n=len(s)
    check(s.dtype==np.int32 and s.shape==(n,4) and s.flags.c_contiguous,'descriptor')
    feat=np.empty((n,DIM),np.float32)
    check(native().features(n,m,s.ctypes.data,feat.ctypes.data)==0,'bad graph')
    link=s[:,:3].copy()
    link[:,:2]>>=1
    link[:m+1,:2]=-1
    link[:,2]=np.any(s[:,2:]!=0,axis=-1)
    return feat,link


def features(g):
    g=g.prune()
    m=g.n
    n=len(g.gates)
    s=np.zeros((n,4),np.int32)
    if n>m+1:s[m+1:,:2]=g.gates[m+1:]
    pins=np.asarray(g.out,np.int32)
    check(len(pins) and pins.min()>=0 and pins.max()<2*n,'outputs')
    np.add.at(s,(pins>>1,2+(pins&1)),1)
    return fields(s,m)


@dataclass
class Pack:
    x:torch.Tensor
    ids:torch.Tensor
    edges:torch.Tensor
    ends:torch.Tensor


def pack(rows):
    sizes=np.array([len(v) for v,e in rows],np.int32)
    ends=np.cumsum(sizes,dtype=np.int32)
    ids=np.repeat(np.arange(len(rows),dtype=np.int64),sizes)
    links=np.concatenate([e for v,e in rows])
    leaves=links[:,0]<0
    links[:,:2]+=(ends-sizes)[ids,None]
    links[leaves,:2]=-1
    data=np.concatenate([v for v,e in rows])
    return Pack(*map(torch.from_numpy,(data,ids,links,ends)))


class Critical(torch.autograd.Function):
    @staticmethod
    def forward(ctx,cost,batch,tau):
        n,channels=cost.shape
        edges,ends,ids=batch.edges,batch.ends,batch.ids
        graphs=len(ends)
        cost=cost.contiguous()
        check(cost.dtype==torch.float32 and edges.shape==(n,3) and ends.shape==(graphs,) and
              edges.dtype==ends.dtype==torch.int32 and ids.shape==(n,) and ids.dtype==torch.int64 and
              all(t.device.type=='cpu' and t.is_contiguous() for t in (cost,edges,ends,ids)),'timing storage')
        pred=torch.empty((graphs,channels),dtype=torch.float32)
        gates=torch.empty_like(cost)
        prob=torch.empty_like(cost)
        time=torch.empty_like(cost)
        args=(ends,edges,cost,gates,time,prob,pred)
        answer=native().sweep(n,graphs,channels,float(tau),*(x.data_ptr() for x in args))
        check(answer==0,'timing sweep failed '+str(answer))
        ctx.save_for_backward(prob,ids)
        return pred

    @staticmethod
    def backward(ctx,grad):
        prob,ids=ctx.saved_tensors
        return prob*grad.index_select(0,ids),None,None


def brute(x,batch,tau):
    # Independent exhaustive path enumeration. Do not rely on the
    # forward DP or backward recurrence of the production kernel.
    prices=[]
    begin=0
    for stop in batch.ends.tolist():
        paths={}
        totals=[]
        for i in range(begin,stop):
            a,b,out=batch.edges[i].tolist()
            paths[i]=[x[i]] if a==-1 else [v+x[i] for v in paths[a]+paths[b]]
            if out:totals.extend(paths[i])
        prices.append(tau*torch.logsumexp(torch.stack(totals)/tau,dim=0))
        begin=stop
    return torch.stack(prices)


def test(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    error=deviation=0
    nodes=0
    for _ in range(a.count):
        rows=[]
        for j in range(6):
            m=3+j%2
            n=m+2+int(rng.integers(1,12))
            s=np.zeros((n,4),np.int32)
            for i in range(m+1,n):
                s[i,:2]=2*rng.choice(np.arange(1,i),2,replace=False)+rng.integers(2,size=2)
            s[n-1,3]=s[m+2,2]=1
            feat,link=fields(s,m)
            check(np.isfinite(feat).all() and (feat[m+1:,20]==1).all(),'cut coverage')
            rows.append((feat,link))
        batch=pack(rows)
        x=torch.rand((len(batch.x),4))*.28
        x.requires_grad_(True)
        w=torch.randn((len(rows),4))
        tau=float(rng.choice([.005,.017,.06]))
        u=brute(x.double(),batch,tau)
        v=Critical.apply(x,batch,tau)
        p=torch.autograd.grad((u*w).sum(),x)[0]
        q=torch.autograd.grad((v*w).sum(),x)[0]
        with torch.no_grad():
            error=max(error,(u-v).abs().max().item())
            deviation=max(deviation,(p-q).abs().max().item())
        nodes+=x.numel()
    check(error<1e-5 and deviation<5e-5,'critical path mismatch')
    print(dict(values=nodes,circuits=a.count*6,max_abs=error,gradient=deviation))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=9241)
    p.add_argument('--count',type=int,default=96)
    test(p.parse_args())
