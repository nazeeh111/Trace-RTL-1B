"""Set prediction on truth rows for beyond-root circuit construction.

Inputs are only the current joint relation, its operands and optionally
a single frozen sparse-network call. No teacher path, area, expert ID,
row index, graph size, source seed or family is a decoder input.
"""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

K=9
D=48
PROPOSALS=12
MAX_N=12
HERE=Path(__file__).resolve().parent


@lru_cache(1)
def aligner():
    dll=C.CDLL(str(HERE/'_align.so'))
    dll.align_rows.argtypes=[C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p]
    dll.align_rows.restype=C.c_int
    return dll


def require(test,msg):
    if not test:raise ValueError(msg)


def match(cost,count):
    b,k,n=cost.shape
    require(0<b<=65536 and 0<k==n<=10 and count.shape==(b,) and cost.device.type=='cpu'
            and count.device.type=='cpu' and count.dtype in (torch.int32,torch.int64)
            and bool((count>=0).all() and (count<=k).all()),'match contract')
    v=cost.detach().float().contiguous()
    c=count.int().contiguous()
    result=torch.empty((b,k),dtype=torch.int32)
    status=aligner().align_rows(b,k,v.data_ptr(),c.data_ptr(),result.data_ptr())
    require(status==1,'assignment failure '+str(status))
    return result.long()


@lru_cache(12)
def tables(n):
    require(2<=n<=MAX_N,'arity')
    return torch.tensor([(i,j,k) for i in range(n) for j in range(i+1,n)
                          for k in range(5)],dtype=torch.long)


def propose(x,rank):
    # Rows use 1 for true and -1 for false. Anchor a subset of the
    # unordered predictions in the highest scoring signed gate functions.
    b,m,n=x.shape
    a=rank.reshape(b,-1,4).float().amax(-1)
    require(a.shape==(b,len(tables(n))),'prior')
    k=min(PROPOSALS,a.size(1))
    order=torch.argsort(a,dim=1,descending=True,stable=True)[:,:k]
    strength=a.gather(1,order)
    g=tables(n)[order]
    l,r,t=g.unbind(2)
    z=x.transpose(1,2)
    left=z.gather(1,l[:,:,None].expand(-1,-1,m))
    right=z.gather(1,r[:,:,None].expand(-1,-1,m))
    mask=(t==4).unsqueeze(2)
    pos=(1.-2.*(t&1).float()).unsqueeze(2)
    neg=(1.-2.*((t>>1)&1).float()).unsqueeze(2)
    h=torch.where(mask,-left*right,torch.minimum(left*pos,right*neg))
    valid=(strength>-4096).float()
    u=h*valid[:,:,None]
    prob=(strength/192.).exp()*valid
    pad=(0,0,0,PROPOSALS-k)
    return F.pad(u,pad).transpose(1,2),F.pad(u*prob[:,:,None],pad).transpose(1,2)


def literals(x):
    # Index 2*i refers to uncomplemented operand i.
    return .5*(1+torch.stack((x,-x),3).flatten(2))


class Relay(nn.Module):
    """Exchange messages between signed ports and the rows that satisfy them."""
    def __init__(self,d):
        super().__init__()
        self.source=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,d))
        self.receive=nn.Sequential(nn.LayerNorm(3*d),nn.Linear(3*d,2*d),nn.SiLU(),nn.Linear(2*d,d))

    def forward(self,rows,ports,take,give):
        port=ports+self.source(torch.cat([ports,give@rows],2))
        u=take@port
        g=rows.mean(1,keepdim=True).expand_as(rows)
        return rows+self.receive(torch.cat([rows,u,g],2)),port


class Blueprint(nn.Module):
    def __init__(self,width=56,layers=2,trunk='full'):
        super().__init__()
        require(trunk in ('full','scores','context','none') and 16<=width<=192 and 0<=layers<=6,'configuration')
        self.spec=dict(width=width,layers=layers,trunk=trunk)
        d=width
        self.z=nn.LayerNorm(D,elementwise_affine=False)
        self.port=nn.Sequential(nn.Linear(D+5,d),nn.SiLU(),nn.Linear(d,d))
        self.row=nn.Sequential(nn.Linear(4+PROPOSALS*2+d+MAX_N,d),nn.SiLU(),nn.Linear(d,d))
        self.layers=nn.ModuleList(Relay(d) for _ in range(layers))
        self.finish=nn.LayerNorm(d)
        self.lines=nn.Linear(d,2*K)
        self.gates=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,K))

    def forward(self,x,y,z,rank):
        b,m,n=x.shape
        assert z.shape==(b,2*n,D) and rank.shape==(b,10*n*(n-1)) and y.shape==(b,m,4)
        mode=self.spec['trunk']
        l=literals(x)
        den=l.sum(1)[:,:,None]
        give=l.transpose(1,2)/den.clamp_min(1)
        take=l/math.sqrt(n)
        context=self.z(z.float()) if mode in ('full','context') else torch.zeros_like(z,dtype=x.dtype)
        port=self.port(torch.cat((context,give@y,den/m),2))
        if mode in ('full','scores'):
            u,v=propose(x,rank)
        else:
            u=v=x.new_zeros(b,m,PROPOSALS)
        # The positional basis resolves exact automorphisms among
        # indistinguishable port summaries. Rows are never ordered.
        h=self.row(torch.cat([y,u,v,take@port,F.pad(x,(0,MAX_N-n))],-1))
        for layer in self.layers:h,port=layer(h,port,take,give)
        h=self.finish(h)
        truth,sense=self.lines(h).transpose(1,2).chunk(2,dim=1)
        include=self.gates(torch.cat((h.mean(1),h.amax(1)),1))
        return truth,sense,include


def objective(outputs,target,care,count,feedback=True):
    """Bipartite loss, minimizing over both wire phase and permutation.

    Matching never uses the predicted partition functions at test time.
    Exact refuting rows increase the training weight of mistakes at that
    location. A separate head predicts sensitivity for inference.
    """
    truth,sense,occ=outputs
    b,k,m=target.shape
    require(truth.shape==sense.shape==care.shape==target.shape and occ.shape==(b,k),'target shape')
    weight=1+2*care if feedback else torch.ones_like(care)
    norm=(weight/weight.sum(2,keepdim=True)).transpose(1,2)
    mean=(F.softplus(truth)-.5*truth)@norm
    signed=.5*truth@(norm*target.transpose(1,2))
    distance=mean-signed.abs()
    if feedback:
        predict=F.softplus(sense).mean(2,keepdim=True)-(sense@care.transpose(1,2))/m
        distance=distance+.25*predict
    cost=distance-.18*occ.unsqueeze(-1)
    assignment=match(cost,count)
    active=assignment.ge(0)
    index=assignment.clamp_min(0)
    col=torch.arange(k)
    ix=torch.arange(b)[:,None]
    path=(distance[ix,index,col]*active).sum(1)
    used=torch.zeros_like(occ).scatter_add_(1,index,active.float())
    omit=F.binary_cross_entropy_with_logits(occ,used,reduction='none').sum(1)
    loss=((path+.18*omit)/k).mean()
    with torch.no_grad():
        selected=truth[ix,index,:].sign().masked_fill(truth[ix,index,:]==0,1)
        wrong=(selected!=target).sum(2)
        error=torch.minimum(wrong,m-wrong)
        present=occ[ix,index]>0
        # Continuous training error is computed under the chosen
        # assignment. Exact set recall below does not use this assignment.
        h=(truth>=0).float()*2-1
        equal=(h@target.transpose(1,2)).abs()==m
        retained=(occ>0)
        hit=(equal&retained.unsqueeze(2)).any(1)&active
        false=(~(equal&active.unsqueeze(1)).any(2))&retained
        stats=torch.stack([active.sum(),hit.sum(),(error*active).sum(),(active.sum()*m),
                         retained.sum(),false.sum(),((active==hit).all(1)&(~false).all(1)).sum(),
                         (active&~present).sum(),active.size(0)*loss.detach()]).double()
    return loss,stats


def unit():
    import itertools
    torch.set_num_threads(1)
    torch.manual_seed(7804)
    for k in (1,2,3,6,9):
        b=13
        q=torch.randn(b,k,k)
        q[0]=0
        lengths=torch.arange(b)%(k+1)
        assign=match(q,lengths)
        for j,count in enumerate(lengths.tolist()):
            def score(p):return sum(float(q[j,t,v]) for v,t in enumerate(p))
            ids=assign[j,:count].tolist()
            require(len(set(ids))==count and all(0<=i<k for i in ids) and
                    (assign[j,count:]==-1).all(),'invalid assignment')
            if k<=6:
                best=min(score(p) for p in itertools.permutations(range(k),count))
                require(abs(score(ids)-best)<1.e-6,'assignment suboptimal')
    for n in (2,4,8,12):
        b,m=7,28
        x=(torch.randint(2,(b,m,n))*2.-1)
        y=(torch.randint(2,(b,m,4))*2.-1)
        z=torch.randn(b,2*n,D)
        rank=-torch.randint(20,(b,n*(n-1)*10))
        a,sc=propose(x,rank)
        require(a.shape==sc.shape==(b,m,PROPOSALS),'candidate features')
        net=Blueprint()
        t=torch.randint(2,(b,K,m))*2.-1
        witness=torch.randint(2,(b,K,m)).float()
        count=torch.tensor([0,1,2,3,4,5,K])
        row=torch.randperm(m)
        outputs=net(x,y,z,rank)
        loss,measures=objective(outputs,t,witness,count)
        require(torch.isfinite(loss) and measures[0]==count.sum(),'invalid training loss')
        permuted=net(x[:,row],y[:,row],z,rank)
        require(all(torch.allclose(old[...,row] if v<2 else old,new,rtol=1.e-5,atol=3.e-6)
                    for v,(old,new) in enumerate(zip(outputs,permuted))),'row dependence')
        p=torch.stack([torch.cat((torch.randperm(c),torch.arange(c,K))) for c in count])
        ii=torch.arange(b)[:,None]
        phase=torch.randint(2,(b,K,1))*2.-1
        other,_=objective(permuted,(t[ii,p]*phase)[:,:,row],witness[ii,p][:,:,row],count)
        require(torch.allclose(loss,other,atol=1.e-6),'phase or order dependence')
        loss.backward()
        require(all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters()),'gradient')
    print('checked',sum(p.numel() for p in net.parameters()),float(loss.detach()))


if __name__=='__main__':unit()
