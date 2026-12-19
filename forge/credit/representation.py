"""Sign-sensitive bidirectional area model on a flat AND-inverter DAG.

Training features require only a proposal graph. Mapped wires, their
correspondences and timing are exclusively supervision.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def describe(g):
    m=len(g.gates);start=g.n+1
    if m<=start:raise ValueError('no combinational gates')
    # Record all vertices, including primary inputs. Inverted inputs may
    # cost a real inverter and high fanout can dominate delay.
    edges=np.zeros((m,2),dtype=np.int64)
    edges[start:]=np.asarray(g.gates[start:])
    leaf=edges>>1
    a,b=leaf.T
    refs=np.bincount(np.r_[edges[start:].flatten(),g.out],minlength=2*m).reshape(m,2)
    fan=refs.sum(1)
    sinks=np.bincount(np.array(g.out)>>1,minlength=m)
    height=np.zeros(m,np.int64)
    height_v=[0]*m
    for j in range(m-1,start-1,-1):
        p,q=g.gates[j]
        v=height_v[j]+1
        if v>height_v[p>>1]:height_v[p>>1]=v
        if v>height_v[q>>1]:height_v[q>>1]=v
    height[:]=height_v
    depth=np.asarray(g.level)
    top=max(1,int(depth.max()))
    terms=(np.arange(m)>=start)
    primary=~terms
    peak=np.maximum(0,top-height-depth)
    # Recognize complementary grandchildren via edge literals. Never use
    # source signal names, task ID, benchmark identity or port vocabulary.
    co=edges[a][:,:,None]^edges[b][:,None,:]
    pairs=(co==1).sum((1,2))*terms[a]*terms[b]
    two=(edges&1).sum(1)
    exclusive=(pairs==2)&(two==2)
    select=(pairs==1)&(two==2)
    motifs=np.column_stack((exclusive,select,terms&(two==0),terms&(two==1),
                            terms&(two==2)&(pairs==0),primary))
    childtypes=motifs[a].astype(np.float32)+motifs[b]
    childtypes[primary]=0
    aliases=np.zeros(m)
    np.add.at(aliases,leaf[exclusive|select].flatten(),1.)
    critical=(peak==0)
    count=np.bincount(depth[critical],minlength=top+1)
    # Average per level on the structural critical paths. The model learns
    # residual delays from pin loads, reconvergence, polarity and use.
    route=critical/np.maximum(count[depth],1.)
    signals=np.column_stack([motifs,childtypes,terms,fan==0,fan==1,fan==2,fan>=3,
        refs[:,0]==0,refs[:,1]==0,(refs[:,0]*refs[:,1])>0,sinks>0,aliases>0,
        np.log1p(fan)/3,np.minimum(fan/10,2),np.log1p(refs[:,0])/3,np.log1p(refs[:,1])/3,
        1/np.maximum(fan,1),np.log1p(sinks)/3,critical,peak==1,1/(1+peak),depth/top,height/top,
        depth==1,height==1,np.log1p(depth)/3,np.log1p(height)/3,
        terms*np.minimum(3,np.abs(depth[a]-depth[b])/5),
        terms*((fan[a]==1).astype(float)+(fan[b]==1)),terms*np.log1p(np.maximum(fan[a],fan[b]))/4,
        terms*(pairs>0),terms*(two/2)])
    if signals.shape[-1]!=DIM:raise ValueError(signals.shape)
    return signals.astype(np.float32),edges,(route.astype(np.float32)),(fan>0).astype(np.float32)

DIM=42
def join(items):
    features,edges,critical,active=zip(*items)
    sizes=[len(x) for x in edges]
    start=np.cumsum([0]+sizes[:-1])
    ids=np.repeat(np.arange(len(items)),sizes)
    body=np.concatenate(edges)+np.repeat(start,sizes)[:,None]*2
    # Keep index 0 in each graph a harmless constant. Zero its outgoing
    # messages to prevent unused ports from affecting real logic.
    return tuple(torch.from_numpy(z) for z in (
        np.concatenate(features),body>>1,(1.-2.*(body&1)).astype(np.float32),
        np.concatenate(critical),np.concatenate(active),ids))

class Step(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.forward_msg=nn.Linear(h,h,bias=False)
        self.reverse_msg=nn.Linear(h,h//2,bias=False)
        self.update=nn.Sequential(nn.Linear(h*3,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h))

    def forward(self,h,leaf,phase,x):
        w=self.forward_msg(h)
        a,b=leaf.unbind(1)
        p,q=phase.unbind(1)
        u,v=w.chunk(2,-1)
        down=torch.cat([u[a]+u[b],v[a]*p[:,None]+v[b]*q[:,None]],1)
        down=down*x[:,12:13]
        r=self.reverse_msg(h)*x[:,12:13]
        faninv=x[:,26:27]
        up0=r.new_zeros(r.shape).index_add_(0,a,r).index_add_(0,b,r)
        up1=r.new_zeros(r.shape).index_add_(0,a,r*p[:,None]).index_add_(0,b,r*q[:,None])
        up=torch.cat([up0,up1],-1)*faninv
        return F.silu(h+.4*self.update(torch.cat([h,up,down],dim=-1)))

class Credit(nn.Module):
    def __init__(self,h=32,depth=2):
        super().__init__()
        self.enc=nn.Linear(DIM,h)
        self.steps=nn.ModuleList([Step(h) for _ in range(depth)])
        self.head=nn.Sequential(nn.Linear(h+DIM,h),nn.SiLU(),nn.Linear(h,2))
        self.log_intercept=nn.Parameter(torch.zeros(()))
        self.load=nn.Linear(h,1)

    def forward(self,x,leaf,phase,crit,active,group):
        count=int(group[-1])+1
        def total(u):
            return u.new_zeros(count).index_add_(0,group,u)
        h=F.silu(self.enc(x))
        for layer in self.steps:h=layer(h,leaf,phase,x)
        u,v=self.head(torch.cat([x,h],-1)).unbind(1)
        prices=F.softplus(u+.2-3*(1-x[:,12]))*active
        # Use both critical levels and a circuit-wide nonlinear high-load term.
        strain=self.load(h).squeeze(1)*active
        peak=strain.new_zeros(count).scatter_reduce_(0,group,strain,reduce='amax',include_self=True)
        arrival=.095*F.softplus(self.log_intercept)+.052*total(F.softplus(v)*crit)+.066*peak
        return total(prices),arrival,prices
