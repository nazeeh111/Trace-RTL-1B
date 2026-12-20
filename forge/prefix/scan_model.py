"""Circuit cost model over prefix endpoints with performance feedback.

At each position aggregate the new Boolean gates needed to generate
that output, preserving reuse by earlier outputs. Also pass messages
along the learned carry paths, including reverse demand. No per-design
map, library allocation, name or generator family is an input.
"""
from scan import ROOT,Path,stamp,digest,sys,math,RAILS
import numpy as np
sys.path.append(str(ROOT/'recover'))
from package import read,store,sha,torch,quantize_model
from torch import nn
from torch.nn import functional as F

KIND='scan-arrival-v1'
STRUCT=28
DIM=48
def signature():
    return digest(Path(__file__).read_bytes()+stamp().encode())

def describe(g,plan):
    n=len(plan)
    if len(g.out) not in (n,n+1):raise ValueError('output grouping')
    counts=[0]*len(g.gates)
    for a,b in g.gates[g.n+1:]:
        counts[a>>1]+=1
        counts[b>>1]+=1
    for x in g.out:counts[x>>1]+=1
    visited=set()
    features=[];prior=[];fan=[0]*(n+1);h=[0]
    for i,(d,u,v,r) in enumerate(plan,1):
        fan[i-d]+=1
        h.append(max(h[i-d],2*(d-1).bit_length())+2)
    total=0;maximum=0
    for i,(d,u,v,r) in enumerate(plan,1):
        p=i-d
        prior.append(p)
        context=[math.log1p(n),i/n,1/i,1/(n+1-i),math.log(d),d/i,float(d==1),
            float(p==0),math.log1p(fan[p]),math.log1p(fan[i]),math.log1p(h[p]),math.log1p(h[i]),
            float(u==v),float(i>1 and plan[i-2][1]==u)]
        context.extend(float(x==j) for x,m in [(u,RAILS),(v,RAILS),(r,4)] for j in range(m))
        pins=g.out[i-1:] if i==n else g.out[i-1:i]
        level=max(g.level[x>>1] for x in pins)
        stack=[x>>1 for x in pins]
        size=edges=inv=phase=balance=shared=references=inner=leaves=reused=loads=peaks=0
        while stack:
            z=stack.pop()
            if z<=g.n:
                leaves+=1
                continue
            if z in visited:
                reused+=1
                continue
            visited.add(z)
            size+=1
            a,b=g.gates[z]
            aa=a>>1;bb=b>>1
            edges+=(aa>g.n)+(bb>g.n)
            inv+=(a&1)+(b&1)
            phase+=int((a^b)&1)
            balance+=int(abs(g.level[aa]-g.level[bb])<=1)
            shared+=int(counts[z]>1)
            loads+=counts[z]
            peaks=max(peaks,counts[z])
            references+=int(counts[aa]>1)+int(counts[bb]>1)
            inner+=int(aa>g.n and bb>g.n)
            stack.extend((aa,bb))
        total+=size
        maximum=max(maximum,level)
        s=max(size,1)
        extra=[size/10,edges/s,inv/s,phase/s,balance/s,shared/s,references/s,inner/s,leaves/s,
               reused/s,math.log1p(loads),math.log1p(peaks),total/i,
               math.log1p(level),level/20,level/(maximum or 1),maximum/20,
               float(pins[0]&1),float(len(pins)>1),g.n/n]
        if len(context)!=STRUCT or len(extra)!=DIM-STRUCT:raise ValueError('dimension')
        features.append(context+extra)
    if total!=len(g.gates)-g.n-1:raise ArithmeticError('unpruned graph')
    return np.asarray(features,np.float32),np.asarray(prior,np.int64)

def pack(rows):
    length=max(len(x) for x,p in rows)
    data=np.zeros((len(rows),length,DIM),np.float32)
    prior=np.zeros((len(rows),length),np.int64)
    valid=np.zeros((len(rows),length),np.bool_)
    for j,(x,p) in enumerate(rows):
        n=len(p)
        prior[j,:n]=p
        data[j,:n]=x
        valid[j,:n]=True
    return tuple(torch.from_numpy(x) for x in (data,prior,valid))

class Exchange(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.propose=nn.Sequential(nn.Linear(5*width,2*width),nn.SiLU(),nn.Linear(2*width,width))
        self.norm=nn.LayerNorm(width)
    def forward(self,state,link,keep,local):
        present=state*keep
        zero=torch.zeros_like(present[:,:1])
        if local:
            parts=[present]*5
        else:
            shift=torch.cat((zero,present),1)
            earlier=shift.gather(1,link)
            group=torch.zeros_like(shift).scatter_add_(1,link,present)
            parts=[present,shift[:,:-1],torch.cat((present[:,1:],zero),1),earlier,group[:,1:]]
        return self.norm(state+self.propose(torch.cat(parts,-1)))

class Network(nn.Module):
    def __init__(self,width=32,layers=2,mode='joint'):
        super().__init__()
        if not 12<=width<=96 or not 1<=layers<=5 or mode not in ('joint','local','shape','area','shuffle','aig'):
            raise ValueError('architecture')
        self.mode=mode
        self.register_buffer('center',torch.zeros(DIM))
        self.register_buffer('spread',torch.ones(DIM))
        self.input=nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList(Exchange(width) for _ in range(layers))
        self.output=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
    def calibrate(self,samples):
        self.center.copy_(samples.mean(0))
        self.spread.copy_(samples.std(0,unbiased=False).clamp_min(.05))
    def forward(self,x,parents,valid,mask=False):
        data=((x-self.center)/self.spread).clamp(-5.,5.)
        if self.mode=='shape':data[...,STRUCT:]=0.
        if self.mode=='aig':data[...,4:STRUCT]=0.
        state=self.input(data)
        keep=valid[:,:,None].float()
        link=parents.unsqueeze(-1).expand_as(state)
        for layer in self.blocks:
            state=layer(state,link,keep,mask or self.mode in ('local','aig'))
        z=self.output(state)
        area=(F.softplus(z[...,0]+.14)*valid).sum(1)*8.
        # Smooth maximum across endpoint estimates. A graph with
        # additional internal sharing has different fanout features.
        endpoint=F.softplus(z[...,1]+.1)
        delay=(endpoint*20.).masked_fill(~valid,-torch.inf).logsumexp(1)/20.
        return torch.stack((area,delay),-1)

class Policy:
    def __init__(self,path,q8=False,mask=False):
        info,w=read(path)
        if info['kind']!=KIND or info['features']!=signature():raise ValueError('scan weights')
        model=Network(**info['config'])
        model.load_state_dict(w)
        self.net=quantize_model(model) if q8 else model.eval()
        self.mask=mask
    @torch.inference_mode()
    def batch(self,observations):
        v=self.net(*pack(observations),self.mask).numpy().astype(np.float64)
        if not np.isfinite(v).all() or (v<=0).any():raise ArithmeticError('cost')
        return v
