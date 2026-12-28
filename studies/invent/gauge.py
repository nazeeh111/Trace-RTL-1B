"""Conditional circuit generator on a product of binary state encodings.

Swapping both representations of any one mode must only permute scores.
No absolute phase IDs are learned. Predict a discrete energy on all
orientation assignments, followed by operand pointers in a three-output
dataflow. The network sees the unimplemented truth relation alone.
"""
from teach import (vars_,sha,raw,require,WIRES,Path,json,db_open,Mode,score,
                   restore as original,code as labels)
from workloads import invert
from capability import np,ORDERS,itertools
from matrix import outputs
from negotiation import torch,nn,F,read,store,quantized,dynamic,replace
import math


def code():return sha(Path(__file__).read_bytes()+labels().encode())


def digits(x,width):
    return [float(x>>k&1) for k in range(width)]


def describe(r,c,w,m):
    y=[r.origin,r.flag,float(r.transition!=0),float(r.emit>>4!=(r.emit&15)),
       c/(1<<m),min(c,4)*.25,w/32.,m/6.]
    for q in [r.transition,r.emit,r.end]:y+=digits(q,8)
    for a,b in outputs(r):y+=digits(a,4)+digits(b,4)
    return y


FEAT=56


def inputs(values,width):
    n=len(values)
    m=(n-1).bit_length()
    require(n==1<<m,'control bits')
    count={}
    for t in values:count[t]=count.get(t,0)+1
    x=np.array([[describe(t,count[r],width,m) for t in (r,invert(r))] for r in values],np.float32)
    require(x.shape==(n,2,FEAT),'shape')
    return x


# Inputs to each instruction are two of A, B and the other two
# outputs. Targets never address themselves. Acyclicity is exact.
FANINS=tuple(tuple(itertools.combinations([i for i in range(5) if i!=2+k],2)) for k in range(3))
def link(d):
    labels=[0]*3
    for k,a,b in d:labels[k]=6*k+FANINS[k].index((a,b))
    return labels


EDGES=torch.tensor([link(k) for k in WIRES],dtype=torch.long)
INC=F.one_hot(EDGES,18).sum(1).float()


def smooth(h,d,q):
    return nn.Sequential(nn.Linear(h,d),nn.SiLU(),nn.Linear(d,q))


class Read(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.update=smooth(3*d,2*d,d)

    def forward(self,f):
        # Hypercube neighbors are control assignments differing in one
        # bit. Attention can align instructions with distant encodings.
        b,n,r,d=f.shape
        x=self.norm(f)
        q,k,v=self.qkv(x.flatten(1,2)).chunk(3,-1)
        attn=(q@k.transpose(-2,-1))/math.sqrt(d)
        m=n.bit_length()-1
        z=x.mean(2)
        neighbors=sum(z[:,torch.arange(n)^1<<i] for i in range(m))/m
        fields=[x,(attn.softmax(-1)@v).reshape(b,n,r,d),neighbors[:,:,None].expand_as(x)]
        return f+self.update(torch.cat(fields,-1))


class Generator(nn.Module):
    def __init__(self,d=64,depth=3,rank=8):
        super().__init__()
        self.config=dict(d=d,depth=depth,rank=rank)
        self.embed=smooth(FEAT,d,d)
        self.read=nn.ModuleList(Read(d) for _ in range(depth))
        self.norm=nn.LayerNorm(d)
        self.unary=smooth(d,d,1)
        self.factors=smooth(d,d,2*rank)
        self.mean=smooth(d,d,1)
        self.program=smooth(2*d,2*d,d)
        self.head=smooth(2*d,2*d,18+1+6+1)
        self.register_buffer('incidence',INC,persistent=False)

    def encode(self,desc):
        x=self.embed(desc)
        for layer in self.read:x=layer(x)
        return self.norm(x)

    def coupling(self,h):
        u=self.unary(h).squeeze(-1)
        delta=(u[:,:,1]-u[:,:,0])*.5
        emb=self.factors(h)
        a,b=(emb[:,:,1]-emb[:,:,0]).chunk(2,-1)
        j=a@a.transpose(1,2)-b@b.transpose(1,2)
        mean=self.mean(h.mean((1,2))).squeeze(-1)
        n=h.size(1)
        return mean,delta,j*(1.-torch.eye(n)[None])/n

    def price(self,h,sign):
        # Binary polarity 1 is spin +1; absolute orientation is arbitrary.
        mean,delta,j=self.coupling(h)
        spin=2.*sign-1.
        shift=((delta[:,None]+.5*(spin@j))*spin).sum(-1)
        return 10.+4.*mean[:,None]+shift

    def produce(self,h,phases):
        # Decisions decode an oriented row set into a legal sequence
        # of operand addresses. No library costs enter this head.
        b,n,r,d=h.shape
        q=h[:,:,0].unsqueeze(1)+(h[:,:,1]-h[:,:,0]).unsqueeze(1)*phases[...,None]
        f=self.program(torch.cat([q,q.mean(2,keepdim=True).expand_as(q)],-1))
        y=self.head(torch.cat([f.amax(2),f.mean(2)],-1))
        logits=y[:,:,:18]@self.incidence.T
        return torch.cat([logits,y[:,:,18:19]],2),y[:,:,19:25],y[:,:,25]

    def forward(self,x,phases):
        h=self.encode(x)
        return self.price(h,phases),*self.produce(h,phases)


def publish(net,path,meta,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='gauge-and-operands',version=code(),config=net.config,
                                precision='int8' if q8 else 'float32',meta=meta))


def restore(path):
    h,w=read(path)
    require(h['kind']=='gauge-and-operands' and h['version']==code(),'wrong model')
    net=Generator(**h['config'])
    ops={}
    if h['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                ops[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(h['precision']=='float32','unknown format')
    net.load_state_dict(w)
    for k,op in ops.items():replace(net,k,op)
    return net.eval(),h
