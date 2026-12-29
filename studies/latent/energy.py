"""Construct a joint assignment by minimizing a learned finite energy.

Each vertex is one distinct instruction. Its possible colors are H and K
truth tables and a state coding, all forward certified by the exact local
inverse. Every pair of colors can interact through signed low-rank
potentials. The score of a recoloring depends on neighboring decisions.
The solver sees neither the completed logic graph nor a technology run.
"""
from assignments import (Alphabet,library,arm,static,sha,raw,require,cpu,time,resource,random,
       Counter,reference,read as parents,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,
       argparse,Relation,restore,Path,choices,rank,apply,lru_cache,composition,code as generator)
from gauge import torch,nn,F,read,store,quantized,dynamic,replace
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+generator().encode())


def binary(k,n):return tuple(float(int(k)>>i&1) for i in range(n))


def specification(net,w):
    r=net.rel
    n=r.n
    features=[]
    for j,t in enumerate(r.rules):
        x=(t.origin,t.flag)+binary(t.emit,8)+binary(t.transition,8)+binary(t.end,8)
        a=tuple(z for f in net.masks[j].flatten() for z in binary(f,8))
        features.append(x+a)
    counts=np.zeros((n,n),np.float32)
    for i,u in enumerate(r.indices):
        for b in range(r.m):
            v=r.indices[i^(1<<b)]
            if u!=v:counts[u,v]+=1
    require(np.all(counts==counts.T),'adjacency')
    base=np.ones_like(counts)
    np.fill_diagonal(base,0)
    edges=np.stack((base/max(1,n-1),counts/max(1.,float(counts.sum())/n)),0)
    freq=np.bincount(r.indices,minlength=n)/(1<<r.m)
    x=np.concatenate((np.asarray(features,np.float32),
          np.asarray([freq,counts.sum(1)/(1<<r.m)],np.float32).T),axis=1)
    global_=(w/32.,16./w,n/16.,r.m/5.,*(float(r.style==s) for s in ('free','blank','steady')))
    return x,edges,global_


def describe(net,program,global_):
    b,t,i,j,v=map(int,program)
    q=tuple(f for k in net.lex[b] for f in binary(k,4))
    return q+binary(net.bank[i],16)+binary(net.bank[j],16)+tuple(float(t==k) for k in range(3))+(
        net.price[i]/21.,net.price[j]/21.,net.decoder_price[b]/21.,v/42.)+global_


@lru_cache(250000)
def color(p,v,z,t,action):
    h,k,f=action&15,(action>>4)&15,action>>8
    r=apply(k,*((10,12),(10,h),(12,h))[t])
    x=tuple(g for j in (h,k,r,apply(p,h,r),apply(v,h,r),apply(z,h,r)) for g in binary(j,4))
    return x+(float(f),)+(float(h==r),float(k==r),float(h==k),float((h^15)==r))


def colors(net,design,table):
    b,t=map(int,design[:2])
    p,v,z=map(int,net.lex[b])
    return [color(p,v,z,t,int(u)) for u in table]


def encode(d,h=0):
    return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h))


class Field(nn.Module):
    def __init__(self,width=64,rank=12,method='coupled'):
        super().__init__()
        require(12<=width<=256 and 2<=rank<=64,'shape')
        require(method in ('coupled','unary','noaddr','blind','support'),'configuration')
        self.cfg=dict(width=width,rank=rank,method=method)
        self.rank=rank
        self.method=method
        self.group=encode(58,width)
        self.mode=encode(92,width)
        self.site=encode(29,width)
        self.shared=nn.Sequential(nn.Linear(width*3,width),nn.LayerNorm(width),nn.SiLU())
        self.offset=encode(width*2,width)
        self.regress=nn.Linear(width,1)
        self.field=nn.Sequential(nn.Linear(4*width,width),nn.LayerNorm(width),
                         nn.SiLU(),nn.Linear(width,4*rank+1))
        self.scale=nn.Parameter(torch.ones(2,2)*.20)

    def parts(self,x,z,e,ids):
        if self.method=='blind':
            x=x*0
            z=z*0
        elif self.method=='noaddr':
            x=F.pad(x[:,:90],(0,2))
        h=self.mode(x)
        a=self.group(z)
        mean=total(h,ids,len(a))/torch.bincount(ids)[:,None]
        g=self.shared(torch.cat((a,mean,a*mean),1))
        base=self.regress(self.offset(torch.cat((g,a),1))).flatten()
        kernel=e.clone()
        if self.method in ('unary','support','blind'):kernel=kernel*0
        if self.method=='noaddr':kernel=kernel*kernel.new_tensor([1.,0.])
        return base,g[ids],h,kernel

    def factors(self,global_,local,colors):
        if self.method=='support':colors=colors*0
        line=self.site(colors)
        q=self.field(torch.cat((global_,local,line,line*(local+global_)),1))
        return q[:,0],q[:,1:].view(-1,2,2,self.rank)

    def bilinear(self,left,right):
        return ((left*right).sum(-1)*self.scale[None]*left.new_tensor([1.,-1.])).sum(-1)/math.sqrt(self.rank)

    def forward(self,x,z,c,edges,coef,ids):
        base,g,h,k=self.parts(x,z,coef,ids)
        u,v=self.factors(g,h,c)
        a,b=edges
        w=self.bilinear(v[a],v[b])
        scores=u+.5*total((k*w).sum(1),a,len(ids))
        return base+total(scores,ids,len(base))/torch.bincount(ids).float().sqrt()


def total(x,idx,n):
    return x.new_zeros((n,)+x.shape[1:]).index_add_(0,idx,x)


def save(net,f,cfg,q8=False):
    w={k:v.detach().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                w[k+'.int8'],w[k+'.scale']=quantized(w.pop(k+'.weight'))
    return store(f,w,dict(kind='alphabet-energy',engine=code(),config=net.cfg,meta=cfg,
                 precision='int8' if q8 else 'float32'))


def load(f):
    info,w=read(f)
    require(info['kind']=='alphabet-energy' and info['engine']==code(),'wrong energy model')
    net=Field(**info['config'])
    modules={}
    if info['precision']=='int8':
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                q=w.pop(k+'.int8')
                scale=w.pop(k+'.scale')
                modules[k]=dynamic(q,scale,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*scale[:,None]
    else:require(info['precision']=='float32','weights')
    net.load_state_dict(w)
    for k,v in modules.items():replace(net,k,v)
    return net.eval(),info
