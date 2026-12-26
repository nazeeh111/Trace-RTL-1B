"""Predict a reversible switch fabric by interacting on the product cube.

A cell (i,j) represents the choice to connect two modes. Neighbors flip
a common residual bit of both labels. Messages also follow equal relative
masks, competing sources and competing destinations. A matching constraint
makes the emitted operation invertible before any functional proof.
"""
from link_policy import (Path,observe,code as nodes,torch,nn,F,np,check,sha,
                         dynamic,quantized,replace,file_sha,store,read,lru_cache)
from bijection import assign,distance,layout,construct,edges,code as compiler
from swap_search import version as traces,raw
from swap_eval import simulate
import math

KIND='trace-product-cube-v1'
RAW=28
DIM=34


def code():
    return sha(Path(__file__).read_bytes()+(traces()+compiler()+nodes()).encode())


@lru_cache(None)
@torch.inference_mode(False)
def view(m):
    i=np.arange(m)
    xor=i[:,None]^i[None,:]
    flat=m*i[:,None]+xor
    neighbor=np.stack([(i^(1<<j)) for j in range(m.bit_length()-1)])
    links=neighbor[:,:,None]*m+neighbor[:,None,:]
    return tuple(torch.from_numpy(z.astype(np.int64)) for z in (flat,links))


def block(t,context,pivot):
    ids=layout(t.selectors,1<<pivot,0)[2]
    x=context[np.ix_(ids[:,0],ids[:,1])]
    m=len(x)
    y=np.zeros((m,m,DIM),np.float32)
    y[:,:,:RAW]=x
    d=distance(m)
    y[:,:,RAW]=d/(t.selectors-1)
    y[:,:,RAW+1]=d==0
    y[:,:,RAW+2]=d==1
    y[:,:,RAW+3]=(d==t.selectors-1)
    # Local cancellation opportunities in the first provisional completion.
    z=x[np.arange(m)^1][:,np.arange(m)^1]
    y[:,:,RAW+4]=z[:,:,4]
    y[:,:,RAW+5]=z[:,:,10]
    return y


class Step(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.project=nn.Linear(h,h*3)
        self.combine=nn.Linear(h*6,h)
        self.scale=nn.LayerNorm(h)

    def forward(self,x):
        b,n,_,h=x.shape
        offset,links=view(n)
        matrix,line,adj=self.project(x).chunk(3,-1)
        reduced=line.reshape(b,n*n,h)[:,offset].mean(1)
        neighbor=adj.reshape(b,n*n,h)[:,links].mean(1)
        across=reduced[:,offset%n,:]
        z=torch.cat([x,matrix.amax(1,keepdim=True).expand_as(x),matrix.amax(2,keepdim=True).expand_as(x),
                     across,neighbor,x.transpose(1,2)],-1)
        return self.scale(x+F.silu(self.combine(z)))


class Transport(nn.Module):
    def __init__(self,h=24,layers=1,mode='full'):
        super().__init__()
        check(mode in ('full','blind','signal') and 8<=h<=96 and 0<=layers<=4,'invalid architecture')
        self.cfg=dict(h=h,layers=layers,mode=mode)
        self.head=nn.Sequential(nn.Linear(DIM,h),nn.SiLU(),nn.Linear(h,h))
        self.steps=nn.ModuleList(Step(h) for _ in range(layers))
        self.score=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))

    def forward(self,x):
        if self.cfg['mode']=='signal':
            # Remove all raw control geometry but preserve transitions.
            x=x.clone()
            x[:,:,:,RAW:]=0
        if self.cfg['mode']=='blind':
            x=x.clone()
            x[:,:,:,:24]=0
            x[:,:,:,27]=0
            x[:,:,:,32:]=0
        h=self.head(x)
        for layer in self.steps:h=layer(h)
        return self.score(h).squeeze(-1)


def save(net,dest,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(dest,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'transport version')
    net=Transport(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


@torch.no_grad()
def predict(net,t,shuffle=False):
    context=observe(t.data)
    x=torch.from_numpy(np.stack([block(t,context,j) for j in range(t.selectors)]))
    score=net(x)
    check(torch.isfinite(score).all(),'bad matching logits')
    if shuffle:
        rng=np.random.default_rng(718)
        p=rng.permutation(score.shape[-1])
        score=score[:,p][:,:,p]
    return [assign(z) for z in score.numpy()]
