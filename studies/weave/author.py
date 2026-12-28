"""Conditional generation of a multi-output gate program.

The network observes a set of live truth obligations. It attends
across modes and recomputes that representation after every gate,
including gates that merge previously independent requirements. Three
heads predict an edit distribution, the utility of stopping just after
each edit, and the utility of finishing the program from that edit.
The runtime need not produce, price or map a collection of completions.
"""
from lens import (Analyzer,COUNT,STOP,WIDTH,Task,Relation,STYLES,GATES,Path,
     sha,raw,require,np,Counter,time,cpu,random,resource,argparse,json,lru_cache,
     db_open,zlib,restore,library,load,options,dataclass,code as input_version)
from gauge import torch,nn,F,read,store,replace,quantized,dynamic
from audit import write
import math


def code():return sha(Path(__file__).read_bytes()+input_version().encode())


def command_table():
    q=np.zeros((COUNT,32),np.float32)
    for i,g in enumerate(GATES):
        q[i,g.out]=1
        q[i,3+['land','lor','xor','mux'].index(g.op)]=1
        for j,v in enumerate(g.args):
            q[i,7+6*j+v]=1
            q[i,25+j]=(g.neg>>j)&1
        q[i,28:31]=(g.cost/7.,float(g.alternatives==2),len(g.args)-2)
    q[STOP,31]=1
    return torch.from_numpy(q)


def batch(obs):
    n=len(obs)
    cap=max(len(q.signals) for q in obs)
    features=np.zeros((n,cap,117),np.uint8)
    valid=np.zeros((n,cap),bool)
    prev=np.full((n,WIDTH),STOP,np.int64)
    for j,v in enumerate(obs):
        t=len(v.signals)
        features[j,:t]=v.signals
        valid[j,:t]=1
        prev[j,:len(v.history)]=v.history
    return (torch.from_numpy(features).float()/255,torch.from_numpy(valid),
            torch.from_numpy(prev),torch.from_numpy(np.stack([q.context for q in obs])),
            torch.from_numpy(np.stack([q.valid for q in obs])))


def dense(start,dim,end):return nn.Sequential(nn.Linear(start,dim),nn.SiLU(),nn.Linear(dim,end))


class Layer(nn.Module):
    def __init__(self,d,heads=4):
        super().__init__()
        self.h=heads
        self.qkv=nn.Linear(d,3*d)
        self.norm=nn.LayerNorm(d)
        self.mlp=dense(2*d,2*d,d)

    def forward(self,x,valid):
        n,m,d=x.shape
        a=self.qkv(self.norm(x)).view(n,m,3,self.h,d//self.h)
        q,k,v=a.permute(2,0,3,1,4).unbind(0)
        logits=(q@k.transpose(2,3))/math.sqrt(d//self.h)
        weights=logits.masked_fill(~valid[:,None,None,:],-10000.).softmax(-1)
        z=(weights@v).transpose(1,2).contiguous().view(n,m,d)
        return x+self.mlp(torch.cat((x,z),2))


class Composer(nn.Module):
    def __init__(self,width=80,layers=2,rank=48,kind='joint'):
        super().__init__()
        self.conf=dict(width=width,layers=layers,rank=rank,kind=kind)
        self.kind=kind
        self.rank=rank
        self.register_buffer('commands',command_table())
        self.book=nn.Embedding(COUNT,width)
        self.gates=dense(32,width,width)
        self.stem=dense(117,width,width)
        self.response=nn.ModuleList(Layer(width) for _ in range(layers))
        self.output=nn.LayerNorm(width)
        self.time=dense(7+WIDTH*width,width*2,width)
        self.states=dense(3*width,width*2,3*rank)
        self.keys=dense(width,width*2,3*rank)
        self.common=nn.Parameter(torch.zeros(1,3,COUNT))

    def forward(self,obs,valid,history,params,legal):
        if self.kind=='fixed':
            # Conditions on program prefix, horizon and legal mask only.
            # Keep the same parametric family and action vocabulary.
            valid=torch.ones_like(valid)
            obs=torch.zeros_like(obs)
            params=torch.zeros_like(params)
        elif self.kind=='marginals':obs=F.pad(obs[:,:,64:],(64,0))
        tokens=self.gates(self.commands)+.35*self.book.weight
        x=self.stem(obs)
        for layer in self.response:x=layer(x,valid)
        x=self.output(x)
        mean=(x*valid.unsqueeze(2)).sum(1)/valid.sum(1,keepdim=True)
        rare=x.masked_fill(~valid.unsqueeze(2),-10000.).amax(1)
        trace=self.time(torch.cat((params,tokens[history].flatten(1)),1))
        q=self.states(torch.cat((mean,rare,trace),1)).view(-1,3,self.rank)
        k=self.keys(tokens).view(COUNT,3,self.rank)
        z=torch.einsum('bhd,ahd->bha',q,k)/math.sqrt(self.rank)+self.common
        policy=z[:,0].masked_fill(~legal,-10000.)
        return policy,z[:,1],z[:,2]


def save(model,path,metadata,q8=False):
    weights={k:v.detach().contiguous() for k,v in model.state_dict().items()}
    if q8:
        for name,sub in model.named_modules():
            if isinstance(sub,nn.Linear):
                x=weights.pop(name+'.weight')
                weights[name+'.int8'],weights[name+'.scale']=quantized(x)
    return store(path,weights,dict(kind='joint-preimage-actor',config=model.conf,
                    precision='int8' if q8 else 'float32',source=code(),meta=metadata))


def recover(path):
    info,w=read(path)
    require(info['kind']=='joint-preimage-actor' and info['source']==code(),'mismatched model')
    a=info['config']
    require(4<=a['width']<=1024 and a['width']%4==0 and 0<=a['layers']<=12 and
            1<=a['rank']<=512 and a['kind'] in ('fixed','marginals','joint'),'configuration')
    model=Composer(**a)
    ops={}
    if info['precision']=='int8':
        for name,sub in model.named_modules():
            if isinstance(sub,nn.Linear):
                x=w.pop(name+'.int8')
                s=w.pop(name+'.scale')
                ops[name]=dynamic(x,s,w.get(name+'.bias'))
                w[name+'.weight']=x.float()*s[:,None]
    else:require(info['precision']=='float32','type')
    model.load_state_dict(w)
    require(torch.equal(model.commands,command_table()),'vocabulary')
    for k,v in ops.items():replace(model,k,v)
    return model.eval(),info


@torch.no_grad()
def author(model,sensor,depth=4,beam=1,mix=0.,keep=1):
    require(0<depth<=WIDTH and 1<=keep<=beam<=32,'limits')
    active=[((),0.)]
    closed={}
    totals=Counter()
    for step in range(depth+1):
        if not active:break
        obs=[sensor.observe(path) for path,_ in active]
        logits,local,horizon=model(*batch(obs))
        require(all(torch.isfinite(x).all() for x in (logits,local,horizon)),'nonfinite')
        values=logits+mix*(horizon-horizon[:,STOP:]).clamp(-4,4)
        valid=torch.from_numpy(np.stack([x.valid for x in obs]))
        values.masked_fill_(~valid,-10000.)
        logp=values.log_softmax(-1).numpy()
        totals.update(states=len(active),choices=int(valid.sum()))
        next_=[]
        for j,(path,cost) in enumerate(active):
            if step==depth:
                closed[path]=cost
                continue
            order=np.argsort(-logp[j],kind='stable')
            for k in order[:beam]:
                if not obs[j].valid[k]:continue
                v=cost-float(logp[j,k])
                if k==STOP:closed[path]=v
                else:next_.append((path+(int(k),),v))
        active=sorted(next_,key=lambda t:(t[1],t[0]))[:beam]
    result=sorted(closed,key=lambda k:(closed[k],k))[:keep]
    require(result,'empty generation')
    return result,dict(totals)

