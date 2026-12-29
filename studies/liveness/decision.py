"""Decide a signed gate and which of its arguments are still needed.

Keep both literal embeddings until the last layer. Retaining the first
wire and retaining the second wire are scored with the same network and
opposite arguments. A signed AND, unlike XOR, can lose information along
only part of a cofactor. Condition the keep costs on exactly those fibers.
"""
from routing_data import (restore,Transformer,signature,indices,sizes,BASE,INDEX,parameters,
    weights,store,file_sha,sha,raw,Path,check,json,torch,Counter)
from fusion import PURE,WIDTH
from retirement import AUX,code as live
from package import quantized,replace
from torch import nn
from torch.nn import functional as F

KIND='signed-liveness-operand-v1'


def version():return sha(Path(__file__).read_bytes()+(live()+signature()).encode())


class Decision(Transformer):
    def __init__(self,config,mode='full',readout=32):
        super().__init__(config,mode)
        w=config['edge']
        self.cfg=dict(config=config,mode=mode,readout=readout)
        self.cause=nn.Linear(w*4,readout)
        self.wire=nn.Linear(w,readout,bias=False)
        self.obligations=nn.Linear(AUX,readout,bias=False)
        self.keep=nn.Sequential(nn.SiLU(),nn.Linear(readout,1))
        self.gate=nn.Linear(readout,1)
        self.price=nn.Sequential(nn.Linear(2*w,48),nn.SiLU(),nn.Linear(48,2))
        self.mult=nn.Parameter(torch.tensor(.75))
        self.register_buffer('div',torch.tensor([1,2,2,2,2,2,2,2,2,1,1,1,1,1,1,2],dtype=torch.float32))
        # No gate preference from the new readout before supervised training.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,x,n,r):
        check(x.shape[1:]==(5*n*(n-1)//2,len(PURE)+WIDTH) and
              r.shape==(*x.shape[:2],4,AUX),'gate dimension')
        raw=x.float()
        local=self.local(((raw[:,:,:len(PURE)]-self.mu)/self.sigma).clamp(-8,8))
        aux=((raw[:,:,-WIDTH:]-self.center)/self.scale).clamp(-8,8)
        slope,offset=self.project(aux*self.mask).chunk(2,2)
        e=local*(1+torch.tanh(slope))+offset
        l,rgt,parity,idx=indices(n,x.device)
        group=e[:,idx,:]
        literal=torch.cat([group.mean(2),group.amax(2)],-1)
        opposite=literal.reshape(len(x),n,2,-1).flip(2).reshape_as(literal)
        state=self.input(torch.cat([literal,opposite],-1))
        z=self.context(self.body(state))
        def gather(keys):
            a=z[:,keys]
            return torch.where(parity[None,:,None],.5*(a+z[:,keys^1]),a)
        a,b=gather(l),gather(rgt)
        h=torch.cat([e,.5*(a+b),(a-b).abs(),a*b],-1)
        seed=self.output(h).squeeze(-1)
        w=self.cause(h)
        # Centering removes a degree of freedom shared by all four costs.
        u,v=self.wire(a),self.wire(b)
        both=u+v
        diff=u-v
        retain=.5*torch.stack((-both,diff,-diff,both),2)
        obligations=self.obligations(r.float()*self.div)
        d=w[:,:,None]+obligations+retain
        keep=self.keep(d).squeeze(-1)
        gate=self.mult*seed+self.gate(F.silu(w+obligations[:,:,0])).squeeze(-1)
        price=self.price(torch.cat((z.mean(1),z.amax(1)),1))
        return gate,keep,price


def scratch(readout):
    parent,meta=restore(BASE/'base.safetensors')
    net=Decision(meta['config'],meta['mode'],readout)
    missing,extra=net.load_state_dict(parent.state_dict(),strict=False)
    check(not extra and set(missing)==set(net.state_dict())-set(parent.state_dict()),'adapter schema')
    return net


def dump(path,net,training,int8=False):
    data=net.state_dict()
    if int8:
        for name,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(data.pop(name+'.weight'))
                data[name+'.quantized']=q
                data[name+'.scale']=s
    return store(path,data,dict(kind=KIND,version=version(),cfg=net.cfg,training=training,
                  precision='int8' if int8 else 'float32'))


def load(path):
    head,params=weights(path)
    check(head['kind']==KIND and head['version']==version(),'model identity')
    net=Decision(**head['cfg'])
    if head['precision']=='int8':
        for name,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q=params.pop(name+'.quantized')
                s=params.pop(name+'.scale')
                check(q.dtype==torch.int8 and bool((s>0).all()),'quantization')
                params[name+'.weight']=q.float()*s[:,None]
    else:check(head['precision']=='float32','format')
    check(all(torch.isfinite(t).all() for t in params.values()) and (params['scale']>0).all()
           and (params['sigma']>0).all() and torch.equal(net.columns,params['columns']),'feature scale')
    net.load_state_dict(params,strict=True)
    return net.eval(),head


def criterion(net,n,batch,uniform=.25,root=1.5,value=.25):
    x,r,y,goal=batch
    gate,h,c=net(x,n,r)
    mask=r[:,:,:,0].bool()
    loguse=h.masked_fill(~mask,-1.e4).log_softmax(2)
    joint=(gate.log_softmax(1)[:,:,None]+loguse).flatten(1)
    label=y.flatten(1)
    mass=joint.masked_fill(~label,-1.e4).logsumexp(1)
    ent=(joint*label).sum(1)/label.sum(1)
    step,length,charge=goal.T
    true=torch.stack([length/5.,charge/18.],1)
    aux=F.smooth_l1_loss(c,true,beta=.2,reduction='none').mean(1)
    loss=-(1.+(step==0)*(root-1))*((1.-uniform)*mass+uniform*ent)+value*aux
    with torch.no_grad():
        best=joint.argmax(1,keepdim=True)
        exact=label.gather(1,best)[:,0]
        chosen=y.any(2).gather(1,gate.argmax(1,keepdim=True))[:,0]
        reusable=y[:,:,1:].any(2).any(1)
        count=Counter(states=len(x),gates=gate.numel(),hits=int(exact.sum()),correct=int(chosen.sum()),
                      first=int((step==0).sum()),early=int(((step==0)&exact).sum()),
                      kept=int(reusable.sum()),live=int((reusable&exact).sum()),
                      cost=float((charge-c[:,1]*18.).abs().sum()),loss=float(loss.sum()))
    return loss.mean(),count


def stats(q):
    n=q['states']
    return [round(v,5) for v in (q['loss']/n,q['hits']/n,q['correct']/n,
        q['early']/max(1,q['first']),q['live']/max(1,q['kept']),q['cost']/n,q['cpu'])]
