"""Construct an entire carry DAG by passing marginal prices between cuts.

The policy has one output per legal predecessor. Each refinement step
receives exact derivatives of two different consequences of the current
choices, including the other consumers of a resource. It can change its
mind about all predecessors at once. Gradients across rounds go through
the proposal logits, not through second derivatives of the instrument.
"""
from span_model import (Path,torch,sha,raw,require,Bypass,dataclass,np,json,math,time,random,
    Counter,defaultdict,lru_cache,menu,Price,metric,round_plan,Charges,analytic,pack,load,
    F,nn,quantized,replace,Quantized,read,store,net,code as source)


def code():return sha(Path(__file__).read_bytes()+source().encode())


def origin(h,prices,fees):
    edge=h.x[:,0]
    d=h.ends[:,1]-h.ends[:,0]
    start=-1.92*d.float().log()-.85*edge
    return h.stagger(start.double().expand(len(fees),-1)).masked_fill(~h.mask,-1.e6)


def derivatives(h,prices,p,separate=False):
    with torch.enable_grad():
        x=p.detach().requires_grad_(True)
        cost,delay=prices.evaluate(h,x,separate)
        a=torch.autograd.grad(cost.sum(),x)[0]
        b=torch.autograd.grad(delay.sum(),x)[0]
        require(torch.isfinite(a).all() and torch.isfinite(b).all(),'nonfinite sensitivities')
        centered=lambda v:v-(v*x.detach()).sum(-1,keepdim=True)
        return centered(a),centered(b),cost.detach(),delay.detach()


def mirror(h,prices,fee,steps=6,separate=False):
    """Fixed, gradient-driven control under the same learned cost model."""
    logits=origin(h,prices,fee)
    for j in range(steps):
        p=logits.softmax(-1)
        a,b,_,_=derivatives(h,prices,p,separate)
        g=a+fee[:,None,None]*b
        logits=(.92*logits-.86*g.clamp(-6.,6.)).masked_fill(~h.mask,-1.e6)
        logits=logits-logits.amax(2,keepdim=True)
    return logits.softmax(-1)


def gather(v,h):
    return v.flatten(1).index_select(1,h.edges)


class Actor(nn.Module):
    def __init__(self,width=24,steps=5,mode='full'):
        super().__init__()
        require(8<=width<=96 and 1<=steps<=10 and mode in ('full','blind','nomessages'),
             'actor architecture')
        self.cfg=dict(width=width,steps=steps,mode=mode)
        self.initial=net(16+11,width,width)
        self.edges=net(width+8,width,width)
        self.revise=net(3*width,width,1)

    def forward(self,h,cost,fee,separate=False):
        m=len(fee)
        logits=origin(h,cost,fee)
        u,v=h.ends.T
        n=h.n
        broadcast=lambda x:x[:,None].expand(-1,len(u))
        # Condition on target, local cost of the arc, suffix timing and
        # the endpoint arrival targets. No library calls at inference.
        context=torch.stack([gather(cost.payment,h),gather(cost.through,h)*12,
            gather(cost.local,h),cost.tail[:,v]*3,cost.tail[:,u]*3,
            broadcast(cost.initial),broadcast(cost.fixed/n/14),
            broadcast(torch.log1p(fee)/5.),broadcast(fee/n/4.),broadcast(fee.new_full(fee.shape,n/32)),
            broadcast(fee.new_full(fee.shape,h.shape/3))],2)
        base=self.initial(torch.cat([h.x.expand(m,-1,-1),context.float()],2))
        in_count=torch.bincount(v,minlength=n+1).clamp_min(1)
        out_count=torch.bincount(u,minlength=n+1).clamp_min(1)
        results=[]
        for j in range(self.cfg['steps']):
            p=logits.softmax(2)
            a,b,area,delay=derivatives(h,cost,p,separate)
            if self.cfg['mode']=='blind':a,b=torch.zeros_like(a),torch.zeros_like(b)
            aa=gather(a,h)
            bb=gather(b,h)
            q=fee[:,None]*bb
            y=torch.stack([gather(p,h),gather(logits,h).clamp(-8,8)/8.,
                torch.asinh(aa)/2.,torch.asinh(bb*50)/2.,torch.asinh(q)/2.,
                broadcast(area/n/14),broadcast(delay/2),broadcast(fee.new_full(fee.shape,j/4))],2)
            state=self.edges(torch.cat([base,y.float()],2))
            if self.cfg['mode']=='nomessages':aa=bb=torch.zeros_like(state)
            else:
                def reduction(index,count):
                    out=state.new_zeros((len(fee),n+1,state.shape[-1]))
                    out.index_add_(1,index,state)
                    return out/count[None,:,None]
                aa=reduction(v,in_count)[:,v]
                bb=reduction(u,out_count)[:,u]
            updates=self.revise(torch.cat([state,aa,bb],2)).squeeze(2)
            logits=(.78*logits+h.stagger(2.2*updates.double().tanh())).masked_fill(~h.mask,-1.e6)
            logits=logits-logits.amax(2,keepdim=True)
            results.append(logits.softmax(2))
        return results


def initialize(h,data,model,index):
    prices=model(h,data,index) if model else analytic(h,data)
    return prices.freeze()


def save_actor(path,agent,report,int8=False):
    state=agent.state_dict()
    if int8:
        for k,w in agent.named_modules():
            if not isinstance(w,nn.Linear):continue
            q,s=quantized(state.pop(k+'.weight'))
            state[k+'.q']=q
            state[k+'.scale']=s
    return store(path,state,dict(engine=code(),kind='union-writer',cfg=agent.cfg,
            training=report,precision='int8' if int8 else 'float32'))


def load_actor(path):
    info,state=read(path)
    require(info['kind']=='union-writer' and info['engine']==code(),'wrong actor')
    net=Actor(**info['cfg'])
    layers={}
    if info['precision']=='int8':
        for k,w in net.named_modules():
            if not isinstance(w,nn.Linear):continue
            q=state.pop(k+'.q')
            s=state.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'bad bytes')
            state[k+'.weight']=q.float()*s[:,None]
            layers[k]=Quantized(q,s,state[k+'.bias'])
    else:require(info['precision']=='float32','wrong export')
    require(all(torch.isfinite(v).all() for v in state.values()),'corrupt actor')
    net.load_state_dict(state,strict=True)
    for k,v in layers.items():replace(net,k,v)
    return net.eval(),info
