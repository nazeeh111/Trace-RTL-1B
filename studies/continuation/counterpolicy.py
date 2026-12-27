"""Residual action values for counterfactual gate and lifetime decisions."""
from afterstate import (Path,torch,np,check,sha,Counter,D,PRE,SCORES,CANDIDATES,
                        code as view_code,construct)
from package import store,read,quantized,dynamic,replace
from torch import nn
from torch.nn import functional as F

KIND='counterfactual-frontier-v1'
MODES=('joint','point','nochild','nodelta','nobackbone','blind','child')


def code():
    return sha(Path(__file__).read_bytes()+view_code().encode())


def channels(mode):
    check(mode in MODES,'mode')
    mask=torch.ones(D)
    if mode in ('blind','nochild'):mask[PRE:]=0
    if mode in ('nodelta','blind'):mask[[2,5,8,11,16,17]]=0
    if mode in ('nobackbone','blind'):
        mask[[1,2,4,5,7,8,10,11,16,17]]=0
    if mode=='child':mask[:PRE]=0
    return mask


class Round(nn.Module):
    """One set update. The terms compare alternatives for a single state."""
    def __init__(self,w):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.project=nn.Linear(w,w)
        self.ctx=nn.Linear(3*w,w)
        self.send=nn.Linear(w,w)

    def forward(self,x,open_,local):
        h=F.silu(self.project(self.norm(x)))
        if local:y=z=torch.zeros_like(h)
        else:
            y=h.masked_fill(~open_[:,:,None],-1.e4).amax(1,keepdim=True)
            z=(h*open_[:,:,None]).sum(1,keepdim=True)/open_.sum(1)[:,None,None].clamp_min(1)
            y=y.expand_as(h)
            z=z.expand_as(h)
        a=self.ctx(torch.cat([h,y,h-z],-1))
        return x+self.send(F.silu(a))


class Value(nn.Module):
    def __init__(self,width=64,rounds=2,mode='joint'):
        super().__init__()
        self.args=dict(width=width,rounds=rounds,mode=mode)
        check(8<=width<=256 and 0<=rounds<=4,'architecture')
        self.register_buffer('use',channels(mode))
        self.register_buffer('mu',torch.zeros(D))
        self.register_buffer('std',torch.ones(D))
        self.encode=nn.Linear(D,width)
        self.refine=nn.ModuleList(Round(width) for _ in range(rounds))
        self.read=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3))
        self.scale=nn.Parameter(torch.tensor(.45))
        # Start on the compact prior so the initial model is a direct
        # identity control. Gradient flows into the encoder at step two.
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,x,open_):
        z=((x-self.mu)/self.std).clamp(-6,6)*self.use
        h=self.encode(z)
        for layer in self.refine:h=layer(h,open_,self.args['mode']=='point')
        score,solved,regret=self.read(h).unbind(-1)
        score=score+x[:,:,9].clamp(-10,0)*self.scale
        return score.masked_fill(~open_,-1.e4),solved,regret


def save(path,model,meta,int8=False):
    params={k:t.detach().cpu().contiguous() for k,t in model.state_dict().items()}
    if int8:
        for name,op in model.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(params.pop(name+'.weight'))
                params[name+'.int8']=q
                params[name+'.scale']=s
    return store(path,params,dict(kind=KIND,schema=code(),args=model.args,
                      precision='int8' if int8 else 'float32',meta=meta))


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['schema']==code(),'version')
    net=Value(**info['args'])
    check(torch.equal(state['use'],net.use) and (state['std']>0).all() and
          all(torch.isfinite(v).all() for v in state.values()),'checkpoint')
    updates={}
    if info['precision']=='int8':
        for k,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q=state.pop(k+'.int8')
                scale=state.pop(k+'.scale')
                state[k+'.weight']=q.float()*scale[:,None]
                updates[k]=dynamic(q,scale,state.get(k+'.bias'))
    else:check(info['precision']=='float32','unknown precision')
    net.load_state_dict(state,strict=True)
    for name,op in updates.items():replace(net,name,op)
    return net.eval(),info


def outcome(price):
    ok=(price>=0)&(price<255)
    best=price.masked_fill(~ok,255).amin(1,keepdim=True)
    winner=ok&(price==best)
    regret=torch.where(ok,(price-best).float(),torch.full_like(price,18,dtype=torch.float32))
    return ok,winner,regret


def objective(model,x,price,teacher,treatment):
    active=price>=0
    raw,success,cost=model(x,active)
    good,winner,regret=outcome(price)
    check(treatment in ('outcome','combined','teacher','permute','distance'),'training signal')
    choices=teacher if treatment=='teacher' else winner
    supervised=choices.any(1)
    if not bool(supervised.any()):return raw.sum()*0
    logp=raw.log_softmax(1)
    def nll(mask):
        return -logp.masked_fill(~mask,-1.e4).logsumexp(1)
    loss=nll(choices)
    # A failed continuation is censored, never declared infeasible.
    # Auxiliary regression targets are defined only on observed solutions.
    if treatment!='teacher':
        ce=F.binary_cross_entropy_with_logits(success,good.float(),reduction='none')
        regress=F.smooth_l1_loss(cost,regret/4,reduction='none')
        expected=(logp.exp()*regret.clamp_max(12)/4).sum(1)
        loss=loss+.5*expected+.2*(ce*active).sum(1)/active.sum(1).clamp_min(1)
        loss=loss+.25*(regress*good).sum(1)/good.sum(1).clamp_min(1)
        if treatment=='combined':
            loss=loss+.3*nll(teacher)*teacher.any(1)
    return loss[supervised].mean()

