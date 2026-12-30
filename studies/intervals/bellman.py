"""Exact two-decision policy losses on measured sibling circuits.

Coordinate zero holds the current graph. The active distribution
conditions on taking a step. Both distributions are trained, avoiding a
degenerate first-step ranking if most partial changes increase area.
The second player is fit first, then frozen identically for both first
players. The myopic first player never trains on delayed payoffs.
"""
from journeys import INPUT, Path, np, require, sha, torch, code as observation
from block_price import Quantized, nn, net, quantized, read, replace, store
from math import log


def code():
    return sha(Path(__file__).read_bytes()+observation().encode())


class Player(nn.Module):
    """Permutation-equivariant scores with context from the current set."""
    def __init__(self,width=32):
        super().__init__()
        require(12<=width<=96, 'hidden dimension')
        self.cfg = dict(width=width)
        self.site = net(INPUT,width,width)
        self.context = nn.Sequential(nn.Linear(3*width,width),nn.LayerNorm(width),
                                     nn.SiLU(),nn.Linear(width,1))
        self.local = nn.Linear(INPUT,1)

    def forward(self,x):
        h = self.site(x)
        mean = h.mean(-2,keepdim=True)
        features = torch.cat((h,h-mean,h*mean),-1)
        return (self.local(x)+self.context(features)).squeeze(-1)


def estimated(logits,cost):
    return (logits.softmax(-1)*cost).sum(-1)


def backup(second,cost,hold,myopic=False):
    """Regular and active second-step expectations for each first edit."""
    require(second.shape==cost.shape and cost.ndim==3 and cost.shape[0]==len(hold),
            'transition shapes')
    if myopic:
        natural = active = cost[...,0]
    else:
        natural = estimated(second,cost)
        active = estimated(second[...,1:],cost[...,1:])
    return torch.cat((hold[:,None],natural),1),active


def expected_loss(logits,cost):
    lp = logits.log_softmax(-1)
    p = lp.exp()
    preferred = (-cost/.05).softmax(-1)
    raw = (p*cost).sum(-1)
    entropy = -(p*lp).sum(-1)
    auxiliary = -(preferred*lp).sum(-1)
    return (raw-.012*entropy+.012*auxiliary).mean()


def objective(logits,natural,active):
    require(logits.shape==natural.shape and logits[...,1:].shape==active.shape, 'bill dimensions')
    return .5*(expected_loss(logits,natural)+expected_loss(logits[...,1:],active))


def decide(first,second,active=False):
    """Indices in the original lists, zero means stop at either stage."""
    j = int(active)
    a = first[:,j:].argmax(-1)+j
    b = second[...,j:].argmax(-1)+j
    k = b[torch.arange(len(a)),(a-1).clamp_min(0)]
    return a,torch.where(a>0,k,0)


def save(path,model,report,compressed=False):
    state = model.state_dict()
    if compressed:
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q,s = quantized(state.pop(k+'.weight'))
                state[k+'.q'],state[k+'.scale'] = q,s
    return store(path,state,dict(kind='two-decision-carry',engine=code(),cfg=model.cfg,
              training=report,precision='int8' if compressed else 'float32'))


def load(path):
    info,weights = read(path)
    require(info['kind']=='two-decision-carry' and info['engine']==code(), 'changed policy')
    model = Player(**info['cfg'])
    layers = {}
    if info['precision']=='int8':
        for k,m in model.named_modules():
            if not isinstance(m,nn.Linear):
                continue
            q = weights.pop(k+'.q')
            s = weights.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),
                    'invalid signed parameters')
            weights[k+'.weight'] = q.float()*s[:,None]
            layers[k] = Quantized(q,s,weights[k+'.bias'])
    else:
        require(info['precision']=='float32', 'precision')
    require(all(torch.isfinite(v).all() for v in weights.values()), 'nonfinite model')
    model.load_state_dict(weights,strict=True)
    for k,m in layers.items():
        replace(model,k,m)
    return model.eval(),info


def check():
    torch.set_num_threads(1)
    torch.manual_seed(41209)
    worst = 0.
    count = 0
    for n in (2,6,9):
        for d in (2,3):
            shape = (5,n,d)
            opts = dict(dtype=torch.float64)
            a = torch.randn(5,n+1,requires_grad=True,**opts)
            b = torch.randn(*shape,requires_grad=True,**opts)
            c = torch.rand(*shape,**opts)
            root = torch.rand(5,**opts)
            normal,active = backup(b,c,root)
            g = .5*(estimated(a,normal)+estimated(a[:,1:],active))
            literal = torch.zeros_like(g)
            for j in (0,1):
                p = a[:,j:].softmax(1)
                q = b[:,:,j:].softmax(2)
                if j==0:
                    literal = literal+.5*p[:,0]*root
                for first in range(n):
                    i = first+1-j
                    for second in range(j,d):
                        literal = literal+.5*p[:,i]*q[:,first,second-j]*c[:,first,second]
                        count += len(root)
            vals = [g-literal]
            for x,y in zip(torch.autograd.grad(g.sum(),(a,b),retain_graph=True),
                           torch.autograd.grad(literal.sum(),(a,b)),strict=True):
                vals.append(x-y)
            worst = max(worst,*(float(t.detach().abs().max()) for t in vals))
            old = backup(b,c,root,True)
            changed = c.clone()
            changed[...,1:] += 100.
            new = backup(-b,changed,root,True)
            require(all(torch.equal(x,y) for x,y in zip(old,new)), 'terminal leakage')
            a0,b0 = decide(a,b,True)
            require(bool((a0>0).all() and (b0>0).all()), 'active policy')
            grads = torch.autograd.grad(objective(a,normal.detach(),active.detach()),(a,))
            require(all(torch.isfinite(v).all() for v in grads), 'nonfinite gradient')
            x = torch.rand(3,n,d,INPUT)
            model = Player().eval()
            perm = torch.randperm(d)
            require(torch.allclose(model(x)[:,:,perm],model(x[:,:,perm]),atol=2.e-6),
                    'action order')
    require(worst<1.e-12, 'exact expectation or gradient')
    print('directly summed transitions',count,'maximum value or derivative error',worst)


if __name__ == '__main__':
    check()
