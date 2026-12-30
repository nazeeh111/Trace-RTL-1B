"""Learn one first submission and a complementary unordered pair.

Once the donor's candidate outcomes are known, every triple can be
scored. Sum the expected cost exactly, with one conditional distribution
over companions for each possible first ticket. No ranking is sampled.
Inference fixes the first mode, then the conditional mode of the pair.
"""
from block_price import (
    Path, Quantized, DIM, nn, np, net, quantized, read, replace, store,
    torch, require, sha, code as features_code,
)
from block_moves import lru_cache
from itertools import combinations

INPUTS = 9+24+DIM+14
PAIR = 7


def code():
    return sha(Path(__file__).read_bytes()+features_code().encode())


def descriptor(obs,n,tree,size):
    """All features are available before technology mapping."""
    context,pins,count,x,mass = obs
    graph = (mass[:,None]*x).sum(0)/count
    info = tree.description()
    extra = info['resources']
    jump = tree.jump
    nodes,depth = size
    shape = np.asarray([
        nodes/(n+1)/24.,depth/(n+1)/3.,nodes/count-1.,depth/100.,
        extra/n,info['reuse']/n/4.,info['depth']/n,
        sum(d>1 for d in jump)/n,max(jump)/n,sum(jump)/(n*n),
        sum(d==2 for d in jump)/n,sum(d>=4 for d in jump)/n,
        sum(j==d for j,d in enumerate(jump,1))/n,
        sum(d!=e for d,e in zip(jump,jump[1:]))/n,
    ],np.float32)
    return np.concatenate((context,pins.mean(0),pins.std(0),graph,shape))


def describe(cells,encodings,entries):
    """Entries hold (cell index, program, gate count and logic depth)."""
    n = entries[0][1].n
    x = np.stack([descriptor(cells[i],n,p,s) for i,p,s in entries])
    require(x.shape==(len(entries),INPUTS) and np.isfinite(x).all(), 'candidate features')
    pairs = np.zeros((len(x),len(x),PAIR),np.float32)
    signatures = [t.inventory() for _,t,_ in entries]
    for i,j in combinations(range(len(x)),2):
        a,p,(size,depth) = entries[i]
        b,q,(size2,depth2) = entries[j]
        u,v = signatures[i],signatures[j]
        shared = len(u&v)/max(1,len(u|v))
        same = sum(d==e for d,e in zip(p.jump,q.jump,strict=True))/n
        values = [a==b,encodings[a]==encodings[b],p==q,shared,same,
                  abs(size-size2)/(8*n),abs(depth-depth2)/(2*n)]
        pairs[i,j] = pairs[j,i] = values
    return torch.from_numpy(x),torch.from_numpy(pairs)


@lru_cache(None)
def partners(m):
    require(3<=m<=24, 'portfolio size')
    return torch.tensor([list(combinations([j for j in range(m) if i!=j],2))
                         for i in range(m)],dtype=torch.long)


class Portfolio(nn.Module):
    def __init__(self,width=32,mode='set'):
        super().__init__()
        require(12<=width<=96 and mode in ('set','unary','individual'),'set model')
        self.cfg = dict(width=width,mode=mode)
        self.embed = net(INPUTS,width,width)
        self.mix = nn.Sequential(nn.Linear(width*3,width),nn.LayerNorm(width),
                                 nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.unary = nn.Linear(width,2)
        self.relation = net(2*width+PAIR,width,1)

    def forward(self,x,r):
        h = self.embed(x)
        z = self.mix(torch.cat((h,h.mean(1,keepdim=True).expand_as(h),
                               h.amax(1,keepdim=True).expand_as(h)),2))
        first,other = self.unary(z).unbind(-1)
        m = first.shape[1]
        j,k = partners(m).unbind(-1)
        if self.cfg['mode']=='individual':
            other = first
        score = other[:,j]+other[:,k]
        if self.cfg['mode']=='set':
            left,right = z[:,:,None,:],z[:,None,:,:]
            # Symmetry in the two partners is exact.
            pair = self.relation(torch.cat([r,(left-right).abs(),left*right],-1)).squeeze(-1)
            i = torch.arange(m)[:,None]
            score = score+pair[:,i,j]+pair[:,i,k]+pair[:,j,k]
        return first,score


def selection(first,second):
    i = first.argmax(1)
    rows = torch.arange(len(i))
    jk = second[rows,i].argmax(-1)
    companions = partners(first.size(1))[i,jk]
    return torch.cat([i[:,None],companions],1)


def objective(first,second,cost,individual=False):
    """Expected cost plus entropy regularization and first-ticket training."""
    q = first.log_softmax(1)
    p = q.exp()
    first_cost = (p*cost).sum(1)
    entropy1 = (p*q).sum(1)
    preferred = (-cost/.04).softmax(1)
    aux = -(preferred*q).sum(1)
    if individual:
        return (first_cost+.012*entropy1+.01*aux).mean()
    j,k = partners(first.size(1)).unbind(2)
    label = torch.minimum(cost[:,:,None],torch.minimum(cost[:,j],cost[:,k]))
    log_cond = second.log_softmax(2)
    conditional = log_cond.exp()
    joint = p[:,:,None]*conditional
    best_cost = (joint*label).sum((1,2))
    entropy2 = (joint*log_cond).sum((1,2))
    return (.4*first_cost+.6*best_cost+.012*entropy1+.005*entropy2+.01*aux).mean()


def save(path,model,report,compressed=False):
    state = model.state_dict()
    if compressed:
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q,s = quantized(state.pop(k+'.weight'))
                state[k+'.q'],state[k+'.scale'] = q,s
    return store(path,state,dict(kind='complementary-carry',engine=code(),cfg=model.cfg,
              training=report,precision='int8' if compressed else 'float32'))


def load(path):
    info,weights = read(path)
    require(info['kind']=='complementary-carry' and info['engine']==code(),'changed policy')
    model = Portfolio(**info['cfg'])
    layers = {}
    if info['precision']=='int8':
        for k,op in model.named_modules():
            if not isinstance(op,nn.Linear):
                continue
            q = weights.pop(k+'.q')
            s = weights.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),
                    'invalid signed parameters')
            weights[k+'.weight'] = q.float()*s[:,None]
            layers[k] = Quantized(q,s,weights[k+'.bias'])
    else:
        require(info['precision']=='float32','precision')
    require(all(torch.isfinite(v).all() for v in weights.values()),'nonfinite model')
    model.load_state_dict(weights,strict=True)
    for k,op in layers.items():
        replace(model,k,op)
    return model.eval(),info


def check():
    torch.set_num_threads(1)
    torch.manual_seed(71571)
    cases = 0
    error = 0.
    for m in (3,6,12,18):
        count = (m-1)*(m-2)//2
        a = torch.randn(2,m,dtype=torch.float64,requires_grad=True)
        b = torch.randn(2,m,count,dtype=torch.float64,requires_grad=True)
        cost = torch.rand(2,m,dtype=torch.float64)
        actual = objective(a,b,cost)
        prob = a.detach().softmax(1)
        chosen = b.detach().softmax(2)
        pref = (-cost/.04).softmax(1)
        total = 0.
        for i,items in enumerate(partners(m).tolist()):
            w = prob[:,i]
            total = total+(.012*w-.01*pref[:,i])*w.log()+.4*w*cost[:,i]
            for h,(j,k) in enumerate(items):
                require(i not in (j,k) and j<k,'invalid partner')
                weight = chosen[:,i,h]
                best = cost[:,[i,j,k]].amin(1)
                total = total+w*weight*(.6*best+.005*weight.log())
                cases += 2
        error = max(error,abs(actual.item()-total.mean().item()))
        require(error<1.e-10,'expected cost')
        grads = torch.autograd.grad(actual,(a,b))
        require(all(torch.isfinite(t).all() for t in grads),'score gradient')
        perm = torch.randperm(m)
        policy = Portfolio().eval()
        x = torch.rand(2,m,INPUTS)
        r = torch.rand(2,m,m,PAIR)
        r = r+r.transpose(1,2)
        u = selection(*policy(x,r))
        v = perm[selection(*policy(x[:,perm],r[:,perm][:,:,perm]))]
        require(torch.equal(u[:,0],v[:,0]) and torch.equal(
                u[:,1:].sort(1).values,v[:,1:].sort(1).values), 'candidate ordering')
    print('ordered-first triples',cases,'maximum error',error)


if __name__ == '__main__':
    check()
