"""Generate cell programs using pin roles, product terms and competing proposals.

The attention distribution spans all gates implementing *either* phase of
one function. This permits alternative consumers to compete before passing
their requests back through the graph. Intermediate attention coefficients
need not be calibrated probabilities.
"""
from fit import torch, Path, check, HERE, digest, np, json, load_file
from generative import KINDS, D, R, sum_at, opposite, nn, F
from safetensors import safe_open
import argparse


def roles(name):
    tag=name.split('_')[0]
    if tag=='input':return []
    if tag=='MUX2':return [(1,-1),(2,-1),(3,-1)] # A, B, S
    if tag.startswith(('AOI','OAI')):
        sizes=sorted(map(int,tag[3:]))
        return [(3+k,term if k>1 else -1) for term,k in enumerate(sizes) for _ in range(k)]
    return [(0,-1)]*int(tag[-1])


def layout(g,table):
    # Pin lists for a gate occupy consecutive positions in the incidence array.
    ends=torch.bincount(g.edge,minlength=len(g.x)).cumsum(0)
    local=torch.arange(len(g.edge),device=g.edge.device)
    local=local-F.pad(ends,(1,0))[g.edge]
    role,group=table[g.gid[g.edge],local].unbind(1)
    which=(group>=0).nonzero().flatten()
    # Only grouped AOI and OAI pins incur the product-term reduction.
    term=torch.unique(4*g.edge[which]+group[which],return_inverse=True)[1]
    return role,which,term


def competition(logits,position,n):
    peak=logits.detach().new_full((n,),-torch.inf)
    peak.scatter_reduce_(0,position,logits.detach(),'amax')
    exp=(logits-peak[position]).exp()
    den=exp.new_zeros(n).index_add_(0,position,exp)
    return (exp/den[position]).unsqueeze(1)


class Exchange(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.pins=nn.Embedding(7,h)
        self.term=nn.Linear(h,h)
        self.join=nn.Linear(h*3,h)
        self.normalize=nn.LayerNorm(h)
        self.intent=nn.Linear(h,2)
        self.cost=nn.Linear(h,h)
        self.need=nn.Linear(h,h)
        self.update=nn.Linear(h*4,h)
        self.refresh=nn.LayerNorm(h)

    def forward(self,x,v,g,masks):
        role,which,term=masks
        pin=v.index_select(0,g.pin)
        weights=1.+.5*torch.tanh(self.pins(role))
        if which.numel():
            product=sum_at(pin.index_select(0,which),term,len(which))
            extra=F.silu(self.term(product)).index_select(0,term)
            pin=pin.index_add(0,which,extra)
        args=sum_at(pin*weights,g.edge,len(x))*g.arity
        proposal=self.join(torch.cat((x,v.index_select(0,g.dst),args),1))
        x=self.normalize(x+F.silu(proposal))
        logits,gate=self.intent(x).unbind(1)
        attention=competition(logits,g.owner,g.size)
        producers=sum_at(self.cost(x)*attention,g.dst,len(v))
        effort=self.need(x)*(attention*gate.sigmoid()[:,None])
        requested=sum_at(effort.index_select(0,g.edge)*weights,g.pin,len(v))
        z=torch.cat((v,opposite(v),producers,requested*torch.sqrt(g.nout)),dim=1)
        return x,self.refresh(v+F.silu(self.update(z)))


class Pins(nn.Module):
    def __init__(self,h=32,steps=3,model='roles'):
        super().__init__()
        check(model in ('roles','flat','unpriced'),'unknown pin model')
        self.mode='no-cost' if model=='unpriced' else model
        self.feature=nn.Linear(D,h)
        self.signal=nn.Linear(R,h)
        self.cell=nn.Embedding(len(KINDS),h)
        self.layers=nn.ModuleList(Exchange(h) for _ in range(steps))
        self.final=nn.Sequential(nn.Linear(h*3,h),nn.SiLU(),nn.Linear(h,1))
        self.used=nn.Linear(h,1)
        table=torch.tensor([roles(k)+[(0,-1)]*(6-len(roles(k))) for k in KINDS])
        if model=='flat':table[:]=torch.tensor([0,-1])
        self.register_buffer('lookup',table,persistent=False)

    def forward(self,g):
        x=F.silu(self.feature(g.x)+self.cell(g.gid))
        v=F.silu(self.signal(g.v))
        masks=layout(g,self.lookup)
        for layer in self.layers:
            x,v=layer(x,v,g,masks)
        value=self.final(torch.cat((x,v.index_select(0,g.dst),v.index_select(0,g.dst^1)),1))
        return value[:,0],self.used(v)[:,0]


def read(path):
    with safe_open(path,framework='pt') as fp:
        cfg=json.loads(fp.metadata()['config'])
    arch=cfg['arch']
    if arch['model'] in ('roles','flat','unpriced'):
        net=Pins(**arch)
    else:
        from fit import Policy
        net=Policy(**arch)
    net.load_state_dict(load_file(path),strict=True)
    return net.eval()


def checked_corpus(path,fold,stop=1200):
    from compare import corpus
    rows,teacher=corpus(path,fold,stop)
    if 'extension' in teacher:
        check(teacher['extension']=={k:digest(HERE/k) for k in ('invent.py','expand.py')},
              'two-cell generator version')
    return rows,teacher


def train(a):
    import learn
    import paths
    old=(learn.Policy,learn.read_model,learn.identity,learn.price,learn.corpus)
    try:
        learn.corpus=checked_corpus
        if a.model in ('roles','flat','unpriced'):
            learn.Policy=Pins
            learn.read_model=read
        keys=['pins.py','paths.py','paths.cpp']
        learn.identity=lambda:dict(old[2](),**{k:digest(HERE/k) for k in keys})
        if a.loss=='integral':
            learn.price=lambda z,items,temp:paths.expected(z,items,temp,a.paths,a.phase)
        learn.run(a)
    finally:
        learn.Policy,learn.read_model,learn.identity,learn.price,learn.corpus=old


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--objective',choices=('imitation','area','mixed'),default='mixed')
    p.add_argument('--model',choices=('roles','flat','unpriced','graph','no-cost'),default='roles')
    p.add_argument('--loss',choices=('demand','integral'),default='integral')
    for name,value in dict(seed=643,width=32,steps=3,epochs=12,batch=12000,pause=-1,stop=1200,
                           ratio=3.,temp=.55,alpha=12.,lr=.0025,paths=2,phase=61).items():
        p.add_argument('--'+name,type=type(value),default=value)
    p.add_argument('--static',action='store_true')
    train(p.parse_args())
