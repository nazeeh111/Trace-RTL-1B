"""A conditional energy for synthesizing unseen multi-output circuits.

Each live predicate pays a context-dependent charge once. The learned
vector of each use depends on the equation *consuming* that predicate.
A bounded nonlinear response makes substitutions interact in either
direction. The model does not receive a list of candidate circuits.
"""
from channels import (EDGE,EXTRA,WIDTH,code as channels,Path,np,sha,require,inflate,ints)
from negotiation import (add,torch,nn,F,long,read,store,quantized,dynamic,replace,
                         code as helpers,softmax)
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+channels().encode()+helpers().encode())


def flat(rows,k):return np.concatenate([r[k] for r in rows])


@dataclass
class Energy:
    price:torch.Tensor
    response:torch.Tensor
    signal:torch.Tensor

    def array(self):return tuple(np.ascontiguousarray(x.detach().numpy(),np.float64)
                                for x in (self.price,self.response,self.signal))


class Space:
    def __init__(self,rows):
        sizes=np.asarray([[len(r[k]) for k in ('out','local','dep')] for r in rows],np.int64)
        offsets=sizes.cumsum(0)-sizes
        self.n,self.m,self.e=map(int,sizes.sum(0))
        self.parent=long(np.repeat(np.arange(self.n),np.concatenate([np.diff(r['cols']) for r in rows])))
        self.owner=long(np.repeat(np.arange(self.m),np.concatenate([np.diff(r['rows']) for r in rows])))
        self.child=long(flat(rows,'dep')+np.repeat(offsets[:,0],sizes[:,2]))
        self.x=torch.from_numpy(np.column_stack((flat(rows,'x'),flat(rows,'extra'))))
        self.edge=torch.from_numpy(flat(rows,'edges'))
        self.base=torch.from_numpy(flat(rows,'local')).float()*.266
        self.out=torch.from_numpy(flat(rows,'out')).float()
        self.off=offsets
        self.children=torch.bincount(self.owner,minlength=self.m).float().clamp_min(1.)[:,None]
        require(self.x.shape==(self.m,WIDTH+EXTRA) and self.edge.shape==(self.e,EDGE),'feature dimensions')


class Messages(nn.Module):
    """Messages over *potential* uses. No implementation or target is visible."""
    def __init__(self,h):
        super().__init__()
        d=h//2
        self.send=nn.Linear(h,d)
        self.gate=nn.Linear(EDGE,d)
        self.competition=nn.Linear(h,1)
        self.update=nn.Sequential(nn.Linear(h+d*3+2,h),nn.SiLU(),nn.Linear(h,h))
        self.norm=nn.LayerNorm(h)

    def forward(self,h,x):
        p=softmax(self.competition(h).flatten(),x.parent,x.n)
        small=self.send(h)
        inside=add(small*p[:,None],x.parent,x.n)
        gate=self.gate(x.edge).sigmoid()
        context=add(gate*inside[x.child],x.owner,x.m)/x.children
        mass=p[x.owner]
        count=add(mass,x.child,x.n)
        outside=add(small[x.owner]*mass[:,None]*gate,x.child,x.n)/(1.+count[:,None])
        context=torch.cat((h,inside[x.parent],context,outside[x.parent],
                            count[x.parent,None].log1p(),x.out[x.parent,None]),1)
        return self.norm(h+self.update(context))


class Potential(nn.Module):
    def __init__(self,width=40,depth=1,rank=6,coupled=True):
        super().__init__()
        require(8<=width<=256 and 0<=depth<=5 and 1<=rank<=32,'architecture')
        self.config=dict(width=width,depth=depth,rank=rank,coupled=coupled)
        self.lift=nn.Sequential(nn.Linear(WIDTH+EXTRA,width),nn.SiLU(),
                                nn.Linear(width,width),nn.LayerNorm(width))
        self.stack=nn.ModuleList(Messages(width) for _ in range(depth))
        self.equation=nn.Linear(width,1+rank)
        self.request=nn.Sequential(nn.Linear(width+EDGE,width//2),nn.SiLU(),nn.Linear(width//2,rank))
        # Begin close to the classical price, preserving signal in
        # the interaction gradients at initialization.
        with torch.no_grad():
            self.equation.weight[0].mul_(.05)
            self.equation.bias[0]=0.

    def forward(self,x):
        h=self.lift(x.x)
        for layer in self.stack:h=layer(h,x)
        z=self.equation(h)
        base=x.base*torch.exp(1.15*z[:,0].tanh())
        response=.90*z[:,1:].tanh()/self.config['rank']
        signal=3.*self.request(torch.cat((h[x.owner],x.edge),1)).tanh()
        if not self.config['coupled']:response=response*0.
        return Energy(base,response,signal)


def live_program(f,plan):
    """Precompute selectors for training, with one copy per active equation."""
    f.plan(plan)
    p=np.zeros(f.m)
    p[plan]=1.
    _,use,_=f.demand(p)
    active=np.flatnonzero(use)
    ids=plan[active]
    edges=np.flatnonzero(np.repeat(p*np.repeat(use,np.diff(f.cols)),np.diff(f.rows)))
    target=np.searchsorted(active,f.dep[edges])
    require(np.array_equal(active[target],f.dep[edges]),'missing predicate')
    return ints(ids),ints(edges),ints(target)


class Programs:
    def __init__(self,space,rows):
        choices=[]
        edges=[]
        targets=[]
        counts=[]
        start=0
        for (_,a,e),row in zip(space.off,rows,strict=True):
            for active,u,v in row['sites']:
                choices.append(active+a)
                edges.append(u+e)
                targets.append(v+start)
                counts.append(len(active))
                start+=len(active)
        self.eq=long(np.concatenate(choices))
        self.edge=long(np.concatenate(edges))
        self.user=long(np.concatenate(targets))
        self.circuit=long(np.repeat(np.arange(len(counts)),counts))
        self.n=len(counts)

    def evaluate(self,params):
        demand=add(params.signal[self.edge],self.user,len(self.eq))
        change=(params.response[self.eq]*F.softsign(demand)).sum(1)
        return add(params.price[self.eq]*(1.+change),self.circuit,self.n)


def export(net,path,metadata,q8=False):
    weights={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(weights.pop(k+'.weight'))
                weights[k+'.int8']=q
                weights[k+'.scale']=s
    return store(path,weights,dict(kind='conditional-equations',config=net.config,meta=metadata,
                 version=code(),precision='int8' if q8 else 'float32'))


def restore(path):
    info,weights=read(path)
    require(info['kind']=='conditional-equations' and info['version']==code(),'different model')
    net=Potential(**info['config'])
    changed={}
    if info['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=weights.pop(k+'.int8')
                s=weights.pop(k+'.scale')
                changed[k]=dynamic(q,s,weights.get(k+'.bias'))
                weights[k+'.weight']=q.float()*s[:,None]
    else:require(info['precision']=='float32','precision')
    net.load_state_dict(weights)
    for k,layer in changed.items():replace(net,k,layer)
    return net.eval(),info

