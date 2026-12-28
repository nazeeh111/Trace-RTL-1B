"""Gauge-equivariant price messages for realizing modes together.

An edge presents the explicit demands of two instructions. We can
compute the least common formula price for *pairs* cheaply, without
a circuit or any three-output program search on a new parent. The
model learns how these local compatibilities change in the full set.
"""
from gauge import (torch,nn,F,smooth,np,inputs,invert,digits,json,Path,sha,raw,
                   require,read,store,quantized,dynamic,replace,code as representation)
from matrix import outputs
from capability import mask,lru_cache,itertools,library


def code():return sha(Path(__file__).read_bytes()+representation().encode())


@lru_cache(None)
def terms():
    # Each of four truth rows can force zero, one or neither.
    return tuple((a,b) for a in range(16) for b in range(16) if not a&b)


@lru_cache(None)
def enumerate_pairs():
    lib=library()
    dom=terms()
    allowed=np.array([mask(e) for e in dom],np.int32)
    prices=np.full((81,81),255,dtype=np.int32)
    common=np.zeros_like(prices)
    for cover in sorted(lib.bank,key=lambda k:lib.known[k]):
        hits=(allowed&cover)>0
        ok=hits[:,None]&hits[None]
        prices[ok]=np.minimum(prices[ok],lib.known[cover])
        common+=ok & (prices==lib.known[cover])
    require((prices<255).all(),'uncovered control')
    features=np.empty((81,81,8),np.float32)
    for i,(a,b) in enumerate(dom):
        for j,(c,d) in enumerate(dom):
            cost=prices[i,j]
            features[i,j]=[cost/18.,(cost-max(prices[i,i],prices[j,j]))/6.,
              ((a&d)|(b&c)).bit_count()/4.,((a&c)|(b&d)).bit_count()/4.,
              ((a|b)&(c|d)).bit_count()/4.,min(common[i,j],8)*.125,
              int(allowed[i]&allowed[j]!=0),prices[i,i]/18.]
    return features


def describe(values,width):
    unique=list(dict.fromkeys(values))
    lookup=np.asarray([unique.index(r) for r in values])
    locations=[values.index(r) for r in unique]
    features=inputs(values,width)[locations]
    cfg=[v for r in unique for v in (r,invert(r))]
    ids=np.asarray([[terms().index(t) for t in outputs(v)] for v in cfg])
    local=enumerate_pairs()
    pairs=local[ids[:,None,:,None],ids[None,:,None,:]]
    edges=pairs.reshape(len(cfg),len(cfg),72)
    # A one-bit change of opcode can affect the shared logic. Record
    # the fraction of hypercube edges connecting each response pair.
    grid=np.arange(len(values))[:,None]^(1<<np.arange((len(values)-1).bit_length()))
    u=len(unique)
    cross=np.zeros((u,u),np.float32)
    np.add.at(cross,(lookup[:,None],lookup[grid]),1./grid.shape[1])
    cross/=np.bincount(lookup)[:,None]
    aux=np.stack((np.eye(u,dtype=np.float32),cross,cross.T),-1)
    edges=np.concatenate((edges,aux.repeat(2,axis=0).repeat(2,axis=1)),-1)
    return features.reshape(-1,56),edges,locations,lookup


class Couple(nn.Module):
    def __init__(self,d,triples):
        super().__init__()
        self.triples=triples
        self.norm=nn.LayerNorm(d)
        self.edge=smooth((4 if triples else 3)*d,d,d)

    def forward(self,z):
        x=self.norm(z)
        q=x.mean(2,keepdim=True)
        fields=[x,q.expand_as(x),q.transpose(1,2).expand_as(x)]
        if self.triples:
            f=x.permute(0,3,1,2)
            fields.append(((f@f.transpose(2,3))/f.size(-1)).permute(0,2,3,1))
        return z+self.edge(torch.cat(fields,-1))


class Interaction(nn.Module):
    def __init__(self,d=32,depth=2,triples=True,features='all'):
        super().__init__()
        self.config=dict(d=d,depth=depth,triples=triples,features=features)
        self.features=features
        self.atom=smooth(56,d,d)
        self.outgoing=nn.Linear(d,d)
        self.incoming=nn.Linear(d,d)
        self.edge=smooth(75,d,d)
        self.layers=nn.ModuleList(Couple(d,triples) for _ in range(depth))
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,1))

    def matrix(self,atoms,edges):
        b,r,d=atoms.shape
        n=r//2
        if self.features=='relation':edges=F.pad(edges[:,:,:,-3:],(72,0))
        if self.features=='prices':atoms=torch.zeros_like(atoms)
        x=self.atom(atoms)
        z=self.edge(edges)+self.outgoing(x)[:,:,None]+self.incoming(x)[:,None]
        for layer in self.layers:z=layer(z)
        y=self.out(z).reshape(b,n,2,n,2)
        a,c,d,f=[y[:,:,p,:,q] for p,q in itertools.product(range(2),repeat=2)]
        # Decompose a table of four arbitrary pair energies exactly,
        # dropping the sign-independent coefficient. Both directions
        # and the diagonal are retained in the linear terms.
        left=(d+f-a-c).sum(2)
        right=(c+f-a-d).sum(1)
        even=a+f-c-d
        return ((left+right)/n,(even+even.transpose(1,2))*(1.-torch.eye(n)[None])/n)

    def forward(self,atoms,edges,phases):
        bias,coupling=self.matrix(atoms,edges)
        spins=2.*phases-1.
        return (spins*(bias[:,None]+.5*spins@coupling)).sum(-1)


def save(net,path,cfg,quant=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if quant:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='interaction',version=code(),config=net.config,meta=cfg,
                           precision='int8' if quant else 'float32'))


def restore(path):
    h,w=read(path)
    require(h['kind']=='interaction' and h['version']==code(),'model mismatch')
    net=Interaction(**h['config'])
    ops={}
    if h['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                ops[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(h['precision']=='float32','unknown format')
    net.load_state_dict(w)
    for k,op in ops.items():replace(net,k,op)
    return net.eval(),h
