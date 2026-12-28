"""Learn a complement-invariant continuation energy from cofactor statistics.

Each node is an active response. Edges carry the empirical distributions
of their joint derivatives. A permutation-equivariant network emits an
offset and pairwise interactions. Optional signed squares of latent pair
fields introduce fourth-order terms without a dense fourth-order tensor.
"""
from moments import (DIM,sha,raw,Path,bits,require,time,describe,np,indices,code as data)
from negotiation import torch,nn,F,read,store,quantized,dynamic,replace


def code():return sha(Path(__file__).read_bytes()+data().encode())


class Layer(nn.Module):
    def __init__(self,h,mode):
        super().__init__()
        self.mode=mode
        self.normalize=nn.LayerNorm(h)
        self.up=nn.Linear(h*(4 if mode=='triples' else 3),h)
        self.down=nn.Linear(h,h)

    def forward(self,x):
        b,n,_,h=x.shape
        y=self.normalize(x)
        avg=y.mean(2,keepdim=True)
        fields=[y,avg.expand_as(y),avg.transpose(1,2).expand_as(y)]
        if self.mode=='triples':
            # Each mode pair can receive messages via any third mode.
            z=y.permute(0,3,1,2)
            relation=(z@z.transpose(2,3)).permute(0,2,3,1)/n
            fields.append(relation)
        return x+self.down(F.silu(self.up(torch.cat(fields,-1))))


def expand(parameters,signs):
    mu,j=parameters
    # j is symmetric with zero diagonal. Each unordered pair occurs
    # twice. The two halves combine into a single Walsh coefficient.
    b,p,n,_=j.shape
    weights=signs[:,:,None]*signs[:,None,:]
    energies=(j.reshape(b*p,n*n)@weights.flatten(1).T).reshape(b,p,-1)*.5
    center=energies[:,0]
    if p>1:
        variation=energies[:,1:].square()-.5*j[:,1:].square().sum((-2,-1)).unsqueeze(-1)
        center=center+variation[:,::2].sum(1)-variation[:,1::2].sum(1)
    return mu[:,None]+center


class Network(nn.Module):
    def __init__(self,h=40,depth=2,latent=4,mode='triples'):
        super().__init__()
        self.config=dict(h=h,depth=depth,latent=latent,mode=mode)
        self.nodes=nn.Sequential(nn.Linear(DIM,h),nn.SiLU(),nn.Linear(h,h))
        self.layers=nn.ModuleList([Layer(h,mode) for _ in range(depth)])
        self.norm=nn.LayerNorm(h)
        self.mu=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))
        self.fields=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1+latent))

    def forward(self,d):
        x=self.nodes(d)
        for cell in self.layers:x=cell(x)
        x=self.norm(x)
        scale=d[:,0,0,49]*4.-1.
        # The center scales with the number of internal joins. Cost
        # variation with individual polarities need not scale linearly.
        mean=(12.+5.*self.mu(x.mean((1,2))).flatten())*scale
        a=self.fields(x).permute(0,3,1,2)
        n=x.size(1)
        off=1.-torch.eye(n)[None,None]
        j=(a+a.transpose(2,3))*off/max(n,2)
        return mean,j


def publish(net,path,meta,q8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if q8:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='wire-polarities',version=code(),config=net.config,
                                precision='int8' if q8 else 'float32',meta=meta))


def restore(path):
    h,w=read(path)
    require(h['kind']=='wire-polarities' and h['version']==code(),'wrong model version')
    net=Network(**h['config'])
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


@torch.no_grad()
def fields(net,c):
    batches={}
    for u in c.splits:
        if u==c.root:continue
        active=indices(c.active[u])
        batches.setdefault(len(active),[]).append((u,describe(c,u,active)))
    result={}
    for task in batches.values():
        mu,z=net(torch.from_numpy(np.stack([v for _,v in task])))
        for (u,_),val,field in zip(task,mu.tolist(),z.numpy(),strict=True):
            result[u]=(val,field)
    return result


def energy(params,spins):
    mean,j=params
    b=j.shape[0]
    pair=(spins[:,None,:]*spins[:,:,None]).reshape(len(spins),-1)
    v=pair@j.reshape(b,-1).T*.5
    ret=mean+v[:,0]
    if b>1:
        change=v[:,1:]**2-.5*(j[1:]**2).sum((1,2))[None,:]
        ret+=change[:,::2].sum(1)-change[:,1::2].sum(1)
    return ret
