"""A graph network that writes a new binary address for every mode.

Each round transports soft matches between the graph of input data
movements and the hypercube of possible address words. A final assignment
enforces injectivity. Unreachable internal codes never restrict an input.
"""
import ctypes as C
from address import Domain,Path,np,sha,lru_cache,check,version,score
from chooser import torch,nn,F,file_sha,read,store,dynamic,quantized,replace,FORGE

KIND='routing-address-transport-v1'
PAIR=18
SITE=28
HEADS=8


def signature():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('assign.cpp').read_bytes()+
               (FORGE/'recover/package.py').read_bytes()+version().encode())


@lru_cache(None)
def matcher():
    f=C.CDLL(str(Path(__file__).with_name('_assign.so'))).assign_codes
    f.argtypes=[C.c_int,C.c_int,np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS'),
                np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')]
    f.restype=C.c_int
    return f


def assign(scores):
    n,m=scores.shape
    check(1<=n<=m<=512,'matrix')
    result=np.empty(n,np.int32)
    check(matcher()(n,m,np.ascontiguousarray(scores,np.float32),result)==1,'assignment failed')
    check(len(set(result.tolist()))==n and min(result)>=0 and max(result)<m,'bad result')
    return result


@lru_cache(None)
def pop(n):
    return np.asarray([i.bit_count() for i in range(1<<n)],np.float32)


def features(d):
    """Features never use source names, table categories or technology labels."""
    n,m=d.count,d.size
    k=d.t.selectors
    w=d.t.width
    rows=d.active
    ids=d.first
    source=ids[:,None]
    target=np.arange(m)[None,:]
    rank=np.arange(n)[:,None]
    delta=rank-target
    active=(rows>=2)
    fraction=active.mean(1)
    left=np.arange(w)/(max(w-1,1))
    center=(active*left).sum(1)/active.sum(1).clip(1)
    count=np.bincount(d.link,minlength=n)
    last=np.zeros(n,np.int32)
    np.maximum.at(last,d.link,np.arange(len(d.link)))
    label=(rows>>1)
    span=np.zeros((n,d.t.inputs),np.float32)
    i,j=np.where(active)
    np.add.at(span,(i,label[i,j]-1),1.)
    diverse=np.count_nonzero(span,1)/w
    span/=np.linalg.norm(span,axis=1,keepdims=True).clip(1)
    shared=span@span.T
    maxh=1<<k
    pos=source% m
    scalars=[rank/m,target/m,rank/max(1,n-1),source/maxh,n/m,d.k/9,k/9,np.log2(w+1)/9,
             delta/m,abs(delta)/m,rank==target,pos==target,pop(d.k)[rank^target]/d.k,
             pop(d.k)[pos^target]/d.k,target==m-1-pos,rank//2==target//2,
             rank//4==target//4,pop(d.k)[target]/d.k,pop(k)[source]/k,
             count[:,None]/maxh,(last[:,None]-source)/maxh,(count[:,None]==1),
             fraction[:,None],diverse[:,None],center[:,None],shared.mean(1)[:,None],
             (shared@np.arange(n,dtype=np.float32)[:,None])/np.maximum(1.,shared.sum(1,keepdims=True)*n),
             np.mean(rows&1,axis=1)[:,None]]
    x=np.empty((m,m,SITE),np.float32)
    x.fill(0.)
    check(len(scalars)==SITE,'emission dimension')
    for slot,value in enumerate(scalars):x[:n,:,slot]=value
    # The last six terms and the following relation tensor contain the
    # actual data movement. They can be blinded for an address-only control.
    same=np.mean(rows[:,None,:]==rows[None,:,:],axis=-1)
    mask=np.mean(active[:,None,:]==active[None,:,:],axis=-1)
    pair=[source==source.T,pop(k)[source^source.T]/k,
          (source-source.T)/maxh,abs(source-source.T)/maxh,
          (rank-rank.T)/n,abs(rank-rank.T)/n,
          shared,same,mask,shared*same,
          fraction[:,None]-fraction[None,:],center[:,None]-center[None,:],
          diverse[:,None]-diverse[None,:],
          (count[:,None]-count[None,:])/maxh]
    for gap in (1,2,4,8):
        # Fractional agreement at both signs of this displacement.
        if gap>=w:pair.append(np.zeros((n,n),np.float32))
        else:
            delta=np.logical_and(active[:,None,gap:],rows[:,None,gap:]==rows[None,:,:-gap]).mean(-1)
            pair.append(delta-delta.T)
    y=np.zeros((m,m,PAIR),np.float32)
    y[:n,:n]=np.stack(pair,axis=-1)
    return x,y,np.arange(m)<n


@lru_cache(None)
@torch.inference_mode(False)
def transport(m):
    x=torch.arange(m)[:,None]
    y=x.T
    same=x^y
    k=m.bit_length()-1
    hd=torch.tensor(pop(k))[same]
    kernels=[same==1,(x//4==y//4)&(x!=y),hd==1,(x-y)==1,(y-x)==1,
             same==m//2,(x%2==y%2)&(x!=y),same==(m-1)]
    slot=torch.stack(kernels).float()
    return (slot/slot.sum(-1,keepdim=True).clamp_min(1)).contiguous()


def relax(z,valid,count=3):
    # A dummy row has no preference. Dummy rows compete for holes in
    # the code with the same total mass as a real row.
    x=torch.where(valid[...,None],z,0.)
    for _ in range(count):
        x=F.log_softmax(x,dim=-1)
        x=x-torch.logsumexp(x,dim=-2,keepdim=True)
    return x


class Match(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.update=nn.Sequential(nn.Linear(h+2*HEADS+2,h),nn.SiLU(),nn.Linear(h,h))
        self.norm=nn.LayerNorm(h)
        self.score=nn.Linear(h,1)

    def forward(self,node,relation,mask):
        a=self.score(node).squeeze(-1)
        soft=relax(a,mask,2).exp()*mask[...,None]
        # Each head biases a different binary relation between addresses.
        # A second channel estimates the effect in the opposite direction.
        h=relation@soft[:,None]
        slots=transport(a.shape[1])
        messages=(h@slots).permute(0,2,3,1)
        transpose=(relation.transpose(-1,-2)@soft[:,None]@slots.transpose(-1,-2)).permute(0,2,3,1)
        x=torch.cat([node,messages,transpose,a[...,None],soft[...,None]],dim=-1)
        return self.norm(node+self.update(x)),a


class Assembler(nn.Module):
    def __init__(self,width=24,layers=2,blind=False):
        super().__init__()
        self.cfg=dict(width=width,layers=layers,blind=blind)
        self.site=nn.Sequential(nn.Linear(SITE,width),nn.SiLU(),nn.Linear(width,width))
        self.link=nn.Sequential(nn.Linear(PAIR,width),nn.SiLU(),nn.Linear(width,HEADS)) if layers else None
        self.steps=nn.ModuleList([Match(width) for _ in range(layers)])
        self.last=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
        self.value=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,2))
        self.register_buffer('bits',(torch.arange(SITE)<(22 if blind else SITE)).float())
        self.register_buffer('inputs',(torch.arange(PAIR)<(6 if blind else PAIR)).float())

    def forward(self,x,y,mask):
        h=self.site(x*self.bits)
        aux=[]
        if self.link is not None:
            phi=self.link(y*self.inputs).permute(0,3,1,2)
            live=mask[:,None,None,:]
            adjacency=phi.masked_fill(~live,-1e6).softmax(-1)*live.transpose(-1,-2)
            for step in self.steps:
                h,a=step(h,adjacency,mask)
                aux.append(a)
        z=self.last(h).squeeze(-1)
        p=relax(z,mask)
        n=mask.sum(-1,keepdim=True)
        soft=p.exp()*mask[...,None]
        cluster=torch.cat([(h*soft[...,None]).sum((1,2))/n,
                           (h.mean(2)*mask[...,None]).sum(1)/n],-1)
        return z,p,self.value(cluster),aux


def save(net,path,info,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind=KIND,structure=signature(),network=net.cfg,training=info,
                                 precision='int8' if int8 else 'float32'))


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['structure']==signature(),'assembler revision')
    net=Assembler(**info['network'])
    check(all(torch.isfinite(a).all() for a in state.values())
          and all(torch.equal(state[k],getattr(net,k)) for k in ['bits','inputs']),'network mask')
    edits={}
    if info['precision']=='int8':
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                q,s=state.pop(k+'.int8'),state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for name,v in edits.items():replace(net,name,v)
    return net.eval(),info


@torch.no_grad()
def generate(net,d):
    x,y,mask=(torch.from_numpy(a)[None] for a in features(d))
    z,p,value,aux=net(x,y,mask)
    check(torch.isfinite(p).all() and torch.isfinite(value).all(),'nonfinite')
    codes=assign(p[0,:d.count].numpy())
    return tuple(map(int,codes)),value[0].tolist()


if __name__=='__main__':
    from itertools import permutations
    from tablegen import create,FAMILIES
    import time
    start=time.process_time()
    torch.set_num_threads(1)
    torch.manual_seed(293)
    rng=np.random.default_rng(1423)
    best=0
    for m in range(1,8):
        for n in range(1,m+1):
            for _ in range(10):
                a=rng.normal(size=(n,m)).astype(np.float32)
                def cost(seq):return sum(float(a[i,j]) for i,j in enumerate(seq))
                check(cost(assign(a))==max(cost(p) for p in permutations(range(m),n)),'assignment')
                best+=1
    net=Assembler()
    total=0
    for family in FAMILIES['train']:
        for i in range(5):
            t=create(family,i)
            if t is None:continue
            d=Domain(t)
            c,e=generate(net,d)
            p=score(d,c)[1]
            d.build(c,p)
            total+=1
    print('exhaustive checks',best,'random policies',total,'cpu',time.process_time()-start)
