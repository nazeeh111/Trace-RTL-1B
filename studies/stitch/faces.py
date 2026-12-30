"""Learn instructions from joint output permissions at four neighboring rows.

Each ordered cofactor square contributes an embedding indexed only by
the joint domains at its corners modulo signed permutations of the two
output bits. A gate proposal points to a corner. The two orientations
receive identical weights, even for the lifetime decision. Selection
always requires an independent witness checker.
"""
from residual import HERE,sha,Path,C,check,Problem,Solution
from live import pack,observe,WIDTH,AUX,code as prior,moves
from retirement import wiring,torch,nn,F,np,lru_cache
from collections import Counter
from functools import partial
import math

VOCAB=6960


def version():return sha(Path(__file__).read_bytes()+(HERE/'orbits.cpp').read_bytes()+prior().encode())


@lru_cache(None)
def library():
    lib=C.CDLL(str(HERE/'_orbits.so'))
    check(lib.vocabulary()==VOCAB,'cofactor vocabulary')
    ptr=lambda t:np.ctypeslib.ndpointer(t,flags='C_CONTIGUOUS')
    lib.faces.argtypes=[C.c_int]*3+[ptr(np.uint64),C.c_int,ptr(np.int32),ptr(np.int32),ptr(np.float32)]
    lib.faces.restype=C.c_int
    return lib


def faces(batch):
    b,n,w,data=pack(batch)
    faces=b*n*(n-1)*4
    size=faces*min(1<<(n-2),64*w)
    check(size<2**31,'capacity')
    offsets=np.empty(faces+1,np.int32)
    ids=np.empty(size,np.int32)
    weights=np.empty(size,np.float32)
    used=library().faces(b,n,w,data,size,offsets,ids,weights)
    check(0<=used<=size and offsets[-1]==used,'incompatible table')
    return tuple(map(torch.from_numpy,(ids[:used].copy(),offsets,weights[:used].copy())))


def truth(batch,mode):
    x,r=observe(batch)
    q=faces(batch) if mode!='features' else None
    return torch.from_numpy(x),torch.from_numpy(r),q


def normal(data,mu,sd):return torch.clamp((data-mu)/sd,-8,8)


class Net(nn.Module):
    def __init__(self,width=32,dim=12,mode='both',rounds=1):
        super().__init__()
        check(mode in ('both','faces','features') and 0<=rounds<=4,'network setting')
        self.width,self.mode,self.dim,self.rounds=width,mode,dim,rounds
        self.register_buffer('mu',torch.zeros(WIDTH))
        self.register_buffer('sd',torch.ones(WIDTH))
        self.register_buffer('tag',torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.],[0.,0.]]))
        if mode!='features':
            self.embed=nn.EmbeddingBag(VOCAB,dim,mode='sum',include_last_offset=True)
            self.open=nn.Linear(dim,width,bias=False)
            self.parity=nn.Linear(2*dim,width,bias=False)
        if mode!='faces':
            self.hot=nn.Linear(WIDTH,width)
            self.local=nn.Linear(AUX,width,bias=False)
        self.orient=nn.Linear(2,width)
        self.pair=nn.Linear(width,width)
        self.here=nn.Linear(width,width,bias=False)
        self.wire=nn.ModuleList(nn.Linear(width,width) for _ in range(rounds))
        self.edges=nn.ModuleList(nn.Linear(width,width) for _ in range(rounds))
        self.loop=nn.ModuleList(nn.Linear(width,width,bias=False) for _ in range(rounds))
        self.decision=nn.Linear(width,width)
        self.value=nn.Linear(width,1)
        self.move=nn.Linear(width,1)
        self.update=nn.Linear(width,width)
        self.last=nn.Linear(width,width,bias=False)
        self.fiber=nn.Linear(1 if mode=='faces' else AUX,width,bias=False)
        self.consume=nn.Linear(width,1)

    def forward(self,n,x,r,q):
        b=x.size(0)
        p=n*(n-1)//2
        joins,left,right=wiring(n)
        # Both input directions run through the same local kernel.
        flag=torch.stack((self.tag,self.tag.flip(1)),1)
        local=self.orient(flag)[None,None]
        if self.mode!='features':
            token=self.embed(q[0],q[1],per_sample_weights=q[2]).view(b,p,4,2,-1)
            diag0=token[:,:,0]+token[:,:,3]
            diag1=token[:,:,1]+token[:,:,2]
            parity=self.parity(torch.cat((diag0,diag1),-1))
            local=local+torch.cat((self.open(token),parity.unsqueeze(2)),2)
        if self.mode!='faces':
            mixed=self.hot(normal(x,self.mu,self.sd))+self.local(r[:,:,0])
            local=local+mixed.view(b,p,5,1,-1)
        local=local.relu()
        high=local.amax(2).amax(2)
        h=local+(self.pair(high)+self.here(high.amax(1))[:,None])[:,:,None,None]
        for w,e,l in zip(self.wire,self.edges,self.loop,strict=True):
            # Produce one message per ordered endpoint and collect at wires.
            side=h.relu().amax(2)
            group=side.new_full((b,n,n,self.width),0.)
            group[:,left,right]=side[:,:,0]
            group[:,right,left]=side[:,:,1]
            by_wire=w(group.amax(2))
            updates=torch.stack((by_wire[:,left],by_wire[:,right]),2)
            h=h+e(h.relu())+(updates+l(updates.flip(2)))[:,:,None]
        h=h.reshape(b,p*5,2,-1).relu()
        edge=h.mean(2)
        hidden=self.decision(edge).relu()
        gate=self.move(hidden).squeeze(-1)
        estimate=self.value(hidden.amax(1)).squeeze(-1)
        a,c=self.last(h).unbind(2)
        endpoints=torch.stack((torch.zeros_like(a),a,c,a+c),2)
        fibers=r[:,:,:,:1] if self.mode=='faces' else r
        life=self.consume((self.update(hidden)[:,:,None]+endpoints+self.fiber(fibers)).relu()).squeeze(-1)
        return gate,life,estimate


def joint(y,allowed):
    z,l,v=y
    # Each gate gets its policy mass once regardless of the number of
    # feasible retirement patterns.
    choices=l.masked_fill(~allowed,-1.e4).log_softmax(-1)
    return z.unsqueeze(-1)+choices,v


class Policy:
    def __init__(self,model):
        self.net=model.eval()
        self.stats=Counter()

    @torch.inference_mode()
    def score(self,batch):
        n=len(batch[0][0])
        self.stats.update(frontiers=len(batch),batches=1,wide=(n>8)*len(batch))
        x,r,q=truth(batch,self.net.mode)
        z,l,_=self.net(n,x,r,q)
        h=l.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(-1)
        check(torch.isfinite(z).all() and torch.isfinite(h).all(),'nonfinite proposal')
        return z.numpy(),h.numpy(),r[:,:,:,0].numpy().astype(bool)


def settings(net):return {k:getattr(net,k) for k in ('width','mode','dim','rounds')}


def save(path,net,meta,int8=False):
    from package import store,quantized
    state={k:t.detach().cpu().contiguous() for k,t in net.state_dict().items()}
    if int8:
        for k,v in net.named_modules():
            if isinstance(v,(nn.Linear,nn.EmbeddingBag)):
                q,scale=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=scale
    return store(path,state,dict(kind='cofactor-faces-v1',version=version(),config=settings(net),
                       precision='int8' if int8 else 'float32',meta=meta))


def load(path):
    from package import read,replace,dynamic
    info,state=read(path)
    check(info['kind']=='cofactor-faces-v1' and info['version']==version(),'wrong cofactor model')
    net=Net(**info['config'])
    check((state['sd']>0).all() and all(torch.isfinite(v).all() for v in state.values()),'weights')
    updates={}
    if info['precision']=='int8':
        for k,v in net.named_modules():
            if isinstance(v,(nn.Linear,nn.EmbeddingBag)):
                q=state.pop(k+'.int8')
                scale=state.pop(k+'.scale')
                check(q.dtype==torch.int8 and (scale>0).all(),'invalid quantization')
                state[k+'.weight']=q.float()*scale[:,None]
                if isinstance(v,nn.Linear):updates[k]=dynamic(q,scale,state.get(k+'.bias'))
    else:check(info['precision']=='float32','unknown format')
    net.load_state_dict(state,strict=True)
    for k,v in updates.items():replace(net,k,v)
    return net.eval(),info
