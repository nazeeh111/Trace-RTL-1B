"""Predict mode pairings by message passing over data transitions.

No original mode index, bit position, net name or opcode is an input.
The bypass decision is a diagonal action. Inference emits a matching and
then orients each link to share either a predicate or data transitions.
"""
from weave import (np,Path,code as grammar,sha,lru_cache,check,identity,build,advance,
                   initial,axes,controls,Graph,raw,Table)
from chooser import torch,nn,F,store,read,dynamic,quantized,replace,file_sha,FORGE
import ctypes as C
import math

KIND='trace-mode-alignment-v1'
NATIVE=24
DIM=28


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_name('links.cpp').read_bytes()+
               (FORGE/'recover/package.py').read_bytes()+grammar().encode())


@lru_cache(None)
def library():
    native=C.CDLL(str(Path(__file__).with_name('_links.so'))).links
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    native.argtypes=[C.c_int,C.c_int,arr(np.int32),C.c_int,arr(np.float32)]
    native.restype=C.c_int
    return native


def observe(data):
    n,w=data.shape
    check(1<n<=128 and 1<=w<=512,'matrix')
    part=np.empty((n,n,NATIVE),np.float32)
    check(library()(n,w,np.ascontiguousarray(data,np.int32),NATIVE,part)==1,'too many directed transitions')
    x=np.empty((n,n,DIM),np.float32)
    x[:,:,:NATIVE]=part
    x[:,:,24]=np.log2(n)/7
    x[:,:,25]=np.log2(w+1)/9
    x[:,:,26]=np.eye(n)
    x[:,:,27]=np.minimum(part[:,:,10]*w/n,4.)
    check(np.isfinite(x).all(),'invalid transition features')
    return x


class Pass(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.across=nn.Linear(d,2*d+1)
        self.pool=nn.Linear(3*d,d)
        self.update=nn.Linear(3*d,d)
        self.norm=nn.LayerNorm(d)

    def forward(self,x):
        d=x.shape[-1]
        v,e,s=self.across(x).split([d,d,1],-1)
        # Soft competition and a max/mean context at each endpoint.
        w=s.softmax(2)
        m=self.pool(torch.cat([(w*v).sum(2),e.mean(2),e.amax(2)],-1))
        msg=m[:,:,None]+m[:,None,:]
        return self.norm(x+F.silu(self.update(torch.cat([x,x.transpose(1,2),msg],-1))))


class Alignment(nn.Module):
    def __init__(self,width=32,rounds=2,blind=False):
        super().__init__()
        check(8<=width<=128 and 0<=rounds<=5,'model size')
        self.cfg=dict(width=width,rounds=rounds,blind=blind)
        self.start=nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width))
        self.layers=nn.ModuleList([Pass(width) for _ in range(rounds)])
        self.end=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,obs):
        if self.cfg['blind']:
            obs=obs.clone()
            obs[:,:, :,10:24]=0
            obs[:,:,:,27]=0
        x=self.start(obs)
        for layer in self.layers:x=layer(x)
        a=self.end(x).squeeze(-1)
        return (a+a.transpose(1,2))*.5


def save(net,dest,training,int8=False):
    state=dict(net.state_dict())
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(dest,state,dict(kind=KIND,structure=code(),training=training,config=net.cfg,
                                 precision='int8' if int8 else 'float32'))


def restore(file):
    info,state=read(file)
    check(info['kind']==KIND and info['structure']==code(),'wrong link policy')
    net=Alignment(**info['config'])
    check(all(torch.isfinite(a).all() for a in state.values()),'invalid weights')
    edits={}
    if info['precision']=='int8':
        for k,m in net.named_modules():
            if not isinstance(m,nn.Linear):continue
            q=state.pop(k+'.int8')
            s=state.pop(k+'.scale')
            state[k+'.weight']=q.float()*s[:,None]
            edits[k]=dynamic(q,s,state[k+'.bias'])
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in edits.items():replace(net,k,v)
    return net.eval(),info


def transition(x,y):
    return {(a>>1,b^(a&1)) for a,b in zip(x,y,strict=True) if a!=b}


def orient(s,pairs):
    rows=s.data.tolist()
    cost={}
    def test(seq):
        signature=tuple(seq)
        if signature in cost:return
        pattern,_,_=controls(s,signature)
        g=Graph(s.k)
        from routing import selector
        selector(g,tuple(range(2,2*s.k+1,2)),pattern,{})
        union=set()
        for i,j in signature:union.update(transition(rows[i],rows[j]))
        cost[signature]=len(g.gates)-s.k-1+sum(3 if a and b>1 else 1 for a,b in union)
    parts=[(transition(rows[i],rows[j]),transition(rows[j],rows[i])) for i,j in pairs]
    # Pick signed directions to maximize overlap, including non-neighbor interactions.
    for rev in [False,True]:
        used=set()
        decided=[None]*len(pairs)
        for j in (reversed(range(len(pairs))) if rev else range(len(pairs))):
            left,right=parts[j]
            flip=len(right-used)<len(left-used)
            decided[j]=pairs[j][::-1] if flip else pairs[j]
            used.update(right if flip else left)
        test(decided)
    test(pairs)
    for j in range(s.k):
        bits=(np.arange(len(s.fibers))>>j)&1
        ones=np.bincount(s.fibers,weights=bits)
        total=np.bincount(s.fibers)
        sides=np.where(ones==0,0,np.where(ones==total,1,-1))
        if all(sides[a]*sides[b]==0 and sides[a]+sides[b]==1 for a,b in pairs):
            test([(b,a) if sides[a] else (a,b) for a,b in pairs])
    return min(cost,key=cost.get)


@torch.no_grad()
def scores(net,data):
    x=observe(data)
    if isinstance(net,str):
        if net=='distance':return x[:,:,4]-np.eye(len(x))
        if net=='reuse':return x[:,:,4]+x[:,:,11]+x[:,:,22]-2*x[:,:,10]-(np.eye(len(x))*4.)
        if net=='size':return -x[:,:,10]*(3-2*x[:,:,17])-np.eye(len(x))*4
        raise ValueError('unknown policy')
    a=net(torch.from_numpy(x[None]))[0].numpy()
    check(np.isfinite(a).all(),'invalid inference')
    return a


def matching(score,cap=False,alternate=0):
    n=len(score)
    i,j=np.triu_indices(n,1)
    # Each link spends both rows. A bypass keeps one available.
    bye=score.diagonal()
    weight=score[i,j]-.5*(bye[i]+bye[j])
    rank=np.argsort(-weight,kind='stable')
    chosen=[]
    free=set(range(n))
    minimum=max(1,n//4)
    for ordinal,edge in enumerate(rank):
        u,v=int(i[edge]),int(j[edge])
        if u not in free or v not in free:continue
        if alternate and ordinal<min(alternate,len(rank)-1) and len(rank)>n:continue
        if cap and len(chosen)>=minimum and weight[edge]<=0:break
        free.difference_update((u,v))
        chosen.append((u,v))
        if len(free)<=1:break
    return chosen


def decoder(net,cap=False,alternate=0,shuffle=False):
    def step(s,d):
        if s.n>128 or s.n==2:return identity(s)
        a=scores(net,s.data)
        if shuffle:
            order=np.random.default_rng(3371+d).permutation(s.n)
            a=a[order][:,order]
        return orient(s,matching(a,cap,alternate if d==0 else 0))
    return step


def test():
    from tablegen import FAMILIES,create
    from weave import replay
    import time
    torch.set_num_threads(1)
    torch.manual_seed(643)
    net=Alignment()
    begin=time.process_time()
    rng=np.random.default_rng(16)
    count=0
    size=0
    for family in FAMILIES['train']:
        for j in range(6):
            t=create(family,j)
            if t is None:continue
            s=initial(t)
            if s.n<=1:continue
            x=observe(s.data)
            for i in range(s.n):
                for v in range(s.n):
                    if i==v:continue
                    p=transition(s.data[i].tolist(),s.data[v].tolist())
                    check(round(x[i,v,10]*t.width)==len(p),'distinct switch count')
            # Permute rows, lanes and signed data literals independently.
            perm=rng.permutation(s.n)
            lanes=rng.permutation(t.width)
            ids=np.r_[0,rng.permutation(t.inputs)+1]
            phases=np.r_[0,rng.integers(2,size=t.inputs)]
            z=s.data[perm][:,lanes]
            u=2*ids[z>>1]+((z&1)^phases[z>>1])
            check(np.max(np.abs(x[perm][:,perm]-observe(u)))<1e-4,'feature invariance')
            a=scores(net,s.data)
            b=scores(net,u)
            check(np.max(np.abs(a[perm][:,perm]-b))<1e-4,'network equivariance')
            for policy in (net,'distance','reuse','size'):
                g,h=build(t,decoder(policy,cap=bool(j%2)))
                check(g.binary()==replay(t,h).binary(),'replay')
                count+=1
                size+=len(g.gates)-g.n-1
    print('tested',count,size,time.process_time()-begin)


if __name__=='__main__':test()
