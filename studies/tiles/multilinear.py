"""Exactly differentiate shared logic costs under a product of mode laws.

For U the set of local instructions used by any mode, write
c(U)=sum_{S superset U} w(S). For a fixed column,
P(U subset S)=product_i sum_{t in S} p_it. Within each mode the
four columns can be arbitrarily correlated, as the objective adds
their costs. Across modes this calculation requires independence.

c is the cost in the finite expression library. Technology mapping,
global control decoding and physical fanout can all change real area.
"""
from basis import (library,require,raw,sha,np,math,itertools,Path,lru_cache,
                   code as terms,cpu,random)
from gauge import torch,nn,F


def code():return sha(Path(__file__).read_bytes()+terms().encode())


def transform(cost):
    a=np.array(cost,dtype=np.int64)
    require(a.shape==(65536,),'all subsets required')
    src=a.copy()
    for k in range(16):
        v=a.reshape(-1,2,1<<k)
        v[:,0]-=v[:,1]
    rec=a.copy()
    for k in range(16):
        v=rec.reshape(-1,2,1<<k)
        v[:,0]+=v[:,1]
    require(np.array_equal(rec,src),'inverse')
    idx=np.flatnonzero(a)
    incidence=(idx[None,:]>>np.arange(16,dtype=np.int64)[:,None])&1
    return incidence,a[idx]


@lru_cache(None)
def weights(dtype=torch.float32):
    mask,w=transform(list(library().cost))
    return torch.as_tensor(mask,dtype=dtype),torch.as_tensor(w,dtype=dtype)


def expectation(p):
    """p is (..., n modes, 16 symbols), return (...)."""
    mask,w=weights(p.dtype)
    return torch.sum((p@mask).prod(-2)*w,-1)


def marginal(p):
    """Exact value if one symbol is pinned. Avoid division by zero."""
    mask,w=weights(p.dtype)
    a=p@mask
    head=torch.ones_like(a[...,:1,:])
    before=torch.cat([head,a[...,:-1,:].cumprod(-2)],-2)
    after=torch.cat([a[...,1:,:].flip(-2).cumprod(-2).flip(-2),head],-2)
    return (w*before*after)@mask.T


def brute(cost,probs):
    n=len(probs)
    idx=[np.flatnonzero(r) for r in probs]
    total=0.
    for key in itertools.product(*idx):
        row=0
        v=1.
        for i,j in enumerate(key):
            v*=probs[i,j]
            row|=1<<j
        total+=v*cost[row]
    return total


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    rng=np.random.default_rng(183)
    cost=library().cost
    t=cpu()
    a=[]
    for n in range(1,6):
        for k in range(7):
            p=rng.random((n,16))
            p[p.argsort(-1).argsort(-1)>=3]=0.
            p/=p.sum(1,keepdims=True)
            ref=brute(cost,p)
            x=torch.tensor(p,dtype=torch.float64,requires_grad=True)
            y=expectation(x)
            grad,=torch.autograd.grad(y,x)
            independent=marginal(x)
            torch.testing.assert_close(grad,independent,atol=1e-10,rtol=1e-12)
            require(abs(y.item()-ref)<1e-10,'expectation')
            one=p.copy()
            for i in range(n):
                for j in range(16):
                    one[i]=np.eye(16)[j]
                    exact=brute(cost,one)
                    require(abs(exact-grad[i,j].item())<1.e-9,'conditional cost')
                    a.append(abs(exact-grad[i,j].item()))
                one[i]=p[i]
    p=torch.randn(256,14,16).softmax(-1)
    p[:128]=F.one_hot(p[:128].argmax(-1),16).float()
    f=expectation(p)
    error=float((f.double()-expectation(p.double())).abs().max())
    gerror=float((marginal(p).double()-marginal(p.double())).abs().max())
    require(max(error,gerror)<.001,'precision')
    print('pass',len(a),'symbols',len(weights()[1]),'max errors',max(a),error,gerror,'cpu',cpu()-t)


if __name__=='__main__':verify()
