"""Numerical checks independent of published weights and task corpora."""
from pathlib import Path
import sys,itertools,random
import torch
from virtual import Graph,ROOT,np
for d in ('phase','relation','agent','recover','backbone','choice'):
    sys.path.insert(0,str(ROOT/d))
sys.path.append(str(ROOT))
from duel import Rival
from operand import PURE,Empty,Operands,DENSE
from prior import encode
from specification import Problem,axes
from train_operand import size
from package import quantize_model

def conservation():
    from phase.frontier import profile
    rng=random.Random(902)
    count=0
    for n in (3,5,9):
        for _ in range(16):
            g=Graph(n)
            for _ in range(n*6):
                a,b=[rng.randrange(2,len(g.gates)*2) for i in range(2)]
                g.AND(a,b)
            g.out=[2*(len(g.gates)-1)]*2+[2,2,5,2*(n+1)]
            g=g.prune()
            y=np.array([0.]+[rng.random() for _ in g.gates[1:]])
            used=set(a>>1 for a in g.out)
            for q in g.gates[n+1:]:
                used.update(u>>1 for u in q)
            y[[i for i in range(len(y)) if i not in used]]=0.
            x,ref,labels=profile(g,y)
            if len(x)!=len(g.gates) or not np.isfinite(x).all():raise AssertionError('features')
            assert labels[-1]>=y[-1]
            count+=1
    print('amortized area conserved across',count,'graphs with repeated pins')

def comparator():
    net=Rival().eval()
    x=torch.randn(50,net.mu.numel())
    t=torch.rand(50)
    i=torch.arange(0,50,2);j=i+1
    for model in (net,quantize_model(net)):
        a,_=model(x,t,i,j)
        b,_=model(x,t,j,i)
        assert torch.allclose(a,-b,atol=2.e-6)
    print('antisymmetric comparison verified in float and dynamic int8')

def tokens():
    rng=random.Random(2301)
    scratch=Operands().eval()
    assert size(DENSE)==1007427145
    cases=0
    for n in (2,3,5,8):
        m,x=axes(n)
        batch=[]
        for _ in range(5):
            f,h=rng.sample(range(1,1<<min(16,m.bit_length())),2)
            r=(m&~(f|h),f&~h,h&~f,f&h)
            p=Problem(x,r,m)
            batch.append((x,p))
        obs=encode(batch,Empty())
        class Dummy:
            def __call__(self,x):return torch.randn(len(x),x.shape[1]**2*5)
        z=encode(batch,Dummy())
        assert (obs[...,PURE]==z[...,PURE]).all()
        a=scratch(torch.tensor(obs),n)
        assert torch.equal(a,scratch(torch.tensor(z),n))
        perm=rng.sample(range(n),n)
        swap=[(tuple(v[j] for j in perm),p) for v,p in batch]
        b=scratch(torch.tensor(encode(swap,Empty())),n)
        pairs=list(itertools.combinations(range(n),2))
        keys=[]
        for i,j in pairs:
            u,v=perm[i],perm[j]
            ops=(0,1,2,3,4) if u<v else (0,2,1,3,4)
            ix=pairs.index(tuple(sorted((u,v))))
            keys.extend(5*ix+k for k in ops)
        assert torch.allclose(a[:,keys],b,atol=1e-5)
        cases+=len(batch)
    print('tested permutation and zero dependence on auxiliary predictions for',cases,'scratch states')

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(113)
    with torch.no_grad():
        conservation();comparator();tokens()
