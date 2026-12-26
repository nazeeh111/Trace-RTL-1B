"""Independent metamorphic checks of learned decoder symmetries and export."""
from fibers import Problem,actions,random_case
from spectrum import (Decoder,Policy,observe,conditional,bundle,restore,torch,
                      np,check,address)
from pathlib import Path
import random
import tempfile
import time
import json


def permute(batch,order):
    out=[]
    for x,p in batch:
        values=tuple(x[i] for i in order)
        out.append((values,Problem(values,p.allowed,p.mask)))
    def rename(a):
        i,j,k=a
        u,v=order[i],order[j]
        if u>v and k!=4:k=2*(k&1)+(k>>1)
        return min(u,v),max(u,v),k
    table={op:i for i,op in enumerate(actions(len(order)))}
    return out,[table[rename(op)] for op in actions(len(order))]


def exchange(batch):
    return [(x,Problem(x,(a,c,b,d),p.mask)) for x,p in batch for a,b,c,d in [p.allowed]]


def reorder(batch):
    rows=batch[0][1].mask.bit_length()
    def bitrev(u):return int(format(u,'0%db'%rows)[::-1],2)
    out=[]
    for x,p in batch:
        values=tuple(map(bitrev,x))
        out.append((values,Problem(values,tuple(map(bitrev,p.allowed)),bitrev(p.mask))))
    return out


def test():
    torch.set_num_threads(1)
    torch.manual_seed(771)
    t=time.process_time()
    rng=random.Random(8231)
    trials=0;peak=0.;qerr=0.
    with tempfile.TemporaryDirectory() as d:
        directory=Path(d)
        for mode in ['plain','polarity','unsigned','local','full']:
            arch=dict(width=24,layers=2,mode=mode)
            net=Decoder(**arch)
            checkpoint={'architecture':arch}
            bundle(directory/'sample.safetensors',net,checkpoint)
            bundle(directory/'int8.safetensors',net,checkpoint,int8=True)
            cpu=Policy(directory/'sample.safetensors')
            q8=Policy(directory/'int8.safetensors')
            for n,m in [(3,8),(4,13),(6,61),(7,78),(9,220)]:
                batch=[random_case(rng,n,m) for _ in range(3)]
                x=observe(batch)
                perm=list(range(n));rng.shuffle(perm)
                alternative,keys=permute(batch,perm)
                torch.testing.assert_close(observe(alternative),x[:,keys],atol=1.e-3,rtol=1.e-3)
                torch.testing.assert_close(observe(exchange(batch)),x,atol=1.e-3,rtol=1.e-3)
                torch.testing.assert_close(observe(reorder(batch)),x,atol=1.e-3,rtol=1.e-3)
                base,dist=conditional(*net(x,n),n)
                check(torch.isfinite(base).all() and not dist.isnan().any(),'non-finite probabilities')
                if n>6:check((dist[:,1].exp()==0).all(),'unobserved hazard')
                objective=base[:,0].mean()
                net.zero_grad()
                objective.backward()
                check(all(p.grad is not None and torch.isfinite(p.grad).all()
                          for p in net.parameters()),'unstable adjoint')
                first=cpu.predict(batch)[:,address(n)]
                moved=cpu.predict(alternative)[:,address(n)]
                loaded=q8.predict(batch)[:,address(n)]
                err=abs(moved-first[:,keys]).max()
                peak=max(peak,float(err))
                qerr=max(qerr,float(abs(loaded-first).max()))
                check(np.isfinite(loaded).all() and err<.005 and
                      np.max(abs(first-base.detach().numpy()))<1.e-5,'permutation or export')
                trials+=first.size
    print(json.dumps(dict(action_scores=trials,max_permutation_error=peak,
                          max_quantized_difference=qerr,cpu=time.process_time()-t)))


if __name__=='__main__':test()
