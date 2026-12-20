"""Independent checks for the grouped LP, rounding and graph network."""
from check_dividend import example,brute,product
from pricing_lp import solve,UNIT
from allocation import features,Network,batch,torch
import numpy as np

def check():
    r=np.random.default_rng(9723)
    torch.set_num_threads(1)
    torch.manual_seed(7349)
    net=Network().eval()
    count=plans=0
    for n in range(1,10):
        for _ in range(5):
            g=example(n,r)
            items=list(product(*(range(a,b) for a,b in zip(g.start,g.start[1:]))))
            oracle=min(brute(g,q) for q in items)
            plans+=len(items)
            sel,lp=solve(g)
            pick,mip=solve(g,integer=True)
            assert lp['integer_bound']<=oracle<=brute(g,pick)<=oracle+n
            assert lp['optimum']<=mip['optimum']+1.e-6
            assert not mip['fractional']
            assert 0<=lp['rounding']+1.e-6<=(g.n+g.k)*1.e-6+1.e-6
            assert brute(g,sel)>=oracle
            z=g.evaluate(r.normal(size=g.k))
            assert z.bound<=lp['optimum']+1.e-6
            x=features(g)
            obs,s,t,nodes=batch([(g,x)])
            order=torch.randperm(g.k)
            labels=torch.randperm(nodes)
            with torch.inference_mode():
                y=net(obs,s,t,nodes)
                z=net(obs[order],labels[s[order]],labels[t[order]],nodes)
                torch.testing.assert_close(y[order],z,atol=2.e-6,rtol=1.e-6)
                two=net(*batch([(g,x),(g,x)]))
                torch.testing.assert_close(two,torch.cat((y,y)),atol=2.e-6,rtol=1.e-6)
            count+=1
    print('Checked',count,'graphs against',plans,'extractions, permutations and disjoint batches')
if __name__=='__main__':check()
