import transport_net as net
from transport_net import (np,check,Path,torch,F,Match,load,save,
                           artificial,observe,expected_terms,assign,transport)
from fold import create,realize,replay
import tempfile


def test():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(193)
    rng=np.random.default_rng(123)
    model=Match()
    cases=0
    for i in range(18):
        t=create(('sign','swap','logical','pad','triangular','bundle')[i%6],i)
        if t is None:continue
        p,y=artificial(t,805+i)
        d=observe(p)
        order=rng.permutation(p.n)
        two=torch.eye(p.n)[order]
        score=expected_terms(d,two)
        check(abs(float(score)-p.price(order))<.01,'hard price')
        # Exact expectation over independent row choices for a product
        # distribution where only one lane is randomized.
        other=two.clone()
        other[0]=two[1]
        bad=order.copy()
        bad[0]=order[1]
        need=.75*p.price(order)+.25*p.price(bad)
        check(abs(float(expected_terms(d,.75*two+.25*other))-need)<.01,'soft expectation')
        g,record=realize(p.t,[p.action(order)])
        replay(p.t,record)
        zs,q=model(d)
        loss=F.cross_entropy(zs[-1],torch.tensor(y))+q+expected_terms(d,transport(zs[-1]))/p.n
        loss.backward()
        check(all(w.grad is not None and torch.isfinite(w.grad).all() for w in model.parameters()),
              'missing gradient')
        model.zero_grad()
        cases+=1
    with torch.inference_mode(),tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'test.safetensors'
        z=model(d)[0][-1]
        for int8 in (False,True):
            save(model,f,dict(test=True),int8)
            pred=load(f)[0](d)[0][-1]
            err=float((z-pred).abs().max())
            check(err<.08 if int8 else err==0.,'serialization')
            print('quantized',int8,err)
    print('checked',cases,'operators, prices, derivatives, precision')


if __name__=='__main__':test()
