"""Permutation equivariance, censored gradients and causal interventions."""
from train_relay import Relay,loss,WIDTH,torch,quantize_model,CHANNELS,unpack,zlib
from latent_cache import compress
from operand import indices,tables

def check():
    torch.set_num_threads(1);torch.manual_seed(57678)
    n=6
    x=torch.randn(7,75,WIDTH+3)
    hidden=torch.randn(7,2*n,2,CHANNELS)
    hidden[:,:,1]*=.00012
    labels=torch.tensor([[2,2,1],[2,3,0],[3,3,1],[-1,2,0],[-1,3,0],[2,3,0],[3,3,0]])
    costs=torch.full((7,75),255,dtype=torch.uint8)
    costs[labels[:,0]>0,1]=3;costs[labels[:,0]>0,17]=3
    q,s=compress(hidden)
    u,v=unpack(zlib.compress(s.numpy().tobytes()+q.numpy().tobytes()),len(x),n)
    assert torch.equal(q,u) and torch.equal(s,v) and torch.all((q.float()*s-hidden).abs()<=.501*s)
    permutation=torch.randperm(n)
    order=(permutation[:,None]*2+torch.arange(2)).flatten()
    with torch.inference_mode():indices(n,x.device)
    left,right,xor,_=tables(n)
    def key(a,b,k):return min(a,b),max(a,b),bool(k)
    units={key(int(a),int(b),k):i for i,(a,b,k) in enumerate(zip(left,right,xor,strict=True))}
    shuffle=[units[key(int(a),int(b),k)] for a,b,k in zip(order[left],order[right],xor,strict=True)]
    for name in ('delta','shared','pure','hide','blind','output'):
        model=Relay(method=name)
        model.fit(x.flatten(0,1))
        scores=model(n,x,hidden)
        shuffled=model(n,x[:,shuffle],hidden[:,order])
        for j,(a,b) in enumerate(zip(scores,shuffled,strict=True)):
            torch.testing.assert_close(a[:,shuffle] if j in (0,2) else a,b,atol=4e-6,rtol=1.e-5)
            torch.testing.assert_close(a.exp().sum(1),torch.ones_like(a[:,0]))
        muted=hidden.clone();muted[:,:,1]=0.
        base=x.clone();base[:,:,-1]=base[:,:,-3]
        actual=model(n,x,hidden,'off')[0]
        torch.testing.assert_close(actual,model(n,base,muted)[0])
        if name=='shared':torch.testing.assert_close(scores[0],actual)
        if name=='output':torch.testing.assert_close(scores[0],model(n,x,muted)[0])
        if name=='delta':assert not torch.allclose(scores[0],model(n,x,muted)[0])
        value=loss(model,n,(x,hidden,costs,labels),5)
        value.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        test=quantize_model(model)(n,x,hidden)[0]
        assert torch.isfinite(test).all()
    print('Signed operand permutation, dynamic int8, displacement intervention, cache and censoring passed')

if __name__=='__main__':check()
