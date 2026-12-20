"""Action-order symmetry, normalized output, ablations and finite gradients."""
from train_arbiter import Arbiter,loss,WIDTH,torch,quantize_model
from arbitrate import PURE

def check():
    torch.set_num_threads(1);torch.manual_seed(29481)
    x=torch.randn(7,75,WIDTH+3)
    order=torch.randperm(75)
    labels=torch.tensor([[2,2,1],[2,3,0],[3,3,1],[-1,2,0],[-1,3,0],[2,3,0],[3,3,0]])
    goals=torch.full((7,75),255,dtype=torch.uint8)
    good=labels[:,0]>=2
    goals[good,1]=3;goals[good,17]=3
    for name in ('full','nosparse','compact','sparse','blend','prior'):
        model=Arbiter(method=name)
        model.fit(x.flatten(0,1))
        scores=model(x)
        reordered=model(x[:,order])
        for j,(p,q) in enumerate(zip(scores,reordered,strict=True)):
            torch.testing.assert_close(p[:,order] if j%2==0 else p,q,atol=4.e-6,rtol=1.e-5)
            torch.testing.assert_close(p.exp().sum(1),torch.ones(len(x)))
        # Measure absence of the sparse logit as a functional property.
        other=x.clone();other[:,:,-1]=torch.randn_like(other[:,:,-1])*10
        if name in ('nosparse','compact'):
            torch.testing.assert_close(scores[0],model(other)[0],atol=0,rtol=0)
        torch.testing.assert_close(model(x,'off')[0],model(other,'off')[0],atol=0,rtol=0)
        changed=x.clone()
        changed[:,:,len(PURE):WIDTH]=10
        torch.testing.assert_close(model(x,'hide')[0],model(changed,'hide')[0],atol=0,rtol=0)
        val=loss(model,x,goals,labels,5)
        val.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
                   if name!='blend' or all(p is not v for v in model.delta.parameters()))
        assert torch.isfinite(quantize_model(model)(x)[0]).all()
    print('Six ablations passed functional removal, ordering, probability, gradient and int8 tests')
if __name__=='__main__':check()
