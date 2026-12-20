"""Check censored supervision, normalization and action equivariance."""
from repair import torch,observed,Net,WIDTH,quantize_model
from train_repair import objective,target

def check():
    torch.set_num_threads(1);torch.manual_seed(520)
    x=torch.tensor([[.1,.4,.5]]*5,dtype=torch.float64)
    y=torch.tensor([[2,2,1],[2,3,0],[3,3,1],[-1,2,0],[-1,3,0]])
    weights=x.log().requires_grad_()
    nll=-observed(weights.log_softmax(1),y)
    torch.testing.assert_close(nll.exp().reciprocal(),x.new_tensor([.1,.1,.4,.9,.5]))
    grad=torch.autograd.grad(nll.sum(),weights)[0]
    want=x-x.new_tensor([[1,0,0],[1,0,0],[0,1,0],[0,4/9,5/9],[0,0,1]])
    torch.testing.assert_close(grad,want)
    assert torch.autograd.gradcheck(lambda z:observed(z.log_softmax(1),y),weights)
    data=torch.randn(5,30,WIDTH+1)
    a=torch.full((5,30),255,dtype=torch.uint8)
    a[:3,4]=9;a[:3,0]=9;a[0,3]=12
    assert target(a).sum()==6
    idx=torch.randperm(a.shape[1])
    for method in ('reach','prior','direct','alone','origin'):
        m=Net(method=method)
        m.normalize(data.flatten(0,1))
        pred,mass,cond=m(data)
        for v in [pred,mass,*cond.unbind(2)]:
            torch.testing.assert_close(v.exp().sum(1),torch.ones(5))
        q,r,s=m(data[:,idx])
        for left,right in [(q,pred[:,idx]),(r,mass),(s,cond[:,idx])]:
            torch.testing.assert_close(left,right,rtol=1.e-5,atol=1.e-6)
        if method=='alone':
            other=data.clone();other[:,:,-1]+=torch.randn(5,30)
            torch.testing.assert_close(pred,m(other)[0])
        if method=='prior':
            torch.testing.assert_close(pred,m(data,True)[0])
        val=objective(m,data,a,y,5,.18)
        val.backward()
        if not all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()):
            raise ArithmeticError('invalid gradient')
        if not torch.isfinite(quantize_model(m)(data)[0]).all():raise ArithmeticError('quantization')
    print('Censoring values and gradients, target sets, five policy variants and quantized outputs passed')
if __name__=='__main__':check()
