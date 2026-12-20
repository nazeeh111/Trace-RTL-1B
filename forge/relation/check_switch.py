"""Check routing, residual decoding and CPU int8 against separate implementations."""
from switch_router import grow,moments,residual,Tree
from switch_model import Policy,Base,snapshot,sizes,parameters,compress,expand,signature,part_name,KIND
import switch_live
from operand import PURE
from package import store,sha,quantize_model
from pathlib import Path
from tempfile import TemporaryDirectory
import copy,torch,numpy as np

def reject(f):
    try:f()
    except ValueError:return
    raise AssertionError('invalid input accepted')

def check():
    torch.set_num_threads(1)
    torch.manual_seed(143)
    path=Path(__file__).resolve().parents[1]/'weights/wide-scratch-327.safetensors'
    net=Base(path).net.eval()
    x=torch.randn(56,30,53)
    y=torch.rand(56,30)>.75
    y[:,3]=True
    with torch.no_grad():pred=net(x,4)
    q=moments(x)
    torch.testing.assert_close(q,switch_live.moments(x),rtol=0,atol=0)
    torch.testing.assert_close(q,switch_live.moments(x[:,torch.randperm(x.size(1))]),rtol=0,atol=0)
    g=residual(x,y,pred)
    bias=torch.zeros(len(x),len(PURE),requires_grad=True)
    logits=pred+torch.einsum('bik,bk->bi',x[:,:,PURE],bias)
    logits.log_softmax(1).masked_fill(~y,-torch.inf).logsumexp(1).sum().backward()
    torch.testing.assert_close(g,bias.grad)
    for n in (1,2,4,7):
        tree,labels=grow(q,g,n,minimum=2)
        runtime=switch_live.Tree(tree.tensor(),n)
        assert np.array_equal(labels,runtime(q))
        if n==1:continue
        bad=tree.tensor().clone()
        bad[0,2]=0
        reject(lambda:switch_live.Tree(bad,n))
        reject(lambda:Tree(bad,n))
    original=snapshot(net)
    with TemporaryDirectory() as tmp, torch.no_grad():
        dst=Path(tmp)/'test.safetensors'
        parts=[]
        predictions=torch.empty_like(pred);quantized=torch.empty_like(pred)
        for j in range(n):
            ids=torch.from_numpy(np.flatnonzero(labels==j))
            local=copy.deepcopy(net)
            weights={k:t+.001*torch.randn_like(t) for k,t in original.items()}
            record=compress(weights,original)
            decoded=expand(record,original)
            for k,w in parameters(local).items():
                torch.testing.assert_close(decoded[k],weights[k],atol=3.e-5,rtol=0)
                w.copy_(decoded[k])
            predictions[ids]=local(x[ids],4)
            quantized[ids]=quantize_model(local)(x[ids],4)
            tag=store(dst.with_suffix('')/part_name(j),{k:v.unsqueeze(0) for k,v in record.items()},{})
            parts.append(dict(lo=j,hi=j+1,sha=tag))
        store(dst,{'routing':tree.tensor()},dict(base=sha(path),kind=KIND,code=signature(),
              parameters=sizes(net,n),shards=parts))
        policy=Policy(dst,path,capacity=2)
        torch.testing.assert_close(policy.logits(x,4),predictions)
        assert len(policy.visits)==n and len(policy.cache)==2
        torch.testing.assert_close(Policy(dst,path,int8=True).logits(x,4),quantized)
        torch.testing.assert_close(Policy(dst,path,ablation='off').logits(x,4),pred)
        torch.testing.assert_close(Policy(dst,path,scale=0).logits(x,4),pred,atol=2.e-5,rtol=1.e-5)
        assert not torch.equal(Policy(dst,path,ablation='shuffle').logits(x,4),predictions)
        torch.testing.assert_close(net(x,4),policy.net(x,4))
        from cached_switch import Policy as Serving
        for flag in (False,True):
            for mode in ('','shuffle','off'):
                a=Policy(dst,path,capacity=1,ablation=mode,int8=flag)
                b=Serving(dst,path,capacity=1,ablation=mode,int8=flag)
                for xx in (x,x.flip(0)):
                    torch.testing.assert_close(a.logits(xx,4),b.logits(xx,4),atol=0,rtol=0)
                    assert a.visits==b.visits and len(b.cache)<=1
        q=Serving(dst,path,capacity=n)
        q.logits(x,4)
        reject(lambda:Policy(dst,dst))
        (dst.with_suffix('')/part_name(0)).write_bytes(b'bad shard')
        reject(lambda:Policy(dst,path))
        reject(lambda:policy.logits(x,4))
        reject(lambda:q.logits(x,4))
    print('Gradient, order invariance, two independent routers, float and int8 replay, damaged export checks passed.')

if __name__=='__main__':check()
