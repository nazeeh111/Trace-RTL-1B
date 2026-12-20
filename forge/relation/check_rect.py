"""Check dynamic actions, padded batches, int8 decoding and exact emission."""
import itertools,tempfile
from rect_policy import (Network,Policy,Matrix,torch,Path,moves,padded,decode,KIND,signature)
from package import store
from rectangles import lane,realize
from check_sheets import evaluate

def test():
    torch.manual_seed(147)
    torch.set_num_threads(1)
    tasks=[Matrix(2,1,t,2) for t in itertools.product(range(4),repeat=4) if len(set(t))>1]
    tasks+=[Matrix(2,2,t,2) for t in [(3,7,4,0),(15,7,11,3),(4,3,9,3),(5,10,12,3)]]
    packed=[moves(t,(None,())) for t in tasks]
    net=Network()
    subset=[r for r in packed if r][:20]
    k=max(len(r[0]) for r in subset)
    x,edges,mask=padded(subset,k)
    net.fit(x[mask])
    # Candidate ordering and unrelated padding cannot affect the distribution.
    y=net(x,edges,mask)[0]
    perm=torch.randperm(k)
    z=net(x[:,perm],edges[:,:,perm][:,:,:,perm],mask[:,perm])[0]
    torch.testing.assert_close(z,y[:,perm],atol=2e-6,rtol=1e-5)
    assert not y.exp()[~mask].any()
    for j,s in enumerate(subset):
        n=len(s[0])
        torch.testing.assert_close(net(*padded([s],n))[0][0],y[j,:n])
    def valid(t,ans):
        if ans is None:return 0
        # Independently enumerate inputs of the compiled graph in pin order.
        g=realize(t,ans)
        for i,v in enumerate(evaluate(g)):
            for a in range(1<<g.n):
                col=a&((1<<t.c)-1)
                row=(a>>(t.c+t.p*i))&((1<<t.p)-1)
                assert ((v>>a)&1)==((t.target[col]>>row)&1)
        return 1
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'model.safetensors'
        def save(key):store(path,net.state_dict(),dict(kind=KIND,config={},features=key))
        save(signature())
        for q in [False,True]:
            model=Policy(path,int8=q,beam=2)
            answers=model.programs(tasks+tasks)
            assert answers[:len(tasks)]==answers[len(tasks):]
            n=sum(valid(t,ans) for t,ans in zip(tasks,answers))
            assert n>=248 and model.statistics['matrices']==len(tasks)
        save('changed vocabulary')
        try:Policy(path)
        except ValueError:pass
        else:raise AssertionError('unbound features')
    for bad in [(0,()),(0,(0,0)),(0,(-1,)),(0,(2**10,)),(2,(0,))]:
        try:lane(tasks[0],bad)
        except ValueError:pass
        else:raise AssertionError('invalid program')
    print(len(tasks),'matrices in FP32 and INT8, permutation, masking and corruption checks passed')

if __name__=='__main__':test()
