"""Independent checks for conditioning, observation isolation and node prices."""
from posterior import Score,Price,code,TYPE,Path,atoms,condition,np,torch
from statistics_graph import Graph
from package import store
import math,tempfile

def example(i):
    g=Graph(6)
    net=g.AND(2+i%2,4+(i//2)%2)
    net=g.AND(net,6+(i//4)%2)
    g.out=[net,net^1,g.AND(net,10),g.AND(net^1,9),g.AND(8,13)]
    return g.prune()

def check(work,mode,q8):
    graphs=[example(k) for k in range(6)]
    a,x=zip(*(atoms(g) for g in graphs))
    data=torch.tensor(np.stack(x))
    c=torch.tensor(np.stack([t.sum(0) for t in a]))
    net=Price(mode=mode)
    net.calibrate(data)
    path=work/'demo.safetensors'
    store(path,net.state_dict(),dict(features=code(),kind=TYPE,config=dict(mode=mode)))
    learner=Score(path,q8)
    original=learner.estimate(graphs)
    rows=[learner.record(g) for g in graphs]
    mu=torch.tensor([r['mu'] for r in rows])
    h=torch.tensor([r['h'] for r in rows])
    noise=torch.tensor([r['noise'] for r in rows])
    covariance=h@h.T+torch.diag(noise**2)
    y=mu+torch.tensor([.18,-.09,.12,0.,0.,0.])
    if not q8:
        m,k,_=net(data,c)
        torch.testing.assert_close(m,mu)
        torch.testing.assert_close(k,covariance)
    # Compute a dense conditional using only observed values. Use NaNs for
    # unobserved prices so that test leakage will make the checks fail.
    for n in range(4):
        if n:
            area=math.exp(float(y[n-1]))
            learner.observe(graphs[n-1],area)
            learner.receive(rows[n-1],area*4.)
        assert len(learner.seen)==n
        targets=y.clone()
        targets[n:]=float('nan')
        mean,variance=condition(mu,covariance,targets,n)
        estimates=learner.estimate(graphs)
        predicted=torch.tensor([e[0] for e in estimates[n:]])
        uncertainty=torch.tensor([e[3] for e in estimates[n:]])
        # Quantized activations can have a different scale for a batch.
        if not q8:
            torch.testing.assert_close(predicted.log(),mean,atol=4.e-6,rtol=2.e-5)
            torch.testing.assert_close(uncertainty.square(),variance,atol=4.e-6,rtol=2.e-5)
        for area,delay,charges,std in estimates:
            assert min(area,delay,std)>0 and (charges>=0).all()
            assert np.isclose(charges.sum(),area,rtol=2.e-6)
        if mode=='independent':assert torch.equal(predicted,torch.tensor([e[0] for e in original[n:]]))
    for invalid in (0.,-3.,float('nan'),float('inf')):
        try:learner.observe(graphs[4],invalid)
        except ValueError:continue
        raise AssertionError('invalid measurement accepted')
    learner.clear()
    assert not learner.seen and all(e[0]==p[0] for e,p in zip(original,learner.estimate(graphs),strict=True))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(311)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ['conditional','independent']:
            for q8 in [False,True]:check(Path(tmp),name,q8)
    print('sequential and direct prediction agree, positive costs sum to area, cache resets')
