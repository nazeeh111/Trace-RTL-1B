"""Compact regression tests for consistency, split isolation and feedback."""
from ballot import (Forecast,LearnedForecast,both,cdf,decisions,overlap,committee,np,
    torch,math,require,Path,Jurors,Joint,SIZE,AIG)
from cohort import (parents,Field,Site,library,recipes,CAP)
from response_basis import bases
from variants import sequence,Alternative
from comparison import aggregate
from argparse import ArgumentParser


def probabilities():
    rho=np.linspace(-.99,.99,17)[:,None]
    a=np.zeros((len(rho),6))
    b=np.zeros((len(rho),1))
    got=both(a,b,rho)
    want=.25+np.arcsin(rho)/(2*math.pi)
    np.testing.assert_allclose(got,np.broadcast_to(want,a.shape),rtol=1.e-12)
    a[:]=np.linspace(-4.,4.,6)
    b[:,0]=np.linspace(-2.,2.,17)
    np.testing.assert_allclose(both(a,b,np.zeros_like(rho)),cdf(a)*cdf(b),rtol=1.e-10)
    # Strong positive versus negative area / delay association
    assert both(a,b,rho*0.+.95).sum()>both(a,b,rho*0.-.95).sum()


def posterior():
    mu=np.log(np.array([[100.,2.],[112.,1.8],[90.,2.1]]))
    # Only report 0 area can inform circuit 2 delay. Circuit 1 is unrelated.
    cov=np.eye(6)*.01
    cov[0,5]=cov[5,0]=.006
    old=LearnedForecast(mu,np.full_like(mu,.1),cov).check()
    assume=old.conditional(None,[(0,(100.*math.exp(.1),2.))])
    np.testing.assert_allclose(assume.mean[2,1],mu[2,1]+.06)
    np.testing.assert_allclose(assume.mean[1],mu[1])
    np.testing.assert_allclose(assume.std[2,1],.08)
    both_seen=old.conditional(None,[(0,None),(1,(115.,1.9))])
    np.testing.assert_allclose(both_seen.mean[2],mu[2])
    assert old.conditional(None,[]) is old
    try:old.conditional(None,[(0,(1.,1.))]*2)
    except ValueError:pass
    else:raise AssertionError('duplicate report')
    torch.manual_seed(442)
    v=torch.ones((5,SIZE+12))
    model=Joint().eval()
    with torch.no_grad():
        mean,sd=model(v)
        m,c=model.panels(v[None])
        torch.testing.assert_close(m[0],mean)
        torch.testing.assert_close(c[0].diag().sqrt().reshape_as(sd),sd)
        assert torch.linalg.eigvalsh(c[0]).min()>0


def tables():
    for mass,b,t in bases():
        for truth,entries in enumerate(t):
            for s,p in entries:
                result=0
                for i,q in enumerate(b):
                    if s>>i&1:result|=q
                assert truth==result^(15 if p else 0)
    for name in ('original','hybrid','expanded','signed','basis','travel'):
        assert len(list(sequence(name)))==CAP
    assert list(sequence('original'))==list(recipes())


def leakage(book):
    split={k:parents(book,k) for k in ('fit','dev','transfer')}
    ids=[i for rows in split.values() for i,r in rows]
    parents_all=[r['digest'] for rows in split.values() for i,r in rows]
    tags=[r['tag'] for rows in split.values() for i,r in rows]
    assert len(set(ids))==len(set(parents_all))==len(ids)
    assert len(set(tags))==len(ids)
    assert all(i<3200 or 3900<=i<4096 for i in ids)
    fit={r['family'] for i,r in split['fit']+split['dev']}
    test={r['family'] for i,r in split['transfer']}
    assert fit.isdisjoint(test)
    assert len(split['transfer'])==99
    lib=library()
    site=Site.synthetic(split['fit'][0][1])
    a=Field(site,lib).explore()
    b=Alternative(site,lib,'original').explore()
    assert a.seal()==b.seal() and a.prior==b.prior
    hashes=[a.prior[1],a.prior[0],next(h for h in a.plan if not isinstance(a.plan[h]['cell'],str))]
    assert len(dict(a.check(hashes)))==len(hashes)
    jurors=Jurors.explore(a,dict(joint=[Joint().eval()]))
    names=['blend','joint']
    def experiment(alternative):
        def observe(keys):
            return {h:dict(area=500. if h!=other else alternative,slack=.2) for h in keys}
        return decisions(jurors,names,names,observe)[0]
    initial=jurors.static(names)
    other=jurors.keys[initial['prior'][0]]
    original=experiment(500.)
    for h in original['prior']+original['hardware']+original['small']:
        if h in original['joint_adapt']:continue
        other=h
        revised=experiment(5.)
        assert original['joint_adapt']==revised['joint_adapt']
    print('parents',{k:len(rows) for k,rows in split.items()},'queries',a.queries,len(a.graph))


def fallback():
    row=dict(parent='a',reference='a',metrics=dict(a=dict(area=100.,slack=0.),
         b=dict(area=20.,slack=-.001),c=dict(area=70.,slack=0.),d=dict(area=120.,slack=1.)),
         nominated=dict(policy=['b','c','d'],control=['d','a','b']))
    report=aggregate([row],'policy')
    assert abs(report['methods']['policy']['mean']-30.)<1.e-6 and report['methods']['control']['mean']==0
    row['metrics']['a']['slack']=-.1
    assert aggregate([row])['methods']['policy']['mean']==0


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    probabilities()
    posterior()
    tables()
    fallback()
    leakage(a.book)
    print('checks passed')

