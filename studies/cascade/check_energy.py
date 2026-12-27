"""Cross-check torch, a scalar interpreter, and native construction."""
from generate import energy,build,proxy,predict,view,np,ints,inflate,require,materialize
from potential import live_program,Space,Programs,Potential,restore,export,torch,Energy
from fabric import circuit,Chart,Graph
from squares import contrasts,square
from tempfile import TemporaryDirectory
from pathlib import Path


def rejects(f):
    try:f()
    except ValueError:return
    raise ArithmeticError('accepted corrupted instance')


def barrier():
    # A tiny cost-only graph with two outputs that can share a setup
    # cost of six. No singleton improves on the independent price of ten.
    rec={k:ints(v) for k,v in dict(cols=[0,1,3,5],rows=[0,0,0,1,1,2],dep=[0,0],
               local=[6,5,1,5,1],delay=[1]*5,out=[0,1,1],classes=[0,1,2,1,2]).items()}
    params=proxy(rec)
    for macro,pairs,expected in ((False,False,10),(True,False,8),(False,True,8)):
        trace,stats=build(rec,params,steps=3,check=True,macro=macro,pairs=pairs)
        require(abs(stats['cost'][-1]-.266*expected)<1.e-8 and
                stats['macro']==int(macro) and stats['both_up']==int(pairs),'joint barrier')
        if macro or pairs:
            for i in (1,2):
                x=trace[0].copy()
                x[i]=trace[-1,i]
                require(energy(rec,params,x)>stats['cost'][0],'reverse move')
    return True


def test():
    barrier()
    torch.manual_seed(41)
    torch.set_num_threads(1)
    net=Potential().eval()
    cases=[]
    for i in range(2):
        for name in ('threshold','channel','duel','sticky','tag','packet','token','refresh'):
            g,order,bound=circuit(name,i)
            c=Chart(g,order,style='stream',profile='compact',limit=4,boundaries=bound,audit=True)
            if c.order:cases.append(c)
    g=Graph(2)
    g.out=[g.XOR(2,4),g.AND(2,4)]
    cases.append(Chart(g,[1,2]))
    stats=[0,0,0,0]
    with TemporaryDirectory() as path:
        q=Path(path)/'q.safetensors'
        export(net,q,{},True)
        packed,_=restore(q)
        rows=[]
        for c in cases:
            r=view(c)
            f=inflate(r)
            factors=predict(net,r)
            z=predict(packed,r)
            for params in (proxy(r),factors,z):
                steps=[]
                for opt in (dict(),dict(passes=3),dict(passes=2,steps=5),dict(passes=0,start=r['dp'],
                            steps=3,limit=12),dict(steps=2,limit=1),dict(steps=3,macro=False,pairs=False)):
                    trace,entry=build(r,params,**opt,check=True)
                    stats[0]+=entry['calls']
                    stats[1]+=len(trace)
                    stats[2]+=entry['macro']
                    stats[3]+=entry['pair']
                    for plan in trace:c.realize(f.plan(plan))
                    steps.extend(trace)
                r['sites']=[live_program(f,p) for p in steps]
                space=Space([r])
                labels=Programs(space,[r])
                observed=labels.evaluate(Energy(*map(torch.from_numpy,params))).detach().numpy()
                expected=np.array([energy(r,params,p) for p in steps])
                require(np.allclose(observed,expected,rtol=1.e-9,atol=1.e-10),'torch objective mismatch')
            rows.append(r)
        b=Space(rows)
        expected=[]
        for r in rows:
            t=Space([r])
            expected.extend(Programs(t,[r]).evaluate(net(t)).detach().numpy())
        full=Programs(b,rows).evaluate(net(b))
        require(np.allclose(full.detach().numpy(),expected,rtol=1.e-5),'packed semantics')
        full.sum().backward()
        for par in net.parameters():require(par.grad is not None and torch.isfinite(par.grad).all(),'gradient')
        r=max(rows,key=lambda x:len(x['dep']))
        for k,v in [('dep',-1),('classes',-1),('rows',100000),('out',3)]:
            s={**r,k:r[k].copy()}
            s[k][0]=v
            rejects(lambda:build(s,proxy(r)))
        for k in [0,1,2]:
            p=proxy(r)
            p[k].flat[0]=np.nan
            rejects(lambda:build(r,p))
        assert contrasts((4,5,5,3))['strict']
        assert not contrasts((4,5,4,3))['strict']
        assert contrasts((4,5,2,3))['reversible']
        y={k:dict(edits=e,digest=k,price=1) for k,e in
           zip(['local','rise1','rise2','rise12'],[[],[[1,2]],[[2,3]],[[1,2],[2,3]]])}
        item=dict(arms=y,measurements={k:dict(area=2.,slack=.01) for k in y})
        require(square(item,'rise')['distinct']==4,'test')
        y['rise1']['edits']=[[1,3]]
        rejects(lambda:square(item,'rise'))
    print('PASS',len(cases),'circuits',stats,'charges/traces/macros/pairs')


if __name__=='__main__':test()

