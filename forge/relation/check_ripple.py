"""Check graph interventions against scalar simulation and full truth tables."""
from ripple import Value
from ripple import features,join,responses,Score,KIND,fingerprint,torch,np
from interventions import encode,decode
from check_observe import scalar,Graph
from package import store
from retrieve import apply
from guided_change import apply as change
from continuation import objective
from pathlib import Path
import tempfile,random

def generate():
    rng=random.Random(212)
    for m in range(10):
        g=Graph(4+m%4)
        for _ in range(27):
            a,b=rng.sample(range(1,len(g.gates)),2)
            rng.choice([g.AND,g.OR,g.XOR])(2*a+rng.randrange(2),2*b+rng.randrange(2))
        g.out=[2*i+rng.randrange(2) for i in range(len(g.gates)-4,len(g.gates))]
        yield g.prune()

def check():
    torch.manual_seed(71)
    torch.set_num_threads(1)
    edits=nodes=mapped=0
    graphs=list(generate())
    from measured import extract as teacher
    from guided_change import extract as runtime
    from windows import Enumerate
    from corpus import witness
    for g in graphs:
        view=Enumerate(g)
        for p,patches in view.proposals(16):
            q=patches[0]
            for plan in (None,witness(g,q)):
                a,x=teacher(g,view,q,plan)
                b,y=runtime(g,view,q,plan)
                assert a.binary()==b.binary() and x==y
        before=[scalar(g,b) for b in range(1<<g.n)]
        for j,(signal,obs,values,mask) in enumerate(responses(g)):
            nodes+=1
            for b,(signals,outs) in enumerate(before):
                assert (signal>>b)&1==signals[j]
                if j==0:continue
                if j<=g.n:after=before[b^(1<<(j-1))][1]
                else:after=scalar(g,b,{j:1-signals[j]})[1]
                actual=tuple(((t^x)>>b)&1 for t,x in zip(values,obs,strict=True))
                assert after==actual
        for mode in ['active','random','goals','none']:
            out,stats,edits0=apply(g,('contract',2,'contract'),kind=mode,sites=28,iterations=2,beam=3)
            edits+=len(edits0)
            for b,(_,outs) in enumerate(before):assert scalar(out,b)[1]==outs
        for name in ['typed','blend','nodes']:
            out,stats,edits0=change(g,('contract',1,'contract'),name,amount=24,beam=3)
            mapped+=len(edits0)
            for b,(_,outs) in enumerate(before):assert scalar(out,b)[1]==outs
        for a,b in zip(features(g),decode(encode(g)),strict=True):
            np.testing.assert_array_equal(a,b)
    if nodes<100 or not edits or not mapped:raise AssertionError('insufficient coverage')
    model=Value().eval()
    data=list(map(features,graphs[:5]))
    area,cost=model(*join(data))
    offset=0
    for i,entry in enumerate(data):
        a,b=model(*join([entry]))
        torch.testing.assert_close(area[i],a[0])
        torch.testing.assert_close(a[0],b.sum())
        torch.testing.assert_close(cost[offset:offset+len(b)],b)
        offset+=len(b)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'model.safetensors'
        store(path,model.state_dict(),dict(kind=KIND,config={},features=fingerprint()))
        for q8 in (False,True):
            scores=Score(path,q8=q8).batch(graphs[:5])
            assert len(scores)==5 and min(scores)>0.
            if not q8:torch.testing.assert_close(torch.tensor(scores),area)
    logits=torch.tensor([[.2,3.,4.,-1.],[2.,0.,-3.,4.]])
    target=torch.tensor([[True,False,True,True],[False,False,False,True]])
    lp=logits.log_softmax(1)
    baseline=-torch.log((lp.exp()*target).sum(1)).mean()
    uniform=(-(lp*target).sum(1)/target.sum(1)-torch.log(target.sum(1).float())).mean()
    torch.testing.assert_close(objective(logits,target,0.)[0],baseline)
    torch.testing.assert_close(objective(logits,target,1.)[0],uniform)
    print('verified node interventions',nodes,'edits',edits,'priced',mapped,'batch isolation and training loss')

if __name__=='__main__':check()
