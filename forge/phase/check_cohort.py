"""Cohort permutation, conservation, removal controls and signed correspondence."""
from contrast import Graph,describe,partition,ROOT,np
from cohort import Price,Score,torch,signature,KIND,Path
from package import store
import tempfile

def main():
    torch.set_num_threads(1)
    torch.manual_seed(541)
    a,b,c,d,e,f=range(2,14,2)
    graphs=[]
    for i in range(5):
        g=Graph(6)
        x=[a,b,c,d,e][i:]+[a,b,c,d,e][:i]
        u=x.pop()
        for v in x:u=g.AND(u,v)
        g.out=[g.XOR(u,f),u^1,g.OR(c,d)]
        graphs.append(g.prune())
    ref=graphs[0].tables(graphs[0].out)[2]
    assert all(q.tables(q.out)[2]==ref for q in graphs)
    data,stats=describe(graphs)
    assert stats['aligned_outputs']==15
    assert any(np.sum(x[-1][:,1])>0 for x in data)
    assert any(np.sum(x[-1][:,0])>0 for x in data)
    for g in graphs:
        same,_=partition([g,g])
        assert np.all(same[0][:,2]==1.)
    p=[4,1,3,0,2]
    net=Price()
    cfg={'kind':KIND,'features':signature(),'config':{}}
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'unit.safetensors'
        store(f,net.state_dict(),cfg)
        for q8 in (False,True):
            obj=Score(f,q8)
            left=obj.batch(graphs)
            right=obj.batch([graphs[j] for j in p])
            for (a,t,c),j in zip(right,p):
                z,d,w=left[j]
                assert np.allclose([a,t],[z,d],rtol=2.e-5) and np.allclose(c,w,rtol=2.e-5)
                assert np.isclose(sum(c),a,rtol=1.e-5) and len(c)==len(graphs[j].gates)
            assert np.isfinite(obj(graphs[0])[0])
    print('Five equivalent implementations, signed choices, charges and batch permutations passed')
if __name__=='__main__':main()
