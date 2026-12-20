"""Independent scalar enumeration of paired interventions and global replacements."""
from observe import Watch,apply
from windows import Enumerate
from graph import Graph
from search import torch
import random

def scalar(g,bits,forced=None):
    vals=[0]+[(bits>>k)&1 for k in range(g.n)]
    def lit(q):return vals[q>>1]^(q&1)
    for i,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        vals.append(forced[i] if forced and i in forced else lit(x)&lit(y))
    return vals,tuple(lit(q) for q in g.out)

def check():
    torch.set_num_threads(1)
    rng=random.Random(9711)
    count=edited=refuted=changes=0
    for k in range(18):
        g=Graph(5+k%2)
        for _ in range(42):
            i,j=rng.sample(range(1,len(g.gates)),2)
            rng.choice([g.AND,g.OR,g.XOR])(i*2+rng.randrange(2),j*2+rng.randrange(2))
        g.out=[2*i+rng.randrange(2) for i in range(len(g.gates)-4,len(g.gates))]
        g=g.prune()
        inputs=list(range(1<<g.n))
        before=[scalar(g,i) for i in inputs]
        view=Enumerate(g)
        bench=Watch(view)
        patches=[q for _,row in view.proposals(16) for q in row[:2]]
        t={}
        bench.add(inputs[::2],patches,t)
        bench.add(inputs[1::2],patches,t)
        for j,q in enumerate(patches):
            allowed=[q.problem.mask]*4
            for bits,(signals,old) in enumerate(before):
                address=sum((signals[v>>1]^(v&1))<<n for n,v in enumerate(q.divisors))
                for code in range(4):
                    forced={v:(code>>index)&1 for index,v in enumerate(q.roots)}
                    if scalar(g,bits,forced)[1]!=old:allowed[code]&=~(1<<address)
            if tuple(allowed)!=t[j].allowed:raise AssertionError('global projection')
            count+=1
        for mode in ('local','random','counterexample'):
            out,stats,_=apply(g,('contract',2,'contract'),amount=24,samples=12,feedback=mode,beam=2)
            if any(scalar(out,bits)[1]!=old for bits,(_,old) in enumerate(before)):
                raise AssertionError('composition')
            edited+=stats['selected']
            refuted+=stats['counterexamples']
            changes+=stats['refined'] if 'refined' in stats else 0
    if count<50 or not edited or not refuted or not changes:raise AssertionError('insufficient coverage')
    print('exhaustive intervention checks',count,'selected',edited,'refuted patterns',refuted,'refinements',changes)
if __name__=='__main__':check()
