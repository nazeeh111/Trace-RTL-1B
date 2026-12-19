"""Cross-check both decision diagram implementations against truth tables."""
from pathlib import Path
import sys,tempfile,random
sys.path.append(str(Path(__file__).resolve().parent/'agent'))
from diagram import check,fast,parse,evaluate
from graph import Graph

def data(g):
    return g.binary().replace(b" i_",b" p").replace(b" o_",b" q")

def require_inconclusive(paths,checker):
    try:checker(paths)
    except (ValueError,IndexError,OverflowError):return
    raise AssertionError('malformed proof input accepted')

def run():
    rng=random.Random(20105)
    cases=0
    with tempfile.TemporaryDirectory() as base:
        d=Path(base)
        a=d/'a.aig';b=d/'b.aig'
        for n in range(1,9):
            for _ in range(8):
                g=Graph(n)
                for k in range(50):
                    x,y=[rng.randrange(2*len(g.gates)) for _ in range(2)]
                    g.add(x,y)
                g.out=[rng.randrange(2*len(g.gates)) for _ in range(6)]
                g.out.append(2)
                a.write_bytes(data(g))
                ref=parse(a.read_bytes())
                h=g.prune()
                b.write_bytes(data(h))
                for test in (check,lambda xs:fast(xs,limit=8192)):
                    r=test([a,b])
                    if not r['proved']:raise ArithmeticError('dead gate pruning')
                for k in [rng.randrange(len(h.out)),len(h.out)-1]:
                    h.out[k]^=1
                    b.write_bytes(data(h))
                    modified=parse(b.read_bytes())
                    for test in (check,lambda paths:fast(paths,limit=8192,order=ref[0][::-1])):
                        r=test([a,b])
                        if r['proved'] or r['output']!=f'q{k}':raise ArithmeticError('missed corruption')
                        w=r['counterexample']
                        if evaluate(ref,w)==evaluate(modified,w):raise ArithmeticError('false counterexample')
                    h.out[k]^=1
                    cases+=1
                # Arbitrary change that can be equivalent or inequivalent.
                h.out[0]=rng.randrange(2*len(h.gates))
                b.write_bytes(data(h))
                changed=parse(b.read_bytes())
                same=True
                for x in range(1<<n):
                    w={f'p{i}':x>>i&1 for i in range(n)}
                    same&=evaluate(ref,w)==evaluate(changed,w)
                if any(f([a,b])['proved']!=same for f in [check,lambda xs:fast(xs,8192)]):
                    raise ArithmeticError('truth table disagrees')
        for test in (check,fast):
            src=a.read_bytes()
            for mutant in [src[:-6],src.replace(b'i0 p0',b'i0 p1'),src.replace(b'i0 p0',b'i0 gone'),
                           src.replace(b' 0 7 ',b' 1 7 ',1),src.replace(b'o0 q0',b'o0 q1')]:
                b.write_bytes(mutant)
                require_inconclusive([a,b],test)
            b.write_bytes(src)
            require_inconclusive([a,b],lambda xs:test(xs,limit=2))
    print('cross-checked Python and C++ on 64 graphs,',cases,'corruptions, 64 truth tables and malformed artifacts')
if __name__=='__main__':run()
