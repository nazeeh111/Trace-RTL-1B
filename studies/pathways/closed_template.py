"""Public signed program templates. The only data source is the fitting split."""
from pathlib import Path
import closed_provider as api
from lift_word import sol as solution,raw,sha,check

MAX_BANK=1024


def code():
    return sha(b''.join(Path(p).read_bytes() for p in (__file__,api.__file__,api.rb.__file__)))


def bases():
    # Arbitrary u(A,B) written in algebraic normal form. Candidate
    # transfer rails are A&B, A or the swapped response for the dual law.
    gates=[('and',0,2),('and',0,6),('and',2,8),('and',10,12),
           ('xor',4,14),('xor',16,18),('xor',20,22)]
    for roots in ((24,12),(12,24),(0,24)):
        yield 4,api.from_signed(6,gates,roots)


def support(n,w):
    check(1<=n<=6 and len(w.gates)<=10 and len(w.roots)==2
          and w.prune(n+2)==w,'template shape')
    mask,columns=api.rb.axes(n+2)
    x,y=w.run(api.Problem(columns,(mask,)*4,mask))
    tables=tuple((x>>(4*j)&15)+16*(y>>(4*j)&15) for j in range(1<<n))
    check(tables==tuple(u+16*v for u,v in api.table(w,n,range(1<<n),False)),
          'inconsistent program library')
    return tables


def library(folder):
    from closed_tree import plan
    roots,h=plan(folder,'fit')
    generic=list(bases())
    unique={}
    for row in roots:
        n=len(row['x'])-2
        w=solution(row['cells'][0]['gate'])
        pattern=n,w
        if pattern in unique or pattern in generic:continue
        unique[pattern]=w.charge()
    data=generic+sorted(unique,key=lambda k:(unique[k],k[0],k[1].gates,k[1].roots))
    records=[[n,[w.gates,w.roots],support(n,w)] for n,w in data[:MAX_BANK]]
    return dict(engine=code(),source=h,parents=len(roots),hand=len(generic),entries=records)
