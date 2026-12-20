"""Cross-check the packed solver, truth transport and reconstructed DAGs."""
from coordinates import *
from cofactors import trail,records,solve,canonical
from map_cost import Graph
from teach_coordinates import encode,decode
from itertools import permutations as permute
import random

def reference(n,raw,i):
    # Pull back one bit at a time. No use of the production permutation.
    target,left,right,sign=actions(n)[i]
    def src(t):
        if target<0:return t
        swap=(t>>left&1)^(sign&1)
        if right>=0:swap&=(t>>right&1)^(sign>>1)
        return t^(swap<<target)
    return tuple(sum(((v>>src(q))&1)<<q for q in range(1<<n)) for v in raw)

def check():
    r=random.Random(1295)
    d=0;p=0;v=0
    for n in range(3,10):
        m,pins=axes(n)
        u=len(actions(n))
        if len(set(actions(n)))!=u or u!=1+n*(n-1)*(2*n-3):raise ArithmeticError('cardinality')
        for sample in range(4 if n<=6 else 2):
            roots=[r.getrandbits(1<<n) for _ in range(5)]
            if sample==1:roots=[0,m,*pins,pins[-1]^m,roots[0],roots[0]^m]
            if sample==2:roots=[a^b for a,b in zip(pins,pins[1:])]
            if sample==3:roots=[pins[0]^pins[1]^(pins[-1]&pins[-2])]
            ids=list(range(u)) if n<=5 else [0,1,u-1,*r.sample(range(1,u-1),11)]
            x,c,b=evaluate(n,roots,full=True,subset=ids)
            lite,_,_=evaluate(n,roots,subset=ids)
            if not np.array_equal(lite,x):raise ArithmeticError('inference leakage')
            if n<=5:
                saved=decode(n,encode(n,x,c,b))
                if any(not np.array_equal(s,t) for s,t in zip(saved,(x,c,b))):raise ArithmeticError('archive')
            for t,i in enumerate(ids):
                rows,fee=converted(n,roots,i)
                if rows!=reference(n,roots,i):raise ArithmeticError('truth permutation')
                if converted(n,rows,i)[0]!=tuple(roots):raise ArithmeticError('inverse')
                order=b[t].tolist()
                if c[t]!=trail(n,rows,order)+fee:raise ArithmeticError('cost')
                g=Graph(n);g.out=diagram(g,[2*k+2 for k in range(n)],roots,i,order)
                values=[0,*pins]
                def get(z):return values[z//2]^(m if z&1 else 0)
                for a0,b0 in g.gates[n+1:]:values.append(get(a0)&get(b0))
                if list(map(get,g.out))!=roots:raise ArithmeticError('reconstruction')
                v+=len(roots)<<n
                d+=1
                if t<6 or t==len(ids)-1:
                    source=records(n,rows,True)
                    if c[t]!=int(solve(source)[0][0])+fee:raise ArithmeticError('subset minimum')
                    for j,k in ((0,0),(1,1),(2,2),(3,3),(4,4),(6,8),(7,9),(8,10),(14,14),(15,13)):
                        if not np.array_equal(x[t,:,j],source[0,:,k]):raise ArithmeticError(('statistics',n,i,j))
                    if n<=4:
                        vals=[trail(n,rows,k) for k in permute(range(n))]
                        if c[t]!=min(vals)+fee:raise ArithmeticError('exhaustive teacher')
                        p+=len(vals)
    print('Reconstructed',d,'reversible presentations over',v,'output bits with',p,'exhaustive order checks')

if __name__=='__main__':check()
