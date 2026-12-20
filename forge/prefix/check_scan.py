"""Independently compare every output bit with integer arithmetic."""
from scan import Graph,schedule,mutate,realize,TREES,RAILS,random

def check(n,plans,dual=False):
    inputs=2*n+1+int(dual)
    mask=(1<<n)-1
    patterns=range(1<<inputs)
    if n>5:
        r=random.Random(n*197)
        patterns=[0,(1<<inputs)-1,mask,mask<<n]+[r.getrandbits(inputs) for _ in range(508)]
    rows=len(patterns)
    want=[]
    for x in patterns:
        a=x&mask;b=(x>>n)&mask;c=(x>>(2*n))&1
        sub=x>>(2*n+1)
        expected=a-b-c if sub else a+b+c
        want.append(expected&((2<<n)-1))
    def cols(seq,w):
        return [sum(((x>>i)&1)<<j for j,x in enumerate(seq)) for i in range(w)]
    ref=cols(want,n+1)
    raw=cols(patterns,inputs)
    ones=(1<<rows)-1
    for plan in plans:
        g=Graph(inputs)
        x=[2*k+2 for k in range(inputs)]
        z,c=realize(g,x[:n],x[n:2*n],x[2*n],plan,x[-1] if dual else None)
        g.out=z+[c]
        h=g.prune()
        values=[0]+raw
        def val(w):return values[w>>1]^(ones if w&1 else 0)
        for a,b in h.gates[inputs+1:]:
            values.append(val(a)&val(b))
        if list(map(val,h.out))!=ref:raise ArithmeticError((n,dual,plan))
    return rows*len(plans)

if __name__=='__main__':
    r=random.Random(274)
    counts=[0,0]
    for width in [1,2,3,4,5,7,10,16,24,32,48,64,97]:
        plans=[schedule(width,t,h) for t in TREES for h in range(RAILS)]
        for _ in range(40):plans.append(mutate(r.choice(plans),r))
        for dual in (True,False):counts[int(width>5)]+=check(width,plans,dual)
    print('Arithmetic case checks at widths 1–5 exhaustive, wider sampled',counts)
