"""Formal counterexamples for every first instruction in a fixed continuation.

A candidate can replace any gate whose inputs are available at the
current position. Propagate the continuation with that wire at constant
zero and constant one. These two cofactors recover the exact failing rows
for any replacement, including XOR. Failure in these contexts never
proves there is no other continuation.
"""
from lifetime import step,signal,axes,parts,actions,check,sha,np,Solution
from pathlib import Path
import time
import json


def code():return sha(Path(__file__).read_bytes())


def counterexample(p,answer,slot,value):
    x=list(p.inputs)
    for t,(i,j,k) in enumerate(answer.gates):
        x.append(value if t==slot else step(i,j,k,x,p.mask))
    a,b=(signal(v,x,p.mask) for v in answer.roots)
    return sum(x&~y for x,y in zip(parts(a,b,p.mask),p.allowed,strict=True))


def errors(p,answer):
    answer.verify(p)
    n=len(p.inputs)
    rows=[step(i,j,k,p.inputs,p.mask) for i,j,k in actions(n)]
    best=[p.mask.bit_count()+1]*len(rows)
    for t,(i,j,k) in enumerate(answer.gates):
        if j>=n:continue
        a=counterexample(p,answer,t,0)
        b=counterexample(p,answer,t,p.mask)
        check(not a&b,'continuation has no solution')
        best=[min(old,((a&~v)|(b&v)).bit_count()) for old,v in zip(best,rows,strict=True)]
    check(min(best)==0 and max(best)<=p.mask.bit_count(),'no splice')
    return np.asarray(best,dtype='<u2')


def test():
    from twins import example
    from lifetime import solve
    from project import trace
    t=time.process_time()
    total=pass_count=third=0
    for n in range(2,9):
        batch=[example(n,1+(j%5),21+j,j%2==1) for j in range(12)]
        _,_,_,programs,*_=solve(batch,5,80000)
        for p,w in zip(batch,programs,strict=True):
            if w is None:continue
            for _,q,suffix in trace(p,w):
                b=len(q.inputs)
                values=errors(q,suffix)
                for expected,op in zip(values,actions(b),strict=True):
                    trials=[]
                    for slot,(_,j,k) in enumerate(suffix.gates):
                        if j>=b:continue
                        plan=Solution((*suffix.gates[:slot],op,*suffix.gates[slot+1:]),suffix.roots)
                        a,c=plan.run(q)
                        bits=sum(field&~allow for field,allow in zip(parts(a,c,q.mask),q.allowed,strict=True))
                        check(bool(bits)!=q.valid(a,c),'validity')
                        trials.append(bits.bit_count())
                    check(expected==min(trials),'counterexample count')
                    total+=1
                    pass_count+=int(not expected)
                    third+=int(not expected and op not in suffix.gates)
    check(0<third<pass_count<total,'insufficient coverage')
    print(json.dumps(dict(checked=total,accepted=pass_count,additional=third,cpu=time.process_time()-t)))


if __name__=='__main__':test()
