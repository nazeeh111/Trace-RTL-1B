"""Search a sequence of individually reversible changes, keeping the best prefix."""
from pivot import Policy,proposals,evaluate,actions,np
from coordinates import converted,construct
from cofactors import trail
from collections import Counter

def emit(g,pins,roots,sequence,order):
    transformed=tuple(roots)
    wires=list(pins)
    n=len(wires)
    for act in sequence:
        transformed,_=converted(n,transformed,act)
        i,j,k,p=actions(n)[act]
        if i<0:raise ValueError('empty move')
        gate=wires[j]
        if k>=0:gate=g.AND(gate^(p&1),wires[k]^(p>>1))
        wires[i]=g.XOR(wires[i],gate)
    return construct(g,wires,transformed,order)

def solve(n,roots,policy,*,limit=3,rounds=3,linear=False,accept_first=False):
    if not 3<=n<=9 or not 1<=rounds<=8 or not 1<=limit<=16:raise ValueError('basis search')
    current=tuple(roots)
    sequence=[]
    paid=queries=0
    incumbent=None
    for _ in range(rounds):
        if policy=='identity':cand=[0]
        else:
            x,_,_=evaluate(n,current)
            options,first=proposals(x,policy,limit,linear)
            cand=[first] if accept_first else options
        _,c,b=evaluate(n,current,subset=cand,full=True)
        queries+=len(cand)
        if incumbent is not None and (accept_first or paid+c[0]!=incumbent):
            raise ArithmeticError('accumulated cost')
        idx=int(c.argmin())
        act=int(cand[idx])
        order=b[idx].tolist()
        incumbent=int(c[idx])+paid
        if act==0:break
        current,fee=converted(n,current,act)
        paid+=fee;sequence.append(act)
        if accept_first:break
    if incumbent!=paid+trail(n,current,order):raise ArithmeticError('cost cross-check')
    return (tuple(sequence),order),incumbent,queries

class Change:
    def __init__(self,policy,limit=3,rounds=3):
        self.policy=policy
        self.limit=limit;self.rounds=rounds
    def synthesize(self,g,pins,roots):
        plan,price,calls=solve(len(pins),roots,self.policy,limit=self.limit,rounds=self.rounds)
        return emit(g,pins,roots,*plan),plan,price,calls
