"""Exploit direction agreement between independently decoded displacement groups."""
from dataclasses import dataclass
from functools import lru_cache
from adaptive_digits import DigitPlan,cover,check,condense,any_order


@dataclass(frozen=True)
class Directed(DigitPlan):
    # Terminology: styles 0/1 prune globally dead wires. Styles 2/3 may
    # replace individual branches by the pad if they are unreachable for
    # every direction that can use the branch. This is stronger when a
    # stage has positive and negative source choices at one destination.
    style:int=0

    def validate(self,k):
        super().validate(k)
        check(self.style in (0,1,2,3),'directional branches')

    def build(self,g,x,amount,left,fill,small=0):
        w=len(x)
        k=len(amount)
        check(w==1<<k,'operand shape')
        self.validate(k)
        amount=tuple(amount[:-1])+(g.AND(amount[-1],small^1),)
        x=tuple(g.MUX(small,q,fill) if j>=w//2 else q for j,q in enumerate(x))
        both=tuple(self.selectors(g,amount,left))
        right=tuple(self.selectors(g,amount,0))
        opposite=tuple(self.selectors(g,amount,1))
        prefix=[(0,0)]
        for a,b in zip(self.masks,self.debits,strict=True):
            pa,pb=prefix[-1]
            prefix.append((pa+a,pb+b))
        check(prefix[-1]==(w-1,w-1),'coverage')
        def active(t,p):
            """Two bits, one per direction. Retain all reachable useful states.

            A prefix has a positive-mask total M and debit total B.
            The reachable lane interval in direction e starts at -e B
            and ends at w-1+M-e B. A suffix can still take the path
            back into range if [p-e B', p+M'-e B'] intersects [0,w).
            The extrema suffice as all digit ranges span fewer than w
            lanes. No assumption about future control choices is needed.
            """
            pm,pb=prefix[t]
            sm,sb=w-1-pm,w-1-pb
            def eligible(e):
                if p+e*pb<0 or p+e*pb>=w+pm:return False
                return p-e*sb<w and p+sm-e*sb>=0
            return int(eligible(0))+2*int(eligible(1))
        def reach(t,p):
            m,b=prefix[t]
            return int(0<=p<w+m)+2*int(-b<=p<w+m-b)
        def cond(i,step):
            a,b=self.masks[i],self.debits[i]
            return int(0<=step and (step&~a)==0)+2*int(0<=step+b and ((step+b)&~a)==0)
        @lru_cache(None)
        def at(t,p):
            flags=active(t,p)
            if not flags:return fill
            if t==len(both):return x[p]
            line=both[t]
            f=reach(t,p)
            if self.style&1:
                if f==1:line=right[t]
                if f==2:line=opposite[t]
            values=[]
            for d,s in line:
                q=p+d
                if self.style&2 and not (f & cond(t,d) & active(t+1,q)):
                    v=fill
                else:v=at(t+1,q)
                values.append((s,v^self.polarity))
            return condense(g,values,self.order)^self.polarity
        return tuple(at(0,i) for i in range(w))


def signed(k,scheme='pairs',reverse=False,style=2,**kwargs):
    bits=[1<<j for j in reversed(range(k))]
    if scheme=='pairs':groups=[sum(bits[j:j+2]) for j in range(0,k,2)]
    elif scheme=='middle':groups=bits[:1]+[sum(bits[1:3])]+bits[3:]
    elif scheme=='head':groups=[sum(bits[:2])]+bits[2:]
    elif scheme=='binary':groups=bits
    elif scheme=='trio':groups=[sum(bits[:3])]+bits[3:]
    elif scheme=='tail':groups=bits[:-2]+[sum(bits[-2:])]
    else:raise ValueError('unknown grouping')
    z=tuple(reversed(groups)) if reverse else tuple(groups)
    return Directed(z,z,style=style,decode=2,**kwargs)

