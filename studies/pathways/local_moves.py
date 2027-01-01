"""Choose distinct local rewrites without querying any implementations.

One sibling for each decision rule, then fill remaining slots from the
same deterministic structural ordering. To solve the second step, disable
returning to the original program. The first decision gets no information
from calls at greater depth.
"""
from two_holes import (Path,Problem,Solution,proposals,check,ABSENT,Opening,
        replay,Counter,dataclass,hashlib)
import two_holes


def code():
    return hashlib.sha256(Path(__file__).read_bytes()+two_holes.code().encode()).hexdigest()


def token(n,w):
    return bytes([n,*[k+2 for k in w.roots],*(v for g in w.gates for v in g)])


@dataclass(frozen=True)
class Action:
    holes:Opening
    rule:tuple
    child:Solution
    tag:bytes
    cost:tuple
    draws:int

    def record(self):
        h=self.holes
        mask=h.relation.mask
        return dict(at=[h.i,h.j],move=self.rule,gate=[self.child.gates,self.child.roots],
            removed=h.removed,free=h.freedom,joint=h.coupled,rows=mask.bit_count(),
            flow=self.cost,alternatives=self.draws)


def neighbors(p,w,score,cap=2,flavor=3,seed=9187,exclude=(),limit=10,stats=None):
    """The score is a static cut cover only, never an oracle mapping."""
    if len(w.gates)<2:return []
    n=len(p.inputs)
    known=set(exclude)
    rows=[]
    for h,move,z in proposals(p,w,limit,flavor,cap,seed,stats=stats):
        k=token(n,z)
        if k in known:continue
        known.add(k)
        rows.append((h,move,z,k))
    if not rows:return []
    prices=score([(n,z) for h,v,z,k in rows])
    result=[]
    for (h,v,z,k),c in zip(rows,prices,strict=True):
        result.append(Action(h,v,z,k,tuple(map(int,c)),len(rows)))
    return result


def branches(w,options,k):
    check(1<=k<=12,'branch count')
    if not options:return []
    def cut(a):return a.cost[0],a.child.charge(),a.tag
    def strict(a):return int((a.rule[-1]&3)!=3),cut(a)
    def detour(a):return (len(a.child.gates)<=len(w.gates),a.rule[0]==ABSENT,cut(a))
    def explore(a):return hashlib.blake2b(a.tag,digest_size=12,person=b'rtledit').digest()
    methods=(('cut',cut),('joint',strict),('step',detour),('diverse',explore))
    left={a.tag:a for a in options}
    selected=[]
    for j in range(min(len(options),k)):
        name,f=methods[j%len(methods)]
        a=min(left.values(),key=f)
        selected.append((name,a))
        del left[a.tag]
    return selected

