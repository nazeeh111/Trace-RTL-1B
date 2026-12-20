"""Cross-check bounded SAT against semantic enumeration of all tiny DAGs."""
from exact import bounded,refutations
from specification import Problem,Solution,axes,parts
import random,itertools

def enumeration(n,limit):
    m,initial=axes(n)
    attained={}
    def visit(live,d):
        choices={0,m,*live,*(m^x for x in live)}
        for a in choices:
            for b in choices:
                attained[a,b]=min(d,attained.get((a,b),limit+1))
        if d==limit:return
        extras=set()
        for x,y in itertools.combinations(live,2):
            extras.add(x^y)
            for a in (x,m^x):
                for b in (y,m^y):extras.add(a&b)
        for f in extras-choices:visit(live+(f,),d+1)
    visit(initial,0)
    return attained

def legal(a,b,masks):
    for j,allowed in enumerate(masks):
        code=((a>>j)&1)+2*((b>>j)&1)
        if not (1<<code)&allowed:return False
    return True

def check():
    rng=random.Random(7321)
    count=0
    hint=Solution(((0,1,0),),(4,2))
    for n in (2,3):
        truth=enumeration(n,2)
        m,x=axes(n)
        total=1<<n
        exacts=itertools.product(range(m+1),repeat=2) if n==2 else [(rng.randrange(256),rng.randrange(256)) for _ in range(55)]
        problems=[(parts(a,b,m),truth.get((a,b),3)) for a,b in exacts]
        for j in range(40):
            masks=[rng.randrange(1,16) for _ in range(total)]
            opt=min((v for (a,b),v in truth.items() if legal(a,b,masks)),default=3)
            sets=tuple(sum(1<<k for k,u in enumerate(masks) if u&(1<<bit)) for bit in range(4))
            problems.append((sets,opt))
        for r,best in problems:
            p=Problem(x,r,m)
            for k in range(3):
                ans,stats=bounded(p,k,hint=hint,policy=rng.choice(['cold','both','phase','witness']),
                                  seed=count,initial=1,batch=1,conflicts=10000)
                assert stats['status']==('sat' if k>=best else 'unsat'),(r,k,best,stats)
                if ans:
                    assert len(ans.gates)<=k and not refutations(p,ans)
                    a,b=ans.run(p)
                    assert (a,b) in truth and truth[a,b]<=k
                count+=1
    # A hard limit may leave a question open. Never convert it into a
    # proof of infeasibility. Free output rows may also need no samples.
    p=Problem(x,(m,)*4,m)
    ans,report=bounded(p,0)
    assert report['status']=='sat' and ans.verify(p)
    print('bounded relation synthesis agrees with independent enumeration on',count,'questions')

if __name__=='__main__':check()
