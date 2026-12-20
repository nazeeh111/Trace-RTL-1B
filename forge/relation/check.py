"""Check independent enumeration against compiled terminals and all label symmetries."""
from search import *
from specification import axes,finish,parts
from network_joint import Joint,encode
from windows import Enumerate
from corpus import witness
from graph import Graph
from shrink import compatible
import random

def run():
    rng=random.Random(581)
    rows=[]
    for n in range(2,9):
        m,axes_=axes(n)
        tasks=[]
        for i in range(140):
            u,v=rng.sample(axes_,2)
            a=rng.randrange(5)
            goal=[step(0,1,a,(u,v),m),rng.choice(axes_)]
            if i%3==1:goal[1]^=rng.choice(axes_)
            if i%4==0:goal=[rng.getrandbits(1<<n),rng.getrandbits(1<<n)]
            r=parts(*goal,m)
            if i%5:r=tuple(x|rng.getrandbits(1<<n) for x in r)
            p=Problem(axes_,r,m)
            if not p.valid(*goal):raise ArithmeticError
            simple=restricted(p,goal,'individual')
            if not simple.valid(*goal):raise ArithmeticError
            tasks.append((axes_,p))
        for (x,p),t in zip(tasks,terminal(tasks)):
            a=finish(x,p)
            if bool(a)!=(t[2]!=-2):raise ArithmeticError('coverage')
            if a:
                b=Solution(((t[0],t[1],t[2]),) if t[2]>=0 else (),tuple(t[-2:])).verify(p)
                c=Solution(*a).verify(p)
                if b.charge()>c.charge():raise ArithmeticError('price')
        vals=compatible(tasks[:10]).reshape(10,n,n,5,5)
        for ix,(x,p) in enumerate(tasks[:10]):
            for i in range(n):
                for j in range(i+1,n):
                    for k in range(5):
                        new=step(i,j,k,x,m)
                        for kind,drop in enumerate([{i,j},{i},{j}]):
                            groups={}
                            for idx in range(1<<n):
                                newkey=sum((s>>idx&1)<<u for u,s in enumerate(x+(new,)) if u not in drop)
                                codes=sum((w>>idx&1)<<u for u,w in enumerate(p.allowed))
                                groups[newkey]=groups.get(newkey,15)&codes
                            if (vals[ix,i,j,k,kind]==0)!=all(groups.values()):raise ArithmeticError('nonempty preimage')
        if n==6:rows=tasks
    torch.set_num_threads(1)
    torch.manual_seed(7123)
    with torch.inference_mode():
        net=Joint().eval()
        out=net(encode(rows))
        for order in ((0,1,2,3),(0,2,1,3)):
            for k in range(4):
                swapped=[(x,Problem(x,tuple(p.allowed[order[i]^k] for i in range(4)),p.mask)) for x,p in rows]
                torch.testing.assert_close(net(encode(swapped)),out,rtol=1.e-5,atol=1.e-5)
        perm=[2,0,3,5,1,4]
        shifted=[(tuple(x[k] for k in perm),p) for x,p in rows]
        new=net(encode(shifted)).reshape(len(rows),6,6,5)
        old=out.reshape(len(rows),6,6,5)
        for i,j in ((i,j) for i in range(6) for j in range(i+1,6)):
            a,b=perm[i],perm[j]
            prev=old[:,a,b] if a<b else old[:,b,a][:,[0,2,1,3,4]]
            torch.testing.assert_close(new[:,i,j],prev,rtol=1.e-5,atol=1.e-5)
    # The equality relation can permit flipping both targets while
    # forbidding either change in isolation.
    m,x=axes(3)
    p=Problem(x,(m,0,0,m),m)
    if not p.valid(x[1],x[1]) or p.valid(x[1],x[0]):raise ArithmeticError('coupling')
    if restricted(p,(x[0],x[0]),'individual').valid(x[1],x[1]):raise ArithmeticError('independent')
    count=0
    for _ in range(24):
        g=Graph(6)
        for i in range(48):
            a,b=rng.sample(range(1,len(g.gates)),2)
            rng.choice((g.AND,g.XOR,g.OR))(2*a+rng.randrange(2),2*b+rng.randrange(2))
        g.out=[2*i for i in range(len(g.gates)-6,len(g.gates))]
        g=g.prune()
        for prob,items in Enumerate(g).proposals(40):
            for item in items:
                witness(g,item).verify(prob)
                count+=1
    if count<100:raise ValueError('insufficient coverage')
    print('980 terminal problems, 8 code symmetries, input permutations,',count,'graph witnesses verified')

if __name__=='__main__':run()
