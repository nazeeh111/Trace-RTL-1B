"""Small independent traversal and truth-table checks for exact synthesis."""
from optimal import solve,exhaustive
from actions import Graph,Network,emit,check,cpu,cell,cost,library,itertools,math,sys
import random

def net(seed,size):
    p=random.Random(seed)
    n=p.randrange(2,5)
    xs=list(range(1,n+1));rows=[]
    leaves=xs[:]
    for j in range(size):
        inp=p.sample(leaves,2)
        if j and leaves[-1] not in inp:inp[0]=leaves[-1]
        kind=p.choice(['AND2','NAND2','XOR2','XNOR2','OR2','NOR2'])
        target=leaves[-1]+1
        rows.append([kind+'_X1',*inp,target])
        leaves.append(target)
        if p.randrange(3)==0:
            target+=1
            rows.append(['INV_X1',target-1,target])
            leaves.append(target)
    return [xs,leaves[n:]+['0','1'],rows]

def table(net):
    # Execute each liberty expression over all primary-input vectors.
    n=len(net[0]);mask=(1<<(1<<n))-1
    vals={'0':0,'1':mask}
    for i,x in enumerate(net[0]):
        vals[x]=sum(((k>>i)&1)<<k for k in range(1<<n))
    class Logic:
        def __init__(self,val):self.x=val
        def __xor__(self,bit):return Logic(self.x^(bit*mask))
    class Interpreter:
        def MUX(self,s,a,b):return Logic((s.x&b.x)|((mask^s.x)&a.x))
        def XOR(self,x,y):return Logic(x.x^y.x)
        def ALL(self,xs):
            z=mask
            for x in xs:z&=x.x
            return Logic(z)
        def ANY(self,xs):
            z=0
            for x in xs:z|=x.x
            return Logic(z)
    for name,*pins,out in net[2]:
        vals[out]=cell(Interpreter(),name,[Logic(vals[x]) for x in pins]).x
    return [vals[x] for x in net[1]]

def test(samples=60):
    seed=0;done=0;na=0;dual=0;items=0;tic=cpu()
    while done<samples:
        size=1+seed%4
        src=net(seed,size)
        seed+=1
        a=Network(src)
        ways=math.prod(map(len,a.choices[1:]))
        if ways>25000:continue
        optimum=exhaustive(a)
        _,plain=solve(a,False,strengthen=False)
        _,lp=solve(a,False)
        r,mp=solve(a)
        check(mp['optimal'] and mp['rounded']==optimum,'MIP disagreement')
        check(plain['objective']-1.e-5<=lp['objective']<=optimum+1.e-5,'invalid relaxation')
        dual+=int(lp['objective']>plain['objective']+1.e-5)
        correct=table(src)
        for sel in [r[0],a.seed]:
            q,refs,result=a.walk(sel,True)
            check(table(result)==correct,'truth mismatch')
            check(sum(cost(row[0]) for row in result[2])==q,'wrong price')
        for j,row in enumerate(a.choices):
            for z in range(len(row)):
                sel=a.seed[:];sel[j]=z
                check(table(a.walk(sel,True)[2])==correct,'invalid option')
                items+=1
        done+=1;na+=ways
    print('tested',done,'exact instances',na,'covers',items,'moves','tighter',dual,'cpu',round(cpu()-tic,3),flush=True)

if __name__=='__main__':test(*(int(x) for x in sys.argv[1:]))
