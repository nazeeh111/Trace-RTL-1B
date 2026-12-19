"""Learned resubstitution on the *observable rows* of partial functions.

For a root r, toggle r throughout a bounded fanout cone. A row matters if
any edge leaving the cone changes. This is an overapproximation of output
observability. No opcode restrictions or one-hot assumptions are used.
Proofs for individual patches are not compositional. A second SAT query
therefore checks every complete batch, splitting incompatible groups.
"""
from pathlib import Path
from collections import Counter,defaultdict,deque
from dataclasses import dataclass
import random,sys,time
ROOT=Path(__file__).resolve().parents[1]
for d in ('engine','agent','recover','credit'):
    if str(ROOT/d) not in sys.path:sys.path.append(str(ROOT/d))
from predicate import Predicates,Graph,Task,decode,key
from build import verify,load_model,State,complete,simulate

def real(g,x,sol):
    seq,root,inv=sol
    vals=list(x)
    for i,j,k in seq:
        a,b=vals[i],vals[j]
        v=g.XOR(a,b) if k==4 else g.AND(a^(k&1),b^((k>>1)&1))
        vals.append(v)
    return (0 if root<0 else vals[root])^inv

def inputs(g,k):
    return tuple(x>>1 for x in g.gates[k])

class Window:
    def __init__(self,g,depth=6,limit=56):
        self.users=defaultdict(set)
        self.sinks={x>>1 for x in g.out}
        self.refs=Counter(x>>1 for x in g.out)
        for i in range(g.n+1,len(g.gates)):
            for k in inputs(g,i):
                self.users[k].add(i)
                self.refs[k]+=1
        self.depth=depth;self.limit=limit

    def removable(self,g,k):
        inner={k};leaves=set()
        refs=Counter()
        todo=[k]
        while todo:
            u=todo.pop()
            for v in inputs(g,u):
                refs[v]+=1
                if v>g.n and refs[v]==self.refs[v] and len(inner)<42:
                    todo.append(v)
                    inner.add(v)
                else:leaves.add(v)
        return inner,leaves-inner

    def observable(self,g,k):
        """Return a literal of the original inputs and off-path side inputs."""
        if self.depth==0 or k in self.sinks:return 1,set()
        cone={k};front={k}
        for _ in range(self.depth):
            more=set()
            for i in front:more.update(self.users[i])
            more.difference_update(cone)
            if not more or len(cone)+len(more)>self.limit:break
            cone.update(more)
            front=more
        values={k:2*k^1};cut=[];sides=set()
        def read(x):
            i=x>>1
            if i in values:return values[i]^(x&1)
            sides.add(i)
            return x
        for i in sorted(cone):
            if i!=k:
                a,b=g.gates[i]
                values[i]=g.AND(read(a),read(b))
            if i in self.sinks or not self.users[i].issubset(cone):
                cut.append(g.XOR(i*2,values[i]))
        if not cut:raise ArithmeticError('missing observation boundary')
        return g.ANY(cut),sides

@dataclass
class Site:
    root:int
    inside:set
    boundary:set
    guard:int
    side:set
    price:float

class Sweep:
    def __init__(self,source,net,*,seed=421,depth=6,amount=160,beam=5,credit=None,
                 rounds=4,use_feedback=True):
        self.g=Predicates(source.n,seed=seed,max_queries=max(4096,amount*(rounds+2)))
        g=self.g
        for v in source.gates[source.n+1:]:
            token=g.add(*v)
            g.hash[tuple(sorted(v))]=token
        g.out=list(source.out)
        self.places=Window(g,depth)
        self.original=len(g.gates)
        self.area=None if credit is None else credit(source)[-1]
        self.net=net;self.amount=amount;self.beam=beam
        self.rounds=rounds;self.feedback=use_feedback
        self.stats=g.hist
        self.seed=seed
        self.sites={}
        self.gains={}
        self.trace=[]
        self.original_graph=source
        self.last_equivalent={}
        self.cache={}
        self.result=source

    def create(self):
        g=self.g
        p=self.places
        options=[]
        for i in range(g.n+1,self.original):
            inner,bound=p.removable(g,i)
            if not bound:continue
            price=float(sum(self.area[x] for x in inner)) if self.area is not None else len(inner)
            score=(.3*price+1)**.6*(1+.30*min(4,p.refs[i]))/(1+len(bound)*.13)
            # Include singleton bottlenecks. Rare controls and decoders are
            # frequently reducible to constants or a pre-existing divisor.
            options.append((-score,i,inner,bound,price))
        options.sort()
        for _,k,inside,boundary,price in options[:self.amount]:
            care,side=p.observable(g,k)
            self.sites[k]=Site(k,inside,boundary,care,side,price)
        self.stats.update(sites=len(self.sites),contextual=sum(s.guard!=1 for s in self.sites.values()))
        g.freeze(g.out)
        self.ops=[g.dependencies(2*i) for i in range(self.original)]
        self.gates_by_input=defaultdict(list)
        for i,u in enumerate(self.ops):
            bits=u
            while bits:
                bit=bits&-bits
                if len(self.gates_by_input[bit])<2500:self.gates_by_input[bit].append(i)
                bits^=bit
        self.seed_traces()

    def seed_traces(self):
        g=self.g
        if g.n<=10:
            m=(1<<(1<<g.n))-1
            g.signals=[0]+[m//((1<<(1<<i))+1)<<(1<<i) for i in range(g.n)]
            g.samples=1<<g.n;g.mask=m
            g.signal((len(g.gates)-1)*2)
        else:
            lim=min(g.n,256)
            self.extend([1<<i for i in range(lim)]+[((1<<g.n)-1)^(1<<i) for i in range(lim)])

    def extend(self,points):
        g=self.g
        if not points:return
        start=g.samples
        mask=(1<<len(points))-1
        vals=[0]+[sum(((w>>k)&1)<<j for j,w in enumerate(points)) for k in range(g.n)]
        def at(v):return vals[v>>1]^(mask if v&1 else 0)
        g.signal((len(g.gates)-1)*2)
        for i in range(g.n+1,len(g.gates)):
            a,b=g.gates[i]
            vals.append(at(a)&at(b))
        for i,z in enumerate(vals):g.signals[i]|=z<<start
        g.mask|=mask<<start
        g.samples+=len(points)

    def pool(self,site):
        root=site.root
        if root in self.cache:return self.cache[root]
        g=self.g
        partial=set(site.boundary|site.side)
        depth=g.level[root]
        support=self.ops[root]
        front=list(site.side|site.boundary)
        for j in front[:64]:
            if j>g.n:partial.update(inputs(g,j))
            for v in sorted(self.places.users[j])[:24]:
                partial.add(v)
                partial.update(inputs(g,v))
        # Restrict sources to topologically earlier nodes. This also prevents
        # cycles across a simultaneous batch of individually valid rewrites.
        bits=support
        extra=Counter()
        for _ in range(14):
            if not bits:break
            m=bits&-bits
            bits^=m
            extra.update(self.gates_by_input[m])
        def useful(k):return 0<k<root and k not in site.inside and g.level[k]<=depth
        options=[i for i in extra if useful(i)]
        def rank(k):
            return (-extra[k]/max(1,(self.ops[k]|support).bit_count()),-self.places.refs[k],k)
        pool={k for k in partial if useful(k)}
        pool.update(sorted(options,key=rank)[:64])
        if len(pool)>128:pool=set(sorted(pool,key=lambda i:(i not in site.boundary,i not in site.side,rank(i)))[:128])
        self.cache[root]=sorted(pool)
        return self.cache[root]

    def query(self,site):
        g=self.g
        k=site.root
        mask=g.signal(site.guard)
        y=g.signal(2*k)&mask
        if y in (mask,0):return 0 if y==0 else 1
        # The order of the divisor list never includes the root's value.
        # An exact column match is still subject to formal falsification.
        uniq={};choices=[]
        for r in self.pool(site):
            x=g.signal(2*r)&mask
            if x==0 or x==mask:continue
            v=key(x,mask)
            score=(g.level[r],-self.places.refs[r],r)
            if v not in uniq or score<uniq[v][0]:uniq[v]=(score,r,x)
        maxn=14
        for _,r,x in uniq.values():
            error=(x^y).bit_count()
            dist=min(error,mask.bit_count()-error)
            if not dist:return 2*r^int(x!=y)
            # Inhibition, implication, and agreement with the demanded output.
            free=min((x&y).bit_count(),(x&~y).bit_count(),(y&~x).bit_count(),(mask&~(x|y)).bit_count())
            pref=(dist+free*2)/mask.bit_count()+.035*(g.level[r]/(1+g.level[k]))
            choices.append((r not in site.boundary and r not in site.side,pref,r))
        choices.sort()
        if len(choices)>maxn:
            keep=choices[:maxn//2]
            choices=keep+sorted(choices[len(keep):],key=lambda c:c[1:])[:maxn-len(keep)]
        if len(choices)<2 or len(site.inside)<2:return None
        wires=tuple(2*r for _,_,r in choices)
        cols=tuple(g.signal(x)&mask for x in wires)
        budget=min(6,len(site.inside)-1)
        task=Task(cols,y,mask,budget)
        last=complete(State(0,cols,(),0.),task)
        if last is not None:
            if not verify(task,last):raise ArithmeticError('completion')
            return real(g,wires,last)
        if budget==1 or self.net is None:return None
        return task,wires

    def compare(self,patches):
        g=self.g
        values=[2*k for k in range(g.n+1)]
        def lit(x):return values[x>>1]^(x&1)
        def proposal(x,before):
            if x>>1<self.original:
                if x>>1>=before:raise ArithmeticError('patch dependency')
                return lit(x)
            if x>>1 in visiting:raise ArithmeticError('cycle in correction')
            visiting.add(x>>1)
            a,b=g.gates[x>>1]
            u=g.AND(proposal(a,before),proposal(b,before))^(x&1)
            visiting.remove(x>>1)
            return u
        for i in range(g.n+1,self.original):
            if i in patches:
                visiting=set()
                values.append(proposal(patches[i],i))
            else:
                a,b=g.gates[i]
                values.append(g.AND(lit(a),lit(b)))
        return [lit(x) for x in g.out]

    def actual(self,values):
        v=self.g.out
        self.g.out=values
        result=self.g.prune()
        self.g.out=v
        return result

    def apply(self,items):
        if not items:return
        g=self.g
        self.stats['joint_queries']+=1
        new=dict(self.last_equivalent)
        new.update(items)
        value=self.compare(new)
        theorem=g.ANY(g.XOR(a,b) for a,b in zip(g.out,value))
        if (theorem==0 or g.witness(theorem) is False):
            result=self.actual(value)
            if result.score()[0]<self.result.score()[0]:
                self.last_equivalent=new
                self.result=result
                self.stats['joint_proved']+=1
                return
        else:self.stats['incompatible']+=1
        if len(items)==1 or self.stats['joint_queries']>=60:return
        i=len(items)//2
        self.apply(items[:i])
        self.apply(items[i:])

    def legal(self,site,value):
        # The AND hash may have returned an earlier full-graph node. Accept
        # it only if every operand is already available and non-circular.
        count=set()
        def visit(k):
            if k<self.original:return k<site.root and k not in site.inside
            if k in count:return True
            count.add(k)
            return all(visit(q) for q in inputs(self.g,k))
        if not visit(value>>1) or len(count)>=len(site.inside):return False
        self.gains[site.root]=len(site.inside)-len(count)
        return True

    def run(self):
        g=self.g
        try:
            self.create()
            pending=list(self.sites)
            accepted={}
            for turn in range(self.rounds):
                requests={};proposals={};seq={}
                for k in pending:
                    info=self.query(self.sites[k])
                    if isinstance(info,int):proposals[k]=info
                    elif info is not None:
                        task,wires=info
                        requests.setdefault(task,[]).append((k,wires))
                tasks=list(requests)
                self.stats['learned_queries' if not isinstance(self.net,str) else 'heuristic_queries']+=len(tasks)
                if tasks:
                    completed,n=decode(tasks,self.net,self.beam,self.seed)
                    self.stats['expanded']+=n
                    for t,ans in zip(tasks,completed):
                        if ans is None:continue
                        if not verify(t,ans):raise ArithmeticError('bad synthesis')
                        for k,wires in requests[t]:
                            proposals[k]=real(g,wires,ans)
                            seq[k]=len(ans[0])
                points=set()
                pending=[]
                for k,value in sorted(proposals.items()):
                    site=self.sites[k]
                    if not self.legal(site,value):continue
                    diff=g.AND(site.guard,g.XOR(2*k,value))
                    result=g.witness(diff)
                    if result is False:
                        accepted[k]=value
                        self.stats['locally_proved']+=1
                        self.stats['guarded_proofs']+=int(site.guard!=1)
                        if seq.get(k):self.stats['generated_proofs']+=1
                    elif result is not None:
                        self.stats['counterexamples']+=1
                        pending.append(k)
                        points.add(result)
                self.trace.append(dict(queries=len(tasks),simulated=len(proposals),proved=len(accepted),failed=len(pending),unique=len(points)))
                if not pending or not self.feedback or turn+1==self.rounds:break
                self.extend(sorted(points))
            edits=sorted(accepted.items(),key=lambda p:(-self.gains[p[0]],p[0]))
            self.apply(edits)
            self.stats['patches']=len(self.last_equivalent)
            self.stats['rows']=g.samples
            return self.result,dict(self.stats),self.trace
        finally:g.close()
