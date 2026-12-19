"""Synthesize one Boolean program shared across every bit of a bus.

Each unknown data word contributes one idealized Boolean variable per lane.
Broadcast controls contribute only reachable rows (or a safe superset). Rows
with identical residual functions can be encoded by arbitrary scalar signals.
This exposes control functions that never appeared as wires in the RTL.
"""
from collections import Counter
from itertools import combinations,product
from functools import lru_cache
from datapath import Datapath
from predicate import Task,decode,key
from graph import chunks
from build import complete,State,verify
import time

def basis(n):
    full=(1<<(1<<n))-1
    return tuple((full//((1<<(1<<i))+1))<<(1<<i) for i in range(n))

class Limit(Exception):
    pass

class Window:
    def __init__(self,net,i):
        self.net=net
        self.g=net.g
        self.n=len(net.conn[i]['Y'])
        self.buses=[];self.ctrl=[]
        self.ops=0
        self.cut=self.extract(net.conn[i]['Y'],0)
        self.d=len(self.buses);self.c=len(self.ctrl)
        if not (1<=self.d<=5 and 1<=self.c<=14 and self.ops>=2):raise Limit
        self.step=1<<self.d
        self.one=(1<<self.step)-1
        self.x=basis(self.d)
        self.rows=self.reachable()
        if not 2<=len(self.rows)<=128:raise Limit
        self.targets=[self.evaluate(self.cut,w) for w in self.rows]
        self.patterns=sorted(set(self.targets))
        count=len(self.patterns)
        if not 1<=count<=16:raise Limit
        self.rules=tuple(sum(1<<j for j,x in enumerate(self.targets) if x==f) for f in self.patterns)
        self.axes=tuple(sum(1<<j for j,w in enumerate(self.rows) if w>>k&1) for k in range(self.c))
        self.mask=(1<<len(self.rows))-1
        self.class_mask=(1<<count)-1
        self.bits=(1<<(self.step*count))-1
        self.goal=sum(f<<(j*self.step) for j,f in enumerate(self.patterns))
        self.repeat=self.bits//self.one
        self.known={0:0,self.mask:1}
        for v,axis in zip(self.ctrl,self.axes):
            self.known.setdefault(axis,v)
            self.known.setdefault(self.mask^axis,v^1)
        self.members=[self.scalar_mask(x) for x in range(1<<count)] if count<=8 else None

    def control(self,y):
        if y<2:return ('constant',y)
        c=y&~1
        if c not in self.ctrl:self.ctrl.append(c)
        if len(self.ctrl)>14:raise Limit
        return ('control',self.ctrl.index(c),y&1)

    def word(self,v):
        if len(set(v))==1:return self.control(v[0])
        inv=v[0]&1
        term=tuple(i^inv for i in v)
        if term not in self.buses:self.buses.append(term)
        if len(self.buses)>5:raise Limit
        return ('bus',self.buses.index(term),inv)

    def extract(self,wire,depth):
        if depth>16 or self.ops>80:raise Limit
        net=self.net
        if len(wire)!=self.n:raise Limit
        if len(set(wire))==1:return self.control(net.values[wire[0]])
        j=net.driver.get(wire[0])
        if j is not None and net.conn[j]['Y']==wire and j not in net.override:
            c=net.conn[j];k=net.kind[j]
            def sub(v):return self.extract(v,depth+1)
            if k in ('or','and','xor','xnor') and len(c['A'])==len(c['B'])==self.n:
                self.ops+=1
                return (k,sub(c['A']),sub(c['B']))
            if k=='not' and len(c['A'])==self.n:
                return ('not',sub(c['A']))
            if k=='mux':
                self.ops+=1
                s=net.select.get(j,net.values[c['S'][0]])
                return ('mux',self.control(s),sub(c['A']),sub(c['B']))
            if k=='pmux' and self.g.disjoint(net.vec(c['S'])):
                self.ops+=len(c['S'])
                arms=chunks(c['B'],self.n)
                result=sub(c['A'])
                for s,arm in reversed(list(zip(net.vec(c['S']),arms))):
                    result=('mux',self.control(s),result,sub(arm))
                return result
        return self.word(net.vec(wire))

    def reachable(self):
        if self.c<3:return list(range(1<<self.c))
        tab=self.g.tables(self.ctrl)
        if tab is not None:
            mask,_,data=tab
            live={0:mask}
            for k,x in enumerate(data):
                cut={}
                for j,m in live.items():
                    if m&x:cut[j|(1<<k)]=m&x
                    if m&~x:cut[j]=m&~x
                live=cut
            return sorted(live)
        if self.c<=6:return list(range(1<<self.c))
        # A prefix eliminated here has an UNSAT certificate from the SAT engine.
        g=self.g
        live=[(0,1)]
        for j,x in enumerate(self.ctrl):
            pairs=[]
            for num,guard in live:
                for value in (0,1):
                    term=g.AND(guard,x^(1-value))
                    if term==0:continue
                    if not g.signal(term) and g.witness(term) is False:continue
                    pairs.append((num|(value<<j),term))
            live=pairs
            if len(live)>64:raise Limit
        return sorted(v for v,m in live)

    def evaluate(self,e,w):
        op=e[0]
        if op=='bus':return self.x[e[1]]^(self.one if e[2] else 0)
        if op=='constant':return self.one if e[1] else 0
        if op=='control':return self.one if ((w>>e[1])&1)^e[2] else 0
        if op=='mux':return self.evaluate(e[3 if self.evaluate(e[1],w) else 2],w)
        a=self.evaluate(e[1],w)
        if op=='not':return self.one^a
        b=self.evaluate(e[2],w)
        if op=='or':return a|b
        if op=='and':return a&b
        if op=='xor':return a^b
        if op=='xnor':return self.one^a^b
        raise ValueError('unknown bit-plane expression')

    def scalar_mask(self,z):
        return sum(r for i,r in enumerate(self.rules) if z>>i&1)

    def signal(self,term):
        """Lower an invented truth mask to shared control DAGs with unreachable-row freedom."""
        g=self.g
        target=self.members[term] if self.members is not None else self.scalar_mask(term)
        if target in self.known:return self.known[target]
        def simplify(care):
            f=target&care
            if not f:return 0
            if f==care:return 1
            return next((v for u,v in self.known.items() if u&care==f),None)
        @lru_cache(None)
        def build(care):
            done=simplify(care)
            if done is not None:return done
            sel=None
            for k,a in enumerate(self.axes):
                low,high=care&~a,care&a
                if not low or not high:continue
                v0,v1=simplify(low),simplify(high)
                score=(int(v0 is None)+int(v1 is None),int(v0 not in (0,1) and v1 not in (0,1)),
                       max(low.bit_count(),high.bit_count()),g.level[self.ctrl[k]>>1],k)
                trial=score,low,high,k
                if sel is None or trial<sel:sel=trial
            if sel is None:raise Limit
            _,low,high,k=sel
            return g.MUX(self.ctrl[k],build(low),build(high))
        value=build(self.mask)
        self.known[target]=value;self.known[target^self.mask]=value^1
        return value

    def columns(self,wide=False):
        g=self.g
        terms=[];values=[];seen={0}
        def add(item,z):
            k=key(z,self.bits)
            if k in seen:return
            seen.add(k)
            terms.append(item);values.append(z)
        for j,v in enumerate(self.x):
            add(('wire',j),v*self.repeat)
        # Divisors already physically present in the relevant lanes. Avoid
        # creating a full word unless the decoded program requests that word.
        shared=[]
        for i,j in combinations(range(self.d),2):
            for name,op,result in [('and',g.AND,self.x[i]&self.x[j]),('xor',g.XOR,self.x[i]^self.x[j]),('or',g.OR,self.x[i]|self.x[j])]:
                ids=tuple(op(a,b) for a,b in zip(self.buses[i],self.buses[j]))
                count=sum(1 for v in ids if v>>1<g.bound and g.multi[v>>1]>=2)
                if count>=self.n*.4:
                    shared.append((-count,name,ids,result))
        for _,name,ids,f in sorted(shared)[:3]:
            add(('reuse',ids),f*self.repeat)
        # Each of these is a control-plane output. They may depend on several
        # original controls even though they cost only one input in each lane.
        co=[sum(((f>>b)&1)<<j for j,f in enumerate(self.patterns)) for b in range(self.step)]
        singleton=[1<<i for i in range(len(self.patterns))]
        deriv=[u^v for i,u in enumerate(co) for k,v in enumerate(co) if k>i and (k^i).bit_count()==1]
        hist=Counter(co+deriv)
        def price(q):
            mask=self.scalar_mask(q)
            return (int(mask not in self.known),-hist[q],min(q.bit_count(),(self.class_mask^q).bit_count()),q)
        order=sorted(set(co+deriv+singleton),key=price)
        if wide:order=singleton+order
        for term in order:
            f=sum(self.one<<(self.step*k) for k in range(len(self.patterns)) if term>>k&1)
            add(('scalar',term),f)
            if len(terms)>=14:break
        return terms,values

    def realize(self,terms,sol):
        g=self.g
        prog,j,inv=sol
        @lru_cache(None)
        def word(t):
            if t<0:return (0,)*self.n
            if t<len(terms):
                typ,id_=terms[t]
                if typ=='wire':return self.buses[id_]
                if typ=='reuse':return id_
                return (self.signal(id_),)*self.n
            a,b,op=prog[t-len(terms)]
            left=word(a);right=word(b)
            if op==4:return tuple(g.XOR(u,v) for u,v in zip(left,right))
            return tuple(g.AND(u^(op&1),v^((op>>1)&1)) for u,v in zip(left,right))
        return [x^inv for x in word(j)]

    def proposals(self):
        g=self.g
        if getattr(g,'quotient',None) is not None:
            yield from g.quotient(self)
            if not g.additional:return
        seen=set()
        for wide in (False,True):
            terms,cols=self.columns(wide)
            if tuple(cols) in seen or len(cols)<2:continue
            seen.add(tuple(cols))
            spec=Task(tuple(cols),self.goal,self.bits,min(8,2*self.ops))
            if g.net is None:
                output=complete(State(0,tuple(cols),(),0.),spec)
            else:
                [output],count=decode([spec],g.net,beam=g.beam,seed=g.seed)
                g.hist['lane_expanded']+=count
            if output is None:continue
            if not verify(spec,output):raise ValueError('failed truth check')
            g.hist['lane_solved']+=1
            self.trace=dict(program=output,signals=[(t,i if t!='reuse' else None) for t,i in terms],
                            columns=[hex(z) for z in cols],target=hex(self.goal),care=hex(self.bits))
            yield self.realize(terms,output),len(output[0])

class Parallel(Datapath):
    def extras(self):
        self.phase=1
        g=self.g
        def materialize():
            for j in self.order:self.emit(j)
            g.out=self.vec(self.outputs)
            return g.prune().score()
        best=materialize()
        count=0
        start=time.process_time()
        for i in reversed(self.order):
            if i in self.override or len(self.conn[i]['Y'])<3:continue
            if self.kind[i] not in ('mux','pmux','and','or','xor'):continue
            if g.hist['windows']>=36 or g.hist['lane_expanded']>1200:break
            try:
                w=Window(self,i)
                g.hist['windows']+=1
                g.hist['lanes']+=w.n
                previous=None
                choice=None
                for candidate,length in w.proposals():
                    if candidate==previous or candidate==self.vec(self.conn[i]['Y']):continue
                    previous=candidate
                    self.override[i]=candidate
                    score=materialize()
                    if score[0]<best[0] and score[1]<=max(25,best[1]+3):
                        best=score
                        choice=candidate,length
                    self.override.pop(i)
                if choice:
                    self.override[i]=choice[0]
                    count+=1
                    g.hist['lane_programs']+=1
                    g.hist['lane_replaced']+=w.n
                    g.hist['lane_gates']+=choice[1]*w.n
                if previous is not None:materialize()
            except Limit:
                continue
        g.hist['lane_ms']=int(1000*(time.process_time()-start))
        return count

if __name__=='__main__':
    from study import parser,run,Plan
    args=parser().parse_args()
    run(args,[Plan()],Parallel)
