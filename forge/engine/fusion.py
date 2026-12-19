"""Infer instruction-conditioned lane functions from carry trajectories.

No opcode meanings or input names enter the learner. Per-mode observations
span all lane positions. Unsupported modes remain gated on the original
implementation. An incremental all-output miter rejects any wrong guess.
"""
from collections import defaultdict,Counter
import random,time
from lanes import Parallel,Window,Limit,basis
from predicate import Predicates
from graph import chunks

class Ledger(Predicates):
    def __init__(self,*args):
        super().__init__(*args)
        self.cancellations={}
    def XOR(self,a,b):
        w=super().XOR(a,b)
        if min(a,b,w)>1:
            self.cancellations[tuple(sorted((a>>1,w>>1)))]=b^((a^w)&1)
            self.cancellations[tuple(sorted((b>>1,w>>1)))]=a^((b^w)&1)
        return w
    def cancel(self,x,y):
        tag=tuple(sorted((x>>1,y>>1)))
        if tag in self.cancellations:return self.cancellations[tag]^((x^y)&1)
        return self.XOR(x,y)

def flatten(net,i):
    g=net.g
    w=len(net.conn[i]['Y'])
    leaves=defaultdict(list)
    def visit(y,guard,depth=0):
        j=net.driver.get(y[0])
        if len(leaves)>32:raise Limit
        if (j is None or depth>=8 or j in net.override or net.conn[j]['Y']!=y
            or net.kind[j] not in ('mux','pmux')):
            leaves[tuple(net.vec(y))].append(guard)
            return
        cell=net.conn[j]
        s=net.vec(cell['S'])
        if len(s)>1 and not g.disjoint(s):raise Limit
        visit(cell['A'],g.AND(guard,g.ANY(s)^1),depth+1)
        for sig,v in zip(s,chunks(cell['B'],w)):visit(v,g.AND(guard,sig),depth+1)
    visit(net.conn[i]['Y'],1)
    return [(k,g.ANY(terms)) for k,terms in leaves.items()]

def energize(g,guard,prng):
    if g.signal(guard).bit_count()>=10:return
    w=g.witness(guard)
    if w is None:raise Limit
    if w is False:return
    support=g.dependencies(guard)
    for _ in range(18):g.record((w&support)|(prng.getrandbits(g.n)&~support))

def cofactors(g,buses,modes):
    d=len(buses)
    patterns=[]
    for row in zip(*buses):
        a=[g.signal(t) for t in row]
        cells=[g.mask]
        for x in a:
            cells=[v&~x for v in cells]+[v&x for v in cells]
        patterns.append(cells)
    for ys,guard in modes:
        active=g.signal(guard)
        pos=neg=0
        for y,groups in zip(ys,patterns):
            z=g.signal(y)
            for k,subset in enumerate(groups):
                bits=active&subset
                if not bits:continue
                if z&bits:pos|=1<<k
                if bits&~z:neg|=1<<k
            if pos&neg:break
        yield (None if pos&neg or not active else (pos,neg)),ys,guard

class Macro(Window):
    def __init__(self,g,buses,modes,templates=False):
        self.g=g;self.buses=buses;self.n=len(buses[0]);self.d=len(buses)
        self.step=1<<self.d;self.one=(1<<self.step)-1
        self.x=basis(self.d)
        self.ops=5
        outside=[];clusters=defaultdict(list)
        for pair,ys,guard in cofactors(g,buses,modes):
            if pair is None:
                outside.append((ys,guard));clusters[0].append(guard)
            else:
                pos,neg=pair
                if pos|neg!=self.one:
                    # Complete unspecified entries by an agreeing single
                    # divisor if available. Otherwise the network gets zeros.
                    for f in [0,self.one,*self.x,*[r^self.one for r in self.x]]:
                        if f&pos==pos and not f&neg:
                            pos=f
                            break
                clusters[pos].append(guard)
        if len(clusters)<3 or len(clusters)>10:raise Limit
        self.outside=outside
        self.patterns=sorted(clusters)
        n=len(clusters)
        self.class_mask=(1<<n)-1
        self.mask=self.class_mask
        self.bits=(1<<(self.step*n))-1
        self.goal=sum(f<<(j*self.step) for j,f in enumerate(self.patterns))
        self.repeat=self.bits//self.one
        self.rules=tuple(1<<i for i in range(n))
        self.ctrl=[g.ANY(clusters[f]) for f in self.patterns]
        self.known={0:0,self.mask:1}
        for k,v in enumerate(self.ctrl):
            self.known[1<<k]=v
            self.known[self.mask^(1<<k)]=v^1
        self.axes=self.rules
        self.members=None;self.templates=templates
    def signal(self,term):
        if term in self.known:return self.known[term]
        g=self.g
        u=g.ANY(v for i,v in enumerate(self.ctrl) if term>>i&1)
        v=g.ANY(v for i,v in enumerate(self.ctrl) if not (term>>i&1))
        w=min([u,v^1],key=lambda x:g.level[x>>1])
        self.known[term]=w;self.known[self.mask^term]=w^1
        return w
    def derivatives(self):
        table=[sum(((f>>b)&1)<<j for j,f in enumerate(self.patterns)) for b in range(self.step)]
        for i in range(self.d):
            for j in range(self.step):
                if j>>i&1:table[j]^=table[j^(1<<i)]
        return table
    def columns(self,wide=False):
        terms,vals=super().columns(wide)
        wanted=[k for k in self.derivatives() if k and k!=self.class_mask]
        if not wide:
            for k in wanted:
                v=sum(self.one<<(self.step*j) for j in range(len(self.patterns)) if k>>j&1)
                if v not in vals and (v^self.bits) not in vals:
                    terms.append(('scalar',k));vals.append(v)
        return terms[:16],vals[:16]
    def polynomial(self):
        # Analytic control, not used to label any neural decisions.
        g=self.g
        parts=[]
        for group,k in enumerate(self.derivatives()):
            if not k:continue
            mask=self.signal(k)
            parts.append([g.ALL([mask]+[x for j,x in enumerate(data) if group>>j&1]) for data in zip(*self.buses)])
        if parts:yield [g.parity(xs) for xs in zip(*parts)],0
    def candidates(self):
        g=self.g
        for z,n in (self.polynomial() if self.templates else self.proposals()):
            result=[]
            for j,x in enumerate(z):
                groups=defaultdict(list)
                for ys,sel in self.outside:
                    if ys[j]:groups[ys[j]].append(sel)
                result.append(g.ANY([x]+[g.AND(y,g.ANY(vs)) for y,vs in groups.items()]))
            yield result,n

class Fusion(Parallel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        old=self.g;old.close()
        self.g=Ledger(old.n,old.net,old.beam,old.seed,old.limit)
        self.g.enabled=self.plan.masks
        self.history={}
        self.templates=False;self.plus=True
        self.trials=[]
    def save(self,a,b,z):
        if not self.phase and len(a)>=5 and len(set(a))>=4 and len(set(b))>=4:
            g=self.g
            p=tuple(g.XOR(x,y) for x,y in zip(a,b))
            state=tuple(g.cancel(x,y) for x,y in zip(p,z))
            self.history[tuple(z)]=(tuple(a),tuple(b),state)
    def add(self,a,b,cin=0):
        z,c=super().add(a,b,cin)
        self.save(a,b,z)
        return z,c
    def dual(self,a,b,sub,cin=None):
        z=super().dual(a,b,sub,cin)
        self.save(a,b,z)
        return z
    def extract_mode(self,bases,modes):
        return Macro(self.g,bases,modes,self.templates)
    def extras(self):
        count=super().extras() if self.plus else 0
        self.phase=1
        g=self.g
        if not self.history:return count
        rng=random.Random(g.seed)
        def materialize():
            for j in self.order:self.emit(j)
            g.out=self.vec(self.outputs)
            h=g.prune()
            nodes,depth=h.score()
            code=h.verilog('top',self.ports)
            typed=code.count('wire ')+code.count(' ? ')+code.count(' ^ ')
            return nodes+2*typed,depth
        best=materialize()
        for i in reversed(self.order):
            if i in self.override or self.kind[i] not in ('pmux','mux'):continue
            width=len(self.conn[i]['Y'])
            if width<5 or not any(len(z)==width for z in self.history):continue
            try:modes=flatten(self,i)
            except Limit:continue
            if len(modes)<3:continue
            for z,sel in modes:
                if z not in self.history:continue
                bases=self.history[z]
                try:
                    for _,guard in modes:energize(g,guard,rng)
                except Limit:continue
                for attempt in range(3):
                    try:w=self.extract_mode(bases,modes)
                    except Limit:break
                    g.hist['macros']+=1
                    failed=False
                    for result,length in w.candidates():
                        ref=self.vec(self.conn[i]['Y'])
                        score_before=best
                        if result==ref:continue
                        witness=g.witness(g.ANY(g.XOR(q,t) for q,t in zip(ref,result)))
                        if witness is None:continue
                        if witness is not False:
                            g.record(witness);g.hist['macro_cex']+=1;failed=True
                            break
                        g.hist['macro_verified']+=1
                        self.override[i]=result
                        score=materialize()
                        del self.override[i]
                        self.trials.append(dict(width=width,patterns=w.patterns,other=len(w.outside),operations=length,
                                                before=score_before,after=score,trace=getattr(w,'trace',None)))
                        if score[0]<best[0] and score[1]<=best[1]+3:
                            best=score
                            self.override[i]=result
                            g.hist['macro_words']+=1
                            g.hist['macro_lanes']+=width
                            count+=1
                            break
                        materialize()
                    if i in self.override or not failed:break
                if i in self.override:break
        return count

if __name__=='__main__':
    from study import *
    p=parser()
    p.add_argument('--templates',action='store_true')
    p.add_argument('--simple',action='store_true')
    args=p.parse_args()
    model=load_model(args.model) if args.model!='none' else None
    args.out.mkdir(exist_ok=True,parents=True)
    for top in args.tops:
        mod=json.loads((args.dev/(top+'.json')).read_text())['modules'][top]
        e=Fusion(mod,Plan(),model,beam=args.beam)
        e.plus=not args.simple;e.templates=args.templates
        start=cpu()
        h=e.run()
        print(top,h.score(),round(cpu()-start,3),dict(e.g.hist),e.trials,flush=True)
        for k in args.abc:
            z=abc(h,k)
            (args.out/f'{top}_{k}.v').write_text(z.verilog(top,e.ports))
