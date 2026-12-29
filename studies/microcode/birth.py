"""Write an entire arithmetic slice with a two-output neural decoder.

No candidate expression, circuit cut, carry adder or optimized program
is supplied to the writer. Build correlated two-output obligations from
the operation tables. Only two data bits and synthesized scalar controls
are available. The two signals written by the learned model can be reused
in a third signal. A final independent checker validates all three outputs
under both state values of every active recurrence.
"""
from hidden import (variable,scalar,op,flip,basis,semantic,require,read,restore,sha,raw,Counter,arm,
                   Path,cpu,time,random,itertools,np,dataclass,resource,argparse,Relation,
                   reduce_problem,pack,lru_cache,product,code as prior)
from program import target


def code():return sha(Path(__file__).read_bytes()+prior().encode())


def apply(rule,a,b,d):
    if rule=='wire':return a
    if rule=='xor':return a^b
    if rule=='and':return a&b
    if rule=='or':return a|b
    if rule=='mux':return d if a else b
    raise ValueError('connector')


@dataclass(frozen=True)
class Frame:
    slot:int
    op:str
    arg:int
    aux:int=0
    third:int=0

    @property
    def axes(self):return tuple(i for i in range(3) if i!=self.slot)

    @property
    def free(self):return 4 in (self.arg,self.aux,self.third)

    @property
    def cost(self):return dict(wire=0,xor=6,mux=7,**{'and':3,'or':3})[self.op]

    def join(self,u,v,c,m):
        a=[variable(0),variable(1),u,v,scalar(c)]
        q=a[self.arg]
        full=basis(m)[0]
        if self.op!='wire':
            q=op(self.op,full,q,a[self.aux],a[self.third] if self.op=='mux' else None)
        t=[None]*3
        t[self.axes[0]]=u
        t[self.axes[1]]=v
        t[self.slot]=q
        return tuple(t)


@lru_cache(None)
def alphabet():
    # The grammar exposes only the missing signal, not an ALU opcode.
    frames=[]
    for j in range(3):
        frames.extend(Frame(j,'wire',x) for x in (0,1,2,3,4))
        for logic in ('xor','or','and'):
            frames.extend(Frame(j,logic,x,y) for x,y in itertools.combinations(range(5),2))
        frames.extend(Frame(j,'mux',4,x,y) for x,y in itertools.combinations(range(4),2))
    return tuple(frames)


def good(x):return all(x>>(4*j)&15 for j in range(4))


@lru_cache(500000)
def project(word,f,c):
    if not word:return 0
    mask=0
    i,j=f.axes
    for row in range(4):
        for k in range(4):
            src=(row&1,row>>1,k&1,k>>1,c)
            q=apply(f.op,src[f.arg],src[f.aux],src[f.third])
            y=(q<<f.slot)|((k&1)<<i)|((k>>1)<<j)
            if word>>(8*row+y)&1:mask|=1<<(4*row+k)
    return mask if good(mask) else 0


@lru_cache(120000)
def compatible(spec,f):
    options={}
    for index,x in enumerate(target(spec)):
        for c in range(1+int(f.free)):
            u=project(x,f,c)
            if u:options.setdefault(u,(u,index,c))
    # Keep each whole polarity choice. Taking a rowwise union of two
    # alternatives would change the carry phase between data inputs.
    return tuple(v for k,v in options.items() if not any(k!=b and k&b==k for b in options))


def intersect(chosen,k):
    vals=tuple(v for v in (q&k for q in chosen) if good(v))
    return max(vals,key=int.bit_count,default=None)


def independent(group,reverse=False):
    # Take the tightest requirements first. Every member assigned to
    # a color must admit the *same* pair of Boolean response tables.
    n=len(group)
    order=sorted(range(n),key=lambda k:(len(group[k]),sum(x.bit_count() for x,_,_ in group[k]),
                                              -k if reverse else k))
    colors=[]
    result=[None]*n
    for j in order:
        item=group[j]
        choices=[]
        for x,phase,c in item:
            for z,q in enumerate(colors):
                p=x&q
                if good(p):choices.append((q.bit_count()-p.bit_count(),-p.bit_count(),phase,c,z,p))
        if choices:
            _,_,phase,c,color,x=min(choices)
            colors[color]=x
        else:
            def price(v):
                x,phase,c=v
                future=sum(any(good(x&t[0]) for t in u) for u in group)
                return (-future,-x.bit_count(),phase,c)
            x,phase,c=min(item,key=price)
            color=len(colors)
            colors.append(x)
        result[j]=color,phase,c
    return tuple(colors),tuple(result)


def families(rel,budget=5):
    candidates={}
    for f in alphabet():
        group=[]
        for row in rel.spec:
            options=compatible(row,f)
            if not options:break
            group.append(options)
        if len(group)!=rel.n:continue
        colors,assign=independent(group)
        # The objective is a prior on decoder work. It never sees a
        # decoded answer, a mapped circuit or an implementation label.
        key=colors,tuple(v[0] for v in assign)
        freedom=sum(q.bit_count() for q in colors)
        effort=len(colors)+.28*f.cost-.03*freedom
        if key not in candidates or effort<candidates[key][0]:
            candidates[key]=(effort,f,colors,assign)
    # Reserve a chance to build each output pair.
    ranking=sorted(candidates.values(),key=lambda v:v[0])
    keep=[]
    for j in range(3):
        hit=next((v for v in ranking if v[1].slot==j),None)
        if hit is not None:keep.append(hit)
    keep.sort(key=lambda v:v[0])
    return (keep+[v for v in ranking if v not in keep])[:budget]


def response(colors,how):
    size=(len(colors)-1).bit_length()
    binary=[pack(i>>j&1 for i in range(len(colors))) for j in range(size)]
    if how=='binary':return binary
    # For each fixed local input, choose a valid common value where
    # possible and a deterministic bit-pair otherwise. Its cofactors
    # serve as scalar controls. This does not prescribe a gate order.
    rows=[]
    for j in range(4):
        sets=[q>>(4*j)&15 for q in colors]
        order=sorted(range(4),key=lambda t:-sum(k>>t&1 for k in sets))
        digits=[next(t for t in order if k>>t&1) for k in sets]
        rows.append([pack(i&1 for i in digits),pack(i>>1 for i in digits)])
    if how=='cofactor':return [k for q in rows for k in q]+binary
    if how=='polynomial':
        for bit in (1,2):
            for i in range(4):
                if i&bit:rows[i]=[a^b for a,b in zip(rows[i],rows[i^bit],strict=True)]
        return [k for q in rows for k in q]+binary
    raise ValueError('control basis')


@dataclass(frozen=True)
class Opening:
    rel:object
    form:Frame
    colors:tuple
    assign:tuple
    encoding:str
    signals:tuple
    task:tuple

    @property
    def id(self):return sha(raw(self.task))

    def compose(self,u,v):
        c=pack(self.assign[i][2] for i in self.rel.indices)
        cols=self.form.join(u,v,c,self.rel.m)
        return self.rel.check(cols,tuple(x<<4 for _,x,_ in self.assign))

    def bind(self,solution):
        full=basis(self.rel.m)[0]
        values=list(self.signals)
        def lit(j):
            require(-2<=j<2*len(values),'signal')
            x=values[j//2] if j>=0 else scalar(0)
            return flip(x,full) if j&1 else x
        for i,j,k in solution['gates']:
            require(0<=i<j<len(values) and 0<=k<=4,'program')
            a,b=lit(2*i+(k&1)),lit(2*j+((k>>1)&1))
            values.append(op('xor' if k==4 else 'and',full,a,b))
        a,b=map(lit,solution['roots'])
        return self.compose(a,b)

    def reference(self):
        # For tests only. Exhaustively take the first allowed output in
        # each compressed input class. No neural output enters this path.
        xs,ys,mask=self.task
        n=mask.bit_length()
        decisions={}
        for j in range(n):
            label=pack(x>>j&1 for x in xs)
            require(label not in decisions,'duplicate input pattern')
            decisions[label]=next(i for i,x in enumerate(ys) if x>>j&1)
        high=basis(self.rel.m)[0]
        logical=[semantic(e,2,self.rel.m) for e in self.signals]
        levels=[]
        for row in range(4):
            digits=[decisions.get(pack(x[i]>>row&1 for x in logical),0)
                    for i in range(len(self.rel.values))]
            levels.append([scalar(pack(x>>b&1 for x in digits)) for b in (0,1)])
        for j in range(2):
            levels=[[op('mux',high,variable(j),a,b) for a,b in zip(x,y,strict=True)]
                    for x,y in zip(levels[::2],levels[1::2],strict=True)]
        return self.compose(*levels[0])


def make(rel,f,classes,assignment,encoding,maximum):
    n=len(classes)
    if n>64:return
    sig=[variable(0),variable(1)]
    obs=[sum(x<<(4*i) for i in range(n)) for x in (10,12)]
    high=(1<<(4*n))-1
    seen={0,high}
    for code_ in response(classes,encoding):
        x=sum(((code_>>i)&1)*15<<(4*i) for i in range(n))
        if x in seen:continue
        seen.update([x,x^high])
        ctrl=pack(code_>>assignment[i][0]&1 for i in rel.indices)
        sig.append(scalar(ctrl))
        obs.append(x)
    allowed=[q>>(4*i)&15 for q in classes for i in range(4)]
    q=reduce_problem(allowed,list(zip(sig,obs,strict=True)),maximum)
    if q is None:return
    signals,task=q
    return Opening(rel,f,classes,assignment,encoding,signals,task)


def openings(rel,budget=6,maximum=8,styles=('cofactor','polynomial','binary')):
    seen=set()
    for _,f,colors,assign in families(rel,budget):
        for encoding in styles:
            plan=make(rel,f,colors,assign,encoding,maximum)
            if plan is None:continue
            key=plan.signals,plan.task,plan.form,plan.assign
            if key in seen:continue
            seen.add(key)
            yield plan


def test(a):
    from experiments import reference
    t=cpu()
    book=read(a.parents)
    counts=Counter()
    sizes=Counter()
    pin_count=Counter()
    ids=set()
    for j,r in enumerate(book['parts']['train'][:a.end]):
        values=restore(r)
        width=r['width']
        U,expected=reference(values,width)
        seen=set()
        for style in ('steady','free','blank'):
            rel=Relation(values,style)
            pool=list(openings(rel))
            counts.update(problems=1,empty=int(not pool),plans=len(pool))
            for proj in pool:
                sizes[len(proj.colors)]+=1
                pin_count[len(proj.signals)]+=1
                ids.add(proj.id)
                b=proj.reference()
                if j<a.prove and b not in seen:
                    g=b.graph(width,'bk')
                    require(U.load(g)==expected,'word mismatch')
                    counts.update(proofs=1)
                    seen.add(b)
        if j in (0,1,3) or j%32==31:
            print(j,dict(counts),len(ids),dict(pin_count),round(cpu()-t,3),flush=True)
    print(dict(sizes),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parents',type=Path)
    p.add_argument('--end',type=int,default=256)
    p.add_argument('--prove',type=int,default=32)
    test(p.parse_args())
