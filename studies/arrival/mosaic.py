"""Link independently synthesized bit transducers at arbitrary word positions.

A wire carrying the abstract state of one machine may mean the complement
in a neighboring one. With no specified recurrence the valid states can
also be a strict subset. Solve the link contract on *all* opcode rows by
induction. Represent transfers through a heterogeneous interval by their
two cofactors. Homogeneous stretches retain their cheap native operation.
"""
from cutschedule import (Path,raw,sha,require,Graph,torch,dataclass,library,read,restore,cpu,
        algebra,base,arm,Task,Relation,reference,Counter,np,random,Bypass,Control,ports,
        argparse,code as tools)
from foldout import baselines,gate_seeds,contract,PATHS
from choose import Bundle as Extended
from choose import Generator
from reverse import CODES,semantic,lut,action,execute,Block
from functools import lru_cache
from itertools import product


def code():return sha(Path(__file__).read_bytes()+tools().encode())


def law(b):return getattr(b,'encoding',0)


@lru_cache(768)
def invariant(values,b):
    """Return a closed set of admissible physical states per instruction.

    Check the bus, any flag tap, and the transfer separately. An initial
    constant state does not imply a constant output or a constant next state.
    """
    m=(len(values)-1).bit_length()
    p,v,z=[semantic(x,2,m) for x in b.cols]
    zones=[]
    for j,t in enumerate(values):
        inversion=t.origin^b.initial[j]
        nxt=[0,0]
        usable=3
        for c,r in product(range(2),range(4)):
            index=sum((x[j]>>r&1)<<i for i,x in enumerate((p,v,z)))
            following=action(CODES[law(b)][index&3],c)
            nxt[c]|=1<<following
            if hasattr(b,'decoder'):
                emitted=b.decoder.word>>(index+8*(r+4*c+8*b.enable[j]))&1
            else:
                emitted=b.gate[j]&((index>>2)^(b.enable[j]&c))
            abstract=c^inversion if t.transition else t.origin
            k=r+4*abstract
            valid=emitted==(t.emit>>k&1)
            if t.flag:
                valid=valid and not emitted and (b.terminal[j]>>(r+4*c)&1)==(t.end>>k&1)
            else:valid=valid and b.terminal[j] is None
            if t.transition:
                valid=valid and following^inversion==(t.transition>>k&1)
            if not valid:usable&=~(1<<c)
        # Greatest fixed point over two physical states.
        while True:
            prior=usable
            for c in range(2):
                if nxt[c]&~usable:usable&=~(1<<c)
            if usable==prior:break
        require(usable&(1<<b.initial[j]) and (not t.transition or usable==3),'invalid cell contract')
        zones.append(usable)
    return tuple(zones)


# Truth bits F(0),F(1). An identity or an inversion is a free wire.
@lru_cache(4096)
def connector(values,src,dst):
    old=invariant(values,src)
    new=invariant(values,dst)
    legal=[]
    for i,t in enumerate(values):
        if t.transition:
            legal.append((1<<(2^(3*(src.initial[i]^dst.initial[i])))))
        else:
            legal.append(sum(1<<f for f in range(4) if all(
                       not old[i]>>c&1 or new[i]>>(f>>c&1)&1 for c in range(2))))
    # Preserve identical completions on all aliases. Minimize the number
    # of different unary functions the instruction mux must select.
    for width in range(1,5):
        from itertools import combinations
        for used in combinations((2,1,0,3),width):
            mask=sum(1<<f for f in used)
            if all(row&mask for row in legal):
                return tuple(next(f for f in used if row>>f&1) for row in legal)
    raise ValueError('inconsistent state spaces')


def bridge(ctrl,table,c):
    if not table:return c
    wires=0,c^1,c,1
    return ctrl.choose(wires[x] for x in table)


def run(g,law_,x,y,c):
    if law_==-1:return g.MUX(c,x,y)
    return execute(g,law_,x,y,c)


def chain(ctrl,initial,p,v,scheme,links,tree):
    """Exact associative composition with explicit input/output coordinates."""
    g=ctrl.g
    n=len(p)-1
    tree=base(n,tree) if isinstance(tree,str) else tree
    require(tree.n==n and len(links)==n,'size')
    joins=tree.graph()
    # (a,b) is inclusive of transfer positions a..b, with state 0
    # representing the first input. Link j is applied *after* bit j.
    table={(0,0):initial}
    for j,(k,row) in enumerate(zip(scheme[:-1],links,strict=True)):
        if row and any(t!=2 for t in row):
            pair=tuple(bridge(ctrl,row,execute(g,k,p[j],v[j],c)) for c in (0,1))
            table[j+1,j+1]=(-1,*pair)
        else:table[j+1,j+1]=(k,p[j],v[j])
    def visit(key):
        if key not in table:
            i,j=joins[key]
            l,r=visit(i),visit(j)
            if key[0]==0:z=run(g,*r,l)
            elif l[0]==r[0] and r[0]>=0:
                z=(r[0],*algebra.compose(g,r[0],l[1:],r[1:]))
            else:
                z=(-1,*(run(g,*r,run(g,*l,c)) for c in (0,1)))
            table[key]=z
        return table[key]
    return [visit((0,j)) for j in range(n+1)]


@dataclass(frozen=True)
class Mosaic:
    values:tuple
    bank:tuple
    plan:tuple

    def __post_init__(self):
        require(2<=len(self.plan)<=256 and all(0<=x<len(self.bank) for x in self.plan),
                'mosaic dimensions')
        for x in set(self.plan):invariant(self.values,self.bank[x])

    @property
    def terminal(self):return self.bank[self.plan[-1]].terminal

    @property
    def encoding(self):return law(self.bank[self.plan[-1]])

    @property
    def initial(self):
        # Consumers of the last bit need its state convention. The
        # physical network itself starts in the first bit's convention.
        return self.bank[self.plan[-1]].initial

    def links(self):
        return tuple(connector(self.values,self.bank[a],self.bank[b]) if a!=b else ()
                    for a,b in zip(self.plan,self.plan[1:]))

    def wires(self,ctrl,inputs,tree):
        g=ctrl.g
        a,b=inputs
        require(len(a)==len(b)==len(self.plan),'binding width')
        blocks=[self.bank[x] for x in self.plan]
        initial=ctrl.signal(blocks[0].initial)
        signals=[ctrl.column(t.cols,((x,),(y,))) for t,x,y in zip(blocks,a,b,strict=True)]
        p,v,z=tuple(zip(*[tuple(t[0] for t in row) for row in signals],strict=True))
        phase=chain(ctrl,initial,p,v,[law(t) for t in blocks],self.links(),tree)
        ys=[]
        for j,t in enumerate(blocks):
            cmd=ctrl.signal(t.enable)
            if hasattr(t,'decoder'):
                y=t.decoder.lower(g,(a[j],b[j],phase[j],p[j],v[j],z[j],cmd))
            else:y=g.AND(ctrl.signal(t.gate),g.XOR(z[j],g.AND(cmd,phase[j])))
            ys.append(y)
        return ys,p,v,phase

    def render(self,ctrl,words,tree,policy=None,extra=None):
        require(not policy,'unknown policy')
        g=ctrl.g
        a,b=words
        ys,p,v,state=self.wires(ctrl,words,tree)
        if extra is not None:
            clip=ctrl.choose(extra)
            ys=[g.AND(clip,y) for y in ys]
        if any(t is not None for t in self.terminal):
            pin=(a[-1],b[-1],state[-1])
            last=ctrl.choose(lut(g,t,pin) if t is not None else 0 for t in self.terminal)
            ys[0]=g.OR(ys[0],last)
        return ys

    def graph(self,n,tree,policy=None):
        return Block.graph(self,n,tree,policy)


def battery(values,w,style,lib,net=None):
    bank=dict(baselines(values,w,style,lib))
    roots=gate_seeds(contract(values,style,1,lib),list(PATHS),w,5)
    if roots:bank['flat1']=min(roots,key=lambda t:t[1]['proxy'])[0]
    if net:
        pack=Extended.make(values,w,lib)
        options,stats=pack.act(net,6,912)
        for k,(b,e) in options.items():
            if b not in bank.values():bank[k]=b
    return bank


def test(a):
    torch.set_num_threads(1)
    lib=library()
    data=read(a.book)
    net=Generator(a.model) if a.model else None
    rng=random.Random(49203)
    z=Counter()
    from time import monotonic
    begin=cpu()
    start=monotonic()
    for ix in range(a.start,a.end):
        r=data['parts']['train'][ix]
        w=r['width']
        values=restore(r)
        order=battery(values,w,arm(r),lib,net)
        cells=tuple(order.values())
        k=len(cells)
        require(k>=5,'insufficient definitions')
        u,spec=reference(values,w)
        tests=[(i,)*w for i in range(k)]
        for i,j in product(range(k),repeat=2):
            if i==j:continue
            m=rng.randint(1,w-1)
            tests.append((i,)*m+(j,)*(w-m))
        for _ in range(a.chaos):
            tests.append(tuple(rng.randrange(k) for i in range(w)))
        for t,plan in enumerate(tests):
            fixture=Mosaic(values,cells,plan)
            jump=Bypass(tuple(rng.randint(1,min(i,8)) for i in range(1,w)),t%4)
            tree=rng.choice(('bk','sk','linear',jump))
            g=fixture.graph(w,tree)
            for x in fixture.links():
                if x:z.update(bridges=1,free=int(len(set(x))==1 and x[0] in (1,2)),
                              nonlinear=int(bool(set(x)&{0,3})),mixed=int(len(set(x))>1))
            if len(set(plan))==1:
                donor=cells[plan[0]].graph(w,tree)
                require(u.load(donor)==spec,'donor')
                z.update(native=1,same=int(donor.score()==g.score()))
            require(u.load(g)==spec,'invalid combination')
            z.update(designs=1,bits=w,jump=isinstance(tree,Bypass))
        z.update(parents=1,donors=k,neural=k-5)
        if (ix-a.start)%4==0 or ix+1==a.end:
            print(ix,dict(z),round(cpu()-begin,4),round(monotonic()-start,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--model',type=Path)
    for k,v in dict(start=2200,end=2216,chaos=9).items():
        p.add_argument('--'+k,type=int,default=v)
    test(p.parse_args())
