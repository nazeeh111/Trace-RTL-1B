"""Compose local recurrence programs with exact masks and variable shifts.

Handle compare words with either polarity in their upper bits. A root
whose upper half is a sign extension can be replaced by a lifted
operation only if the low half uses no discarded pins. Recognize
additional single-bit outputs that redundantly expose a result bit.
All other outputs retain their original logic. Recheck them all.
"""
from slices import (ports,clone,Word,Path,require,Graph,Universe,Cofactors,Mode,Rule,
                    Branch,Move,analyze,groups,sha,raw,Counter,dataclass,sources,cpu,time,
                    json,write,argparse,module,Compiler,code as coordinates)
from matrix import (bindings,Control,core,operands,realize,merge,validate,disjoint,
                    library,lut,align)
from capability import programs,unique,code as emit
from workloads import local,invert
from chunks import cells,base,network,generate,measure,random
from interventions import outcome
import math,resource,gc


def code():return sha(Path(__file__).read_bytes()+(coordinates()+emit()).encode())


@dataclass(frozen=True)
class Task:
    word:Word
    rows:tuple
    high:tuple
    narrow:tuple

    @classmethod
    def recover(cls,w):
        cof=Cofactors(w.u)
        half=len(w.c.result)//2
        data=w.c.operands
        occ={}
        rows=[]
        narrow=[]
        high=[]
        for sig,q in zip(w.targets,w.rows,strict=True):
            if sig not in occ:
                top=small=False
                if q.kind()=='unknown':
                    if all(k==1 for k in sig[1:]):
                        flip=analyze(cof,(sig[0],)+(0,)*(len(sig)-1),data)
                        if flip.kind() in ('logic','flag'):
                            top=True
                            q=flip
                    elif len(sig)==2*half and all(k==sig[half-1] for k in sig[half:]):
                        low=tuple(x[:half] for x in data)
                        have=sum(1<<cof.rank[p] for a in low for p in a)
                        if all(not w.u.dep[v>>1]&~have for v in sig[:half]):
                            q=analyze(cof,sig[:half],low)
                            small=q.kind()!='unknown'
                occ[sig]=q,top,small
            b,top,small=occ[sig]
            rows.append(b)
            narrow.append(int(small))
            high.append(int(top))
        return cls(w,tuple(rows),tuple(high),tuple(narrow))

    def profile(self):
        return dict(roles=Counter(x.kind() for x in self.rows),high=sum(self.high),
                    narrow=sum(self.narrow),modes=len(self.rows))

    def reference(self,policy='empty'):
        require(policy in ('empty','repeat','xor'),'strategy')
        cases=[x for x in self.rows if x.modes]
        require(cases and all(x.kind()!='unknown' for x in self.rows),'incomplete relation')
        result=[]
        for x in self.rows:
            if x.move:
                if policy=='repeat':v=bindings(cases[0].modes)
                else:v=Mode(0,False,local(0 if policy=='empty' else 6))
            else:v=bindings(x.modes)
            result.append(v)
        return tuple(result)


def phase(ref,bits):
    return tuple(Mode(z.shift,z.reverse,invert(z.rule) if bits>>i&1 else z.rule,z.gate)
                 for i,z in enumerate(ref))


def reverse(g,xs,sel):
    return tuple(g.MUX(sel,a,b) for a,b in zip(xs,reversed(xs),strict=True))


def shifted(g,ctrl,words,task):
    moves=[v.move for v in task.rows]
    require(any(moves),'shift missing')
    w=len(words[0])
    require(not (w&(w-1)),'shift width')
    keys={(v.source,v.count) for v in moves if v}
    require(len(keys)==1 and all(v is None or v.method in ('zero','sign') for v in moves),'mixed shifts')
    a,b=map(words.__getitem__,next(iter(keys)))
    left=ctrl.signal(v and not v.direction for v in moves)
    sign=ctrl.signal(v and v.method=='sign' for v in moves)
    half=w//2
    small=ctrl.signal(n and v for n,v in zip(task.narrow,moves,strict=True))
    ext=g.AND(a[half-1],sign)
    a=tuple(a[:half])+tuple(g.MUX(small,x,ext) for x in a[half:])
    fill=g.AND(a[-1],sign)
    xs=reverse(g,a,left)
    for i in range(w.bit_length()-1):
        size=1<<i
        take=g.AND(b[i],1^small) if size==half else b[i]
        ys=xs[size:]+(fill,)*size
        xs=tuple(g.MUX(take,a,b) for a,b in zip(xs,ys,strict=True))
    return reverse(g,xs,left)


def roles(ctrl,words,task,ref):
    by=[x.data if x.data else (0,1) for x in task.rows]
    shared=[]
    for l in range(2):
        rows=[]
        for d,z in zip(by,ref,strict=True):
            seq=words[d[l]]
            if z.shift and l==int(z.reverse):seq=align(seq,z.shift)
            rows.append(seq)
        shared.append([ctrl.choose(col) for col in zip(*rows,strict=True)])
    return shared


def outputs(g,task,modes,expr,tree,policy):
    w=task.word
    c=w.c
    pins=tuple(i*2 for i in range(g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    vals=[tuple(pins[i] for i in k) for k in c.operands]
    ops=roles(ctrl,vals,task,modes)
    memo={}
    def lower(lit):return realize(w.u,g,lit,pins,memo)
    gate=ctrl.choose(0 if s.rule.flag or u.move else lower(s.gate)
                     for u,s in zip(task.rows,modes,strict=True))
    ys=core(g,ctrl,modes,expr,ops,tree,'mux',gate,policy)
    if sum(task.high):
        on=ctrl.signal(task.high)
        ys[1:]=[g.OR(on,k) for k in ys[1:]]
    if any(r.move for r in task.rows):
        dst=shifted(g,ctrl,vals,task)
        sel=ctrl.signal(r.move for r in task.rows)
        ys=[g.OR(k,g.AND(sel,y)) for k,y in zip(ys,dst,strict=True)]
    if sum(task.narrow):
        sel=ctrl.signal(task.narrow)
        h=len(ys)//2
        ys[h:]=[g.MUX(sel,k,ys[h-1]) for k in ys[h:]]
    return ys


def alias(task,g,index):
    """Test whether a scalar result exposes bit zero under a mode mask."""
    w=task.word
    c=w.c
    u=w.u
    value=clone(w.g,u,[w.g.out[index]],u.pins)[0]
    cof=Cofactors(u)
    choices=[]
    for i,signals in enumerate(w.targets):
        x=cof.select((value,),c.ctrl,i)[0]
        if x==0:choices.append(0)
        elif x==signals[0]:choices.append(1)
        elif x==(signals[0]^1):choices.append(2)
        elif x==1:choices.append(3)
        else:return
    ctrl=Control(g,[2*i for i in c.ctrl])
    arg=g.out[c.result[0]]
    return ctrl.choose((0,arg,arg^1,1)[v] for v in choices)


def verify(ref,g,c,indices,leading=0,limit=800000):
    require(len(g.out)==len(ref.out) and g.n==ref.n,'interface mismatch')
    u=Universe(c.order(leading),cap=limit)
    def part(source):
        return clone(source,u,[source.out[i] for i in indices],u.pins)
    a=part(ref)
    b=part(g)
    require(a==b,'word mismatch '+str([i for i,x,y in zip(indices,a,b,strict=True) if x!=y][:4]))
    untouched=tuple(i for i in range(len(g.out)) if i not in indices)
    h=Graph(g.n)
    require(clone(ref,h,[ref.out[i] for i in untouched])==clone(g,h,[g.out[i] for i in untouched]),
            'other outputs changed')
    return dict(nodes=len(u.nodes),verified=indices,other=len(untouched))


def install(mod,task,modes,expr,tree,policy,aliases=True):
    w=task.word
    c=w.c
    g=Graph(w.g.n)
    g.out=[None]*len(w.g.out)
    for j,v in zip(c.result,outputs(g,task,modes,expr,tree,policy),strict=True):
        g.out[j]=v
    if aliases:
        for group in ports(mod,'output'):
            if len(group)==1:g.out[group[0]]=alias(task,g,group[0])
    old=[j for j,v in enumerate(g.out) if v is None]
    changed=[j for j,v in enumerate(g.out) if v is not None]
    vals=clone(w.g,g,[w.g.out[j] for j in old])
    for j,v in zip(old,vals,strict=True):g.out[j]=v
    g=g.prune()
    evidence=verify(w.g,g,c,changed)
    return g,evidence


def choose(modes,lib,method):
    if method=='separate':return disjoint(modes,lib)
    p,r=programs(modes,lib)
    return p[0].evaluate(r,lib)


def default(task,a,lib):
    width=len(task.word.c.result)
    for alt in a.policy:
        ref=task.reference(alt)
        for sign in a.phase:
            bits=sum((sign and bool(q.rule.transition))<<i for i,q in enumerate(ref))
            m=phase(ref,bits)
            for supply in a.supply:
                x=choose(m,lib,supply)
                for kind in a.tree:
                    z=base(width-1,kind)
                    for path in a.path:
                        policy=cells(z,path,random.Random(91))
                        yield f'{alt}.{sign}.{supply}.{kind}.{path}',m,x,z,policy


def explore(a):
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    for name,src in sources(a):
        t=cpu()
        try:
            top,mod=module(src)
            g=Compiler(mod).run()
            book=dict(engine=code(),source=sha(src),score=g.score(),words=[],programs={})
            pool={}
            for i,c in enumerate(groups(mod,g)):
                if i not in a.index:continue
                task=Task.recover(Word(g,c,cap=a.cap))
                info=task.profile()
                book['words'].append(info)
                print(name,i,info,flush=True)
                if 'unknown' in info['roles'] or not c.ctrl:continue
                for k,m,x,net,policy in default(task,a,lib):
                    try:
                        h,q=install(mod,task,m,x,net,policy)
                        sig=sha(h.binary())
                        if sig in pool:continue
                        pool[sig]=h
                        book['programs'][str(i)+'.'+k]=dict(graph=sig,size=h.score(),bdd=q,
                                        rtl=sha(h.verilog(top,mod['ports'],recover=False).encode()))
                        print(k,sig[:10],h.score(),q['nodes'],q['other'],round(cpu()-t,2),flush=True)
                    except (ValueError,OverflowError) as exc:print(k,'failed',str(exc)[:80],flush=True)
                    gc.collect()
                del task
                gc.collect()
            if a.measure and pool:
                book['baseline']=sha(g.binary())
                pool[book['baseline']]=g
                result=outcome(pool)
                book['result']=result
                for k,r in result.items():print(k[:10],r.get('area'),r.get('slack'),r.get('error'),flush=True)
            book['cpu']=cpu()-t
            write(a.out/(name+'.json'),book)
            print('done',name,len(pool),round(cpu()-t,2),resource.getrusage(0).ru_maxrss,flush=True)
        except (ValueError,KeyError) as exc:
            print(name,'ineligible',type(exc).__name__,str(exc)[:80],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--index',nargs='+',type=int,default=[0])
    p.add_argument('--phase',nargs='+',type=int,default=[0])
    p.add_argument('--tree',nargs='+',default=['linear','bk'])
    p.add_argument('--supply',nargs='+',default=['separate','joint'])
    p.add_argument('--policy',nargs='+',default=['empty'])
    p.add_argument('--path',nargs='+',default=['mux','generate'])
    p.add_argument('--cap',type=int,default=500000)
    p.add_argument('--measure',action='store_true')
    explore(p.parse_args())
