"""Integrate variable-distance movement with the gates of a processor ALU.

Only defined two-valued combinational source is eligible. Every part
outside the selected cone is kept. Share proved aliases across outputs.
A structural schedule never authorizes use without the formal and
implementation gates.
"""
from splice_bus import (Assembly,Operator,methods,proposals,dataclass,replace,Counter,cpu,require,
           sha,raw,json,time,Path,resource,Graph,Control,clone,base,measure,rtl,verify,argparse,
           library,stamp,code as synthesis)
from adapt_word import (roles,discover,realize,alias,reuse,ports,write,sources,module,
                    code as boundary)
import gc


def code():return sha(Path(__file__).read_bytes()+(synthesis()+boundary()).encode())


def operator(rec):
    s=rec.subject
    t=s.primary
    return Operator(tuple(z.rule for z in s.modes),tuple(x.move for x in t.rows),t.narrow,len(t.word.c.result))


def combine(rec,assembly,net,order):
    s=rec.subject
    t=s.primary
    c=t.word.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    buses=tuple(tuple(pins[i] for i in a) for a in c.operands)
    inputs=tuple(tuple(ctrl.choose(buses[i][bit] for i in choices) for bit in range(len(c.result)))
                 for choices in rec.keys)
    # Shift-only opcodes do not change operand orientation further.
    require(all(not row.move or not row.data and not q.shift
                for row,q in zip(t.rows,s.modes,strict=True)),'shift roles')
    words=tuple(tuple(word) for word in roles(ctrl,inputs,t,s.modes))
    ys=list(assembly.insert(g,ctrl,words,net,order))
    memo={}
    enable=ctrl.choose(1 if row.move else realize(t.word.u,g,q.gate,pins,memo)
                  for row,q in zip(t.rows,s.modes,strict=True))
    if enable!=1:ys=[g.AND(enable,y) for y in ys]
    if any(t.high):
        mask=ctrl.signal(t.high)
        ys[1:]=[g.OR(mask,t) for t in ys[1:]]
    if any(t.narrow):
        sign=ctrl.signal(t.narrow)
        h=len(ys)//2
        ys[h:]=[g.MUX(sign,t,ys[h-1]) for t in ys[h:]]
    if any(rec.tails):
        original=tuple(ys)
        for j in range(len(ys)):
            if not any(u and j>=u[0] for u in rec.tails):continue
            ys[j]=ctrl.choose(original[j] if not q or j<q[0] else
                     original[q[0]-1] if q[1] else 0 for q in rec.tails)
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    shared=reuse(rec,g,ys)
    for bundle in ports(s.mod,'output'):
        if len(bundle)==1 and g.out[bundle[0]] is None:
            g.out[bundle[0]]=alias(t,g,bundle[0])
    remain=[i for i,v in enumerate(g.out) if v is None]
    for j,y in zip(remain,clone(s.g,g,[s.g.out[i] for i in remain]),strict=True):g.out[j]=y
    return g.prune(),shared


def grids(t,k):
    h=t-1
    yield 'in',(0,)*k
    yield 'out',(h,)*k
    if t>2:yield 'inside',(t//2,)*k
    yield 'center',(0,)*(k//2)+(h,)*(k-k//2)
    yield 'stairs',tuple(i*h//(k-1) for i in range(k))
    yield 'first',(0,)+(h,)*(k-1)
    yield 'last',(0,)*(k-1)+(h,)


def circuits(rec,d,lib,a):
    mp=dict(methods(d.k))
    nets=a.network or ['reverse0','rotate1.'+str((d.k+1)//2)]
    for mode in a.select:
        for flow in [False,True]:
            assembly=Assembly.synth(d,lib,mode,flow,a.tree)
            for name in nets:
                net=mp[name]
                cases=[('parallel',())] if not flow else grids(len(assembly.sites),net.depth())
                for pattern,order in cases:
                    if a.pattern and pattern not in a.pattern:continue
                    yield '.'.join((mode,name,pattern)),assembly,net,order


def evaluate(name,src,lib,a):
    t=cpu()
    wall=time.monotonic()
    top,mod=module(src)
    rec,proof=next(discover(top,mod))
    d=operator(rec)
    print(name,d.w,d.m,rec.subject.primary.profile(),'setup',round(cpu()-t,3),flush=True)
    file=a.out/(name+'.json')
    cfg=dict(code=code(),source=sha(src),options=dict(select=a.select,tree=a.tree,pattern=a.pattern,
             network=a.network),technology=stamp(),contract=proof,identity=sha(raw(rec.material())))
    r=dict(cfg=cfg,actions={},metrics={},failed={})
    if file.is_file():
        old=json.loads(file.read_bytes())
        require(raw(cfg)==raw(old['cfg']),'inconsistent continuation')
        r['metrics']=old['metrics']
    seen={}
    for tag,assembly,net,order in circuits(rec,d,lib,a):
        g,alias=combine(rec,assembly,net,order)
        h=sha(g.binary())
        print(name,tag,h[:10],len(assembly.sites),g.score(),order,flush=True)
        if h not in seen:
            try:valid=verify(rec.subject,g)
            except (ArithmeticError,ValueError) as e:
                r['failed'][tag]=str(e)[:100]
                print('rejected',tag,str(e)[:100],flush=True)
                continue
            seen[h]=valid
        text=rtl(rec.subject,g)
        r['actions'][tag]=dict(graph=h,rtl=sha(text),score=g.score(),sites=len(assembly.sites),
             steps=order,identity=assembly.identity,proof=seen[h],aliases=alias)
        r.update(seal=sha(raw([r['actions'],r['failed']])),cpu=cpu()-t,wall=time.monotonic()-wall,
                 peak=resource.getrusage(0).ru_maxrss)
        write(file,r)
        if a.map and h not in r['metrics']:
            v=measure(text,top)
            print('price',h[:10],v.get('area'),v.get('slack'),v.get('error'),round(cpu()-t,3),flush=True)
            r['metrics'][h]=v
            write(file,r)
        if len(seen)%12==0:gc.collect()
    r.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
    write(file,r)
    print(name,'done',len(seen),len(r['failed']),round(r['cpu'],3),flush=True)


def run(a):
    lib=library()
    a.out.mkdir(exist_ok=True,parents=True)
    for name,src in sources(a):
        try:evaluate(name,src,lib,a)
        except (ValueError,StopIteration) as e:
            print(name,'unavailable',type(e).__name__,str(e)[:150],flush=True)
            if a.strict:raise
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    for k in ('network','pattern','only'):p.add_argument('--'+k,nargs='+',required=(k=='only'))
    p.add_argument('--select',nargs='+',default=['k2','static'])
    p.add_argument('--tree',default='bk')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--map',action='store_true')
    run(p.parse_args())

