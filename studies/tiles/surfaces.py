"""Share a recovered recurrence across multiple results of a processor.

The first result is an arbitrary data, condition or shift table. A
secondary result can expose a recurrence under fewer control signals.
Lift that recurrence to the full control space. If the state, readout
and gate obligations agree, reuse its whole carry computation. This
must hold on every control valuation including unusual combinations.
"""
from basis import (C,Relation,Block,Graph,Control,carries,variable,semantic,lut,invert,apply,
              raw,sha,Path,require,library,low,index,costs,ORDERS,STYLES,SPECS,
              itertools,random,Counter,cpu,time,json,argparse,resource,code as grammar)
from compose import (Task,Word,roles,realize,shifted,alias,groups,ports,clone,
              verify,module,Compiler,sources,write,code as analysis)
from experiments import base,cells
from interventions import outcome
from dataclasses import dataclass
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+(grammar()+analysis()).encode())


@dataclass(frozen=True)
class Subject:
    top:str
    mod:dict
    g:Graph
    primary:Task
    companion:Task|None
    modes:tuple
    side:tuple


def lift(main,other):
    c=main.word.c
    d=other.word.c
    require(c.operands==d.operands and len(c.result)==len(d.result)
                 and not set(c.result)&set(d.result),'different buses')
    require(set(d.ctrl)<=set(c.ctrl),'opcodes')
    require(not any(other.narrow+other.high),'additional masks')
    indices=tuple(c.ctrl.index(k) for k in d.ctrl)
    entries=other.reference()
    for row,t in zip(other.rows,entries,strict=True):
        require(row.kind()=='state' and t.gate==1 and row.data==(0,1)
                and t.shift==0 and not t.rule.flag,'secondary relation')
    return tuple(entries[sum(((i>>j)&1)<<k for k,j in enumerate(indices))].rule
                       for i in range(1<<len(c.ctrl)))


def recover(src,main=0,other=-1,policy='empty',cap=650000):
    top,mod=module(src)
    g=Compiler(mod).run()
    choices=list(groups(mod,g))
    require(0<=main<len(choices) and -1<=other<len(choices) and other!=main,'buses')
    primary=Task.recover(Word(g,choices[main],cap=cap))
    modes=primary.reference(policy)
    secondary=None
    side=()
    if other>=0:
        secondary=Task.recover(Word(g,choices[other],cap=cap))
        side=lift(primary,secondary)
        for row,q,s in zip(primary.rows,modes,side,strict=True):
            if row.move:continue
            require(q.shift==0 and row.data in ((),(0,1)),'different orientation')
            v=q.rule
            if not v.transition:continue
            x=v if v.origin==s.origin else invert(v)
            require(x.transition==s.transition and (x.flag or x.emit==s.emit),'state mismatch')
    return Subject(top,mod,g,primary,secondary,modes,side)


def output_adjust(task,ctrl,words,ys):
    g=ctrl.g
    if any(task.high):
        bit=ctrl.signal(task.high)
        ys[1:]=[g.OR(bit,t) for t in ys[1:]]
    if any(t.move for t in task.rows):
        move=shifted(g,ctrl,words,task)
        on=ctrl.signal(x.move for x in task.rows)
        ys=[g.OR(t,g.AND(on,q)) for t,q in zip(ys,move,strict=True)]
    if any(task.narrow):
        sign=ctrl.signal(task.narrow)
        h=len(ys)//2
        ys[h:]=[g.MUX(sign,t,ys[h-1]) for t in ys[h:]]
    return ys


def extended(subject,g,ctrl,words,state,logic,tree,policy,extra):
    a,b=words
    p,v,z=ctrl.column(state.cols,words)
    start=ctrl.signal(state.initial)
    carry=carries(g,start,p[:-1],v[:-1],tree,'mux',policy)
    ys=[g.XOR(x,y) for x,y in zip(z,carry,strict=True)]
    direct=[]
    arithmetic=[]
    end=[]
    for row,t,gate,k in zip(subject.primary.rows,subject.modes,extra,state.initial,strict=True):
        use=row.kind()
        direct.append(gate if use=='logic' else 0)
        arithmetic.append(gate if use=='state' else 0)
        q=t.rule if t.rule.origin==k else invert(t.rule)
        term=lut(g,q.end,(a[-1],b[-1],carry[-1])) if q.flag else 0
        # Flags can have a terminal mask independent of arithmetic data.
        end.append(g.AND(term,gate))
    active=ctrl.choose(direct)
    select=ctrl.choose(arithmetic)
    (logic_bits,)=ctrl.column((logic,),words)
    out=[g.OR(g.AND(active,d),g.AND(select,s)) for d,s in zip(logic_bits,ys,strict=True)]
    out[0]=g.OR(out[0],ctrl.choose(end))
    return out,ys


def compile_graph(s,block,tree,policy=None,logic=None,aliases=True,verify_all=True):
    task=s.primary
    w=task.word
    c=w.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(s.g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    vals=tuple(tuple(pins[i] for i in k) for k in c.operands)
    memo={}
    extra=tuple(0 if row.move else realize(w.u,g,t.gate,pins,memo)
                for row,t in zip(task.rows,s.modes,strict=True))
    if s.companion:
        require(logic is not None and len(vals)==2 and all(block.enable),'secondary outputs')
        ys,secondary=extended(s,g,ctrl,vals,block,logic,tree,policy,extra)
        for i,t in zip(s.companion.word.c.result,secondary,strict=True):g.out[i]=t
    else:
        ops=roles(ctrl,vals,task,s.modes)
        ys=block.render(ctrl,ops,tree,policy,extra)
    ys=output_adjust(task,ctrl,vals,ys)
    for j,h in zip(c.result,ys,strict=True):g.out[j]=h
    if aliases:
        for group in ports(s.mod,'output'):
            if len(group)==1:g.out[group[0]]=alias(task,g,group[0])
    changed=[i for i,t in enumerate(g.out) if t is not None]
    old=[i for i,t in enumerate(g.out) if t is None]
    for j,t in zip(old,clone(s.g,g,[s.g.out[i] for i in old]),strict=True):g.out[j]=t
    g=g.prune()
    return g,verify(s.g,g,c,changed) if verify_all else None


@lru_cache(None)
def responses(u,v,w):
    return sum(1<<x for x in range(16) if apply(x,u,v)==w)


def residual(s,block,lib):
    # Two fanins of a residual program can be any already built wire.
    # Evaluate its requirements on the image of that wire pair. There
    # is no reliance on illegal opcodes or on processor-level assumptions.
    m=len(s.primary.word.c.ctrl)
    need=tuple(t.rule.emit&15 if v.kind()=='logic' else None for v,t in
                         zip(s.primary.rows,s.modes,strict=True))
    basis=tuple(dict.fromkeys((variable(0),variable(1))+block.cols))
    truth=[semantic(x,2,m) for x in basis]
    seen=set()
    for i,j in itertools.combinations(range(len(basis)),2):
        req=tuple(responses(a,b,q) if q is not None else 65535
                 for a,b,q in zip(truth[i],truth[j],need,strict=True))
        if not all(req):continue
        tests=set(req)
        cap=next(k for k in index(lib) if all(k&v for v in tests))
        chosen=tuple(low(k&cap) if v is not None else None for k,v in zip(req,need,strict=True))
        expr=lib.lower(chosen,m,(basis[i],basis[j]))
        require(all(n is None or n==t for t,n in zip(semantic(expr,2,m),need,strict=True)),'residual')
        if expr in seen:continue
        seen.add(expr)
        yield (i,j),expr


def plans(s,lib,count=3,styles=STYLES):
    values=s.side or tuple(t.rule for t in s.modes)
    seen=set()
    for style in styles:
        rel=Relation(values,style)
        cost,ix,w=rel.solve(lib)
        bank,_=costs(lib)
        n=0
        for j in cost.argsort(kind='stable'):
            if cost[j]>=10000:break
            masks=tuple(map(int,bank[ix[j]]))
            codes=tuple(map(low,map(int,w[j])))
            block=rel.program(lib,SPECS[j][:3],masks,codes)
            key=(block.cols,block.enable,block.initial,block.gate,block.terminal)
            if key in seen:continue
            seen.add(key)
            tag=style+'.'+str(j)
            for use,expr in residual(s,block,lib) if s.side else [((),None)]:
                yield tag+'.'+(''.join(map(str,use)) or 'solo'),block,expr
            n+=1
            if n>=count:break


def explore(a):
    lib=library()
    a.out.mkdir(parents=True,exist_ok=True)
    for name,src in sources(a):
        t=cpu()
        wall=time.monotonic()
        s=recover(src,a.main,a.other)
        print('source',name,s.g.score(),s.primary.profile(),len(s.side),round(cpu()-t,3),flush=True)
        record=dict(engine=code(),parent=sha(src),main=a.main,other=a.other,
                  baseline=sha(s.g.binary()),plans={},failed={})
        graphs={record['baseline']:s.g}
        for tag,b,x in plans(s,lib,a.take,a.styles):
            for kind in a.trees:
                tree=base(len(s.primary.word.c.result)-1,kind)
                for form in a.cells:
                    key=tag+'.'+kind+'.'+form
                    policy=cells(tree,form,random.Random(270))
                    g,_=compile_graph(s,b,tree,policy,x,verify_all=False)
                    h=sha(g.binary())
                    if h in graphs:continue
                    try:
                        g,q=compile_graph(s,b,tree,policy,x)
                        require(sha(g.binary())==h,'unstable')
                    except ValueError as e:
                        record['failed'][key]=str(e)[:110]
                        print('failed',key,record['failed'][key],flush=True)
                        if len(record['failed'])>3:raise
                        continue
                    print(key,g.score(),q['nodes'],round(cpu()-t,3),flush=True)
                    record['plans'][key]=dict(block=b.cols,logic=x,score=g.score(),graph=h,proof=q)
                    graphs[h]=g
                    if len(graphs)>a.limit:break
                if len(graphs)>a.limit:break
            if len(graphs)>a.limit:break
        if a.measure:
            record['metrics']={}
            for j in range(0,len(graphs),6):
                batch=dict(list(graphs.items())[j:j+6])
                q=outcome(batch)
                for h,v in q.items():print('map',h[:8],v.get('area'),v.get('slack'),v.get('error'),flush=True)
                record['metrics'].update(q)
                write(a.out/(name+'.json'),record)
        record.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak_kib=resource.getrusage(0).ru_maxrss)
        write(a.out/(name+'.json'),record)
        print('total',len(graphs),len(record['failed']),record['cpu'],record['peak_kib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--styles',choices=STYLES,nargs='+',default=list(STYLES))
    p.add_argument('--trees',nargs='+',default=['bk','linear'])
    p.add_argument('--cells',nargs='+',default=['mux'])
    for k,v in dict(main=0,other=-1,take=1,limit=12).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--measure',action='store_true')
    explore(p.parse_args())
