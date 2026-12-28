"""Create a two-operand program when the input selects more than two buses.

Every valuation gets a pair of operand indices. A variable shift selects
its data and shift count as that same pair. Resolve extensions by proving
their bit-by-bit definition. No input bit is fixed and no opcode is
dropped. Check every module output after composition.
"""
from word_contract import (sha,raw,require,cpu,Path,json,Counter,resource,argparse,library,Task,
                  contract,LABELS,GATES,gate_seeds,base,random,invert,sources,movement_cases,
                  modify,verify,measure,rtl,Graph,clone,roles,ports,alias,Control,cells,write,realize,
                  Subject,groups,module,Compiler,Word,Analyze,analyze,Branch,Cofactors,Mode,Move,
                  Universe,local,replace,dataclass,sys,itertools,defaults,code as boundary)
from surfaces import output_adjust
from algebra import Relation,static,generate,composition
from infer import evaluate
import time


def code():return sha(Path(__file__).read_bytes()+boundary().encode())


def extend(w,sig,cof):
    data=w.c.operands
    n=len(sig)
    # Infer a common input bit operation and a run of zeros or copies.
    # Reject a cofactor with any dependence outside that prefix.
    for width in range(n-1,1,-1):
        tail=sig[width:]
        if not (all(x==0 for x in tail) or all(x==sig[width-1] for x in tail)):continue
        ops=tuple(x[:width] for x in data)
        inside=sum(1<<cof.rank[y] for x in ops for y in x)
        if any(w.u.dep[s>>1]&~inside for s in sig[:width]):continue
        q=analyze(cof,sig[:width],ops)
        if q.kind()!='logic':continue
        for v in q.modes:
            a,b=(ops[i] for i in q.data)
            require(evaluate(w.u,v,a,b)==sig[:width],'unverified extension')
        return q,(width,int(tail[0]==sig[width-1]))
    raise ValueError('irregular word')


def fit_inputs(choices,n):
    # Favor one pin for every valuation, then a single literal. A
    # requested input index must be respected even when it is rare.
    known=[(j,t) for j,t in enumerate(choices) if t is not None]
    if not known:return (0,)*len(choices)
    vals=list(dict.fromkeys(t for j,t in known))
    if len(vals)==1:return (vals[0],)*len(choices)
    if len(vals)==2:
        for u,v in [vals,vals[::-1]]:
            for k in range(n):
                def pick(j):return v if j>>k&1 else u
                if all(pick(j)==t for j,t in known):return tuple(pick(j) for j in range(len(choices)))
    most=Counter(x for _,x in known).most_common(1)[0][0]
    return tuple(v if v is not None else most for v in choices)


@dataclass(frozen=True)
class Recovery:
    subject:Subject
    primary:int
    keys:tuple
    tails:tuple

    def material(self):
        return dict(main=self.primary,keys=self.keys,extensions=self.tails,
           profile=self.subject.primary.profile(),unique=len(set(t.rule for t in self.subject.modes)))


def canonical(top,mod,g,c,i,cap):
    w=Word(g,c,cap=cap)
    task=Analyze.recover(w)
    cof=Cofactors(w.u)
    cache={}
    rows=[]
    operands=[]
    extensions=[]
    for sig,q in zip(w.targets,task.rows,strict=True):
        extension=None
        if q.kind()=='unknown':
            if sig not in cache:cache[sig]=extend(w,sig,cof)
            q,extension=cache[sig]
        if q.move:
            a,b=q.move.source,q.move.count
            r=replace(q,move=replace(q.move,source=0,count=1))
        else:
            require(len(q.data)==2,'irregular operands')
            a,b=(v if v in q.active else None for v in q.data)
            r=replace(q,data=(0,1))
        require(set(q.active)<={a,b},'unbound input')
        rows.append(r)
        operands.append((a,b))
        extensions.append(extension)
    keys=tuple(fit_inputs(column,len(c.ctrl)) for column in zip(*operands,strict=True))
    require(all(u is None or keys[j][i]==u for i,row in enumerate(operands)
            for j,u in enumerate(row)),'wrong operand multiplexing')
    effective=replace(task,rows=tuple(rows))
    modes=effective.reference('empty')
    sub=Subject(top,mod,g,effective,None,modes,())
    return Recovery(sub,i,keys,tuple(extensions))


def discover(top,mod,cap=650000):
    clean,proof=defaults(top,mod)
    g=Compiler(clean).run()
    for j,c in sorted(enumerate(groups(clean,g)),key=lambda x:-len(x[1].result)):
        if len(c.result)>64 or len(c.ctrl)>9:continue
        try:out=canonical(top,clean,g,c,j,cap)
        except (ValueError,ArithmeticError):continue
        if any(q.rule.transition for q in out.subject.modes):yield out,proof


def reuse(rec,g,ys):
    # In a multibit flag bundle some outputs are exact functions of the
    # optimized bus. Prove each identity in the source BDD before sharing.
    w=rec.subject.primary.word
    u=w.u
    source=w.g
    remaining=[i for i,y in enumerate(g.out) if y is None]
    if not remaining:return {}
    if len(remaining)>12:return {}
    known=clone(source,u,[source.out[i] for i in remaining],u.pins)
    result={}
    zero=1
    for v in w.values:zero=u.AND(zero,v^1)
    templates=[(v,ys[j],'bit'+str(j)) for j,v in enumerate(w.values)]
    templates.append((zero,g.ANY(ys)^1,'zero'))
    for j,v in zip(remaining,known,strict=True):
        for target,value,meaning in templates:
            if (v>>1)==(target>>1):
                inv=v^target
                g.out[j]=value^inv
                result[str(j)]=[meaning,inv]
                break
    return result


def emit(rec,block,tree='bk',motion='reverse',aliases=True):
    s=rec.subject
    t=s.primary
    w=t.word
    c=w.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(i*2 for i in range(s.g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    buses=tuple(tuple(pins[i] for i in a) for a in c.operands)
    inputs=tuple(tuple(ctrl.choose(buses[i][bit] for i in choices) for bit in range(len(c.result)))
                 for choices in rec.keys)
    memo={}
    extra=tuple(0 if row.move else realize(w.u,g,q.gate,pins,memo)
          for row,q in zip(t.rows,s.modes,strict=True))
    words=roles(ctrl,inputs,t,s.modes)
    tree=base(len(c.result)-1,tree) if isinstance(tree,str) else tree
    ys=block.render(ctrl,words,tree,None,extra)
    if motion=='reverse':ys=output_adjust(t,ctrl,inputs,ys)
    else:
        k=len(c.result).bit_length()-1
        network=dict(movement_cases(k))[motion]
        ys=modify(t,ctrl,inputs,ys,network)
    if any(rec.tails):
        original=tuple(ys)
        for j in range(len(ys)):
            if not any(u and j>=u[0] for u in rec.tails):continue
            ys[j]=ctrl.choose(original[j] if not q or j<q[0] else
                    original[q[0]-1] if q[1] else 0 for q in rec.tails)
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    shared=reuse(rec,g,ys) if aliases else {}
    if aliases:
        for bundle in ports(s.mod,'output'):
            if len(bundle)==1 and g.out[bundle[0]] is None:
                g.out[bundle[0]]=alias(t,g,bundle[0])
    old=[j for j,v in enumerate(g.out) if v is None]
    for j,v in zip(old,clone(s.g,g,[s.g.out[i] for i in old]),strict=True):g.out[j]=v
    return g.prune(),shared

def programs(rec,lib,arms,styles):
    words=tuple(t.rule for t in rec.subject.modes)
    w=len(rec.subject.primary.word.c.result)
    for style in styles:
        for name in arms:
            if name=='static':
                p,b=static(Relation(words,style),lib)
                yield b,dict(style=style,arm=name,price=p,events=None)
            elif name=='catalogue':
                q,_=generate(Task(Relation(words,style),lib),w,'catalogue',None,None)
                seq,b,p,_=q[0]
                yield b,dict(style=style,arm=name,price=p,events=seq)
            else:
                k=LABELS.index(name)
                task=contract(words,style,k,lib)
                opts=gate_seeds(task,[()]+[(j,) for j in range(len(GATES))],w,6)
                if not opts:continue
                b,q=min(opts,key=lambda t:t[1]['proxy'])
                yield b,dict(q,arm=name,style=style)


def run(a):
    lib=library()
    for name,src in sources(a):
        t=cpu()
        wall=time.monotonic()
        top,mod=module(src)
        rec,bound=next(discover(top,mod))
        s=rec.subject
        desc=rec.material()
        print(name,desc['profile'],desc['unique'],len([u for u in rec.tails if u]),
             round(cpu()-t,3),flush=True)
        cfg=dict(contract=bound,engine=code(),source=sha(src),arms=a.arms,styles=a.styles,
              trees=a.trees,motions=a.motions,plan=sha(raw(desc)),mapping=a.map)
        path=a.out/(name+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        record=dict(cfg=cfg,actions={},metrics={})
        if path.exists():
            old=json.loads(path.read_bytes())
            require(old['cfg']==cfg,'identity')
            record['metrics']=old['metrics']
        pool={}
        for b,plan in programs(rec,lib,a.arms,a.styles):
            for tree,motion in itertools.product(a.trees,a.motions):
                g,share=emit(rec,b,tree,motion)
                h=sha(g.binary())
                if h not in pool:
                    proof=verify(s,g)
                    pool[h]=proof,rtl(s,g)
                proof,text=pool[h]
                tag='.'.join([plan['style'],plan['arm'],tree,motion])
                record['actions'][tag]=dict(plan,graph=h,text=sha(text),tree=tree,motion=motion,
                      proof=proof,shared=share,score=g.score(),seal=sha(raw([b.cols,b.witness])))
                print(name,'verified',tag,h[:9],g.score(),proof['nodes'],share,round(cpu()-t,3),flush=True)
        record['seal']=sha(raw(record['actions']))
        write(path,record)
        for tag,q in record['actions'].items():
            h=q['graph']
            if not a.map:continue
            if h not in record['metrics']:
                record['metrics'][h]=measure(pool[h][1],top)
                write(path,record)
            x=record['metrics'][h]
            print(name,tag,h[:9],x.get('area'),x.get('slack'),x.get('error',''),round(cpu()-t,3),flush=True)
        record.update(cpu=cpu()-t,wall=time.monotonic()-wall,peak=resource.getrusage(0).ru_maxrss)
        write(path,record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--trees',nargs='+',default=['bk','sk'])
    p.add_argument('--motions',nargs='+',default=['reverse'])
    p.add_argument('--styles',nargs='+',default=['steady'])
    p.add_argument('--arms',nargs='+',default=['static','catalogue','select','suppress','generate'])
    p.add_argument('--map',action='store_true')
    run(p.parse_args())
