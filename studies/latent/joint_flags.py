"""Recover a hidden carry even when it is observable only through flags.

For each main opcode, inspect the entire vector of residual scalar
outputs under every assignment to a pin not used in the bus cone.
A state machine is allowed to run when its bus readout is disabled.
Its terminal carry, prior carry, and their difference can be tapped
independently. All tests below are on Boolean functions, never names.
"""
from adapt_word import (discover,code as recovery,library,sources,module,Path,argparse,Task,Relation,programs,
     Graph,clone,Control,sha,raw,cpu,time,verify,rtl,itertools,require,Cofactors,Counter,replace,
     reuse,base,roles,measure,write,resource,realize,sys,json)
from algebra import carries,execute,lut
from adapt_word import output_adjust


def code():return sha(Path(__file__).read_bytes()+recovery().encode())


def carry(u,inputs,origin,transition):
    c=origin
    for left,right in zip(*inputs,strict=True):
        a=u.pins[left],u.pins[right],c
        c=lut(u,transition,a)
    prev=a[2]
    return c,prev,u.AND(c,prev^1)^1,u.AND(c^1,prev)^1


def decode(u,cb):
    last,prev,l,r=cb
    return (0,last,prev,u.AND(l,r)^1)


def recover(rec):
    s=rec.subject
    w=s.primary.word
    u=w.u
    c=w.c
    require(len(c.extra)<=4 and len(c.operands)==2 and all(
        not m.shift and m.gate==1 and not m.rule.flag and
        not row.move for row,m in zip(s.primary.rows,s.modes,strict=True)),'unhandled domain')
    ids=[i for i in range(len(s.g.out)) if i not in c.result]
    ys=clone(s.g,u,[s.g.out[i] for i in ids],u.pins)
    zero=1
    for v in w.values:zero=u.AND(zero,v^1)
    known={v>>1 for v in (*w.values,zero)}
    residual=[(i,k) for i,k in zip(ids,ys,strict=True) if k>>1 not in known]
    require(0<len(residual)<=8,'flag count')
    cof=Cofactors(u)
    modes=s.modes
    symbolic=sorted({(m.rule.origin,m.rule.transition) for m in modes if m.rule.transition})
    require(0<len(symbolic)<=16,'no recurrent bit')
    keys=list(zip(*rec.keys,strict=True))
    pending={}
    for key in set(keys):
        inp=tuple(c.operands[i] for i in key)
        pending[key]={z:decode(u,carry(u,inp,*z)) for z in symbolic}
    t=[]
    n=len(modes)
    profiles=[]
    for j,key in enumerate(keys):
        fixed=cof.select([z for _,z in residual],c.ctrl,j)
        required=sum((cof.select(fixed,c.extra,l) for l in range(1<<len(c.extra))),())
        q=modes[j].rule
        choices=[]
        for z,signals in pending[key].items():
            if q.transition and (q.origin,q.transition)!=z:continue
            encoding=dict()
            for k,v in enumerate(signals):
                encoding.setdefault(v,2*k)
                encoding.setdefault(v^1,2*k+1)
            if all(d in encoding for d in required):
                choices.append((z,tuple(encoding[d] for d in required)))
        if not choices:
            print('unresolved',j,sorted(set(required)),q,symbolic,keys[j],flush=True)
            raise ValueError('unhandled flags')
        t.append(choices)
    # Fill unconstrained transitions by matching the nearest opcode that
    # has the same supported state. Every completion is checked again.
    constrained=[j for j,v in enumerate(t) if len(v)==1]
    final=[]
    for i,q in enumerate(t):
        if len(q)==1:final.append(q[0]);continue
        by=dict(q)
        common=Counter(t[j][0][0] for j in constrained if t[j][0][0] in by)
        z=min(by,key=lambda z:(min(((i^j).bit_count() for j in constrained if t[j][0][0]==z),default=999),
                      -common[z],z))
        final.append((z,by[z]))
    rules=[replace(m,rule=replace(m.rule,origin=o,transition=k)) for m,((o,k),v) in
           zip(s.modes,final,strict=True)]
    forced=replace(rec,subject=replace(s,modes=tuple(rules)))
    return forced,dict(pins=[i for i,x in residual],signals=[v for z,v in final],states=symbolic,
              unambiguous=len(constrained),nodes=len(u.nodes))


def emit(rec,plan,block,tree):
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
    words=roles(ctrl,inputs,t,s.modes)
    require(all(block.gate) and not any(t is not None for t in block.terminal),'readout')
    p,v,z=ctrl.column(block.cols,words)
    initial=ctrl.signal(block.initial)
    encoding=getattr(block,'encoding',0)
    states=carries(g,initial,p[:-1],v[:-1],tree,encoding)
    use=ctrl.signal(block.enable)
    ys=[g.XOR(k,g.AND(use,r)) for k,r in zip(z,states,strict=True)]
    ys=output_adjust(t,ctrl,inputs,ys)
    if any(rec.tails):
        original=tuple(ys)
        for j in range(len(ys)):
            if not any(u and j>=u[0] for u in rec.tails):continue
            ys[j]=ctrl.choose(original[j] if not q or j<q[0] else
                    original[q[0]-1] if q[1] else 0 for q in rec.tails)
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    share=reuse(rec,g,ys)
    prev=states[-1]
    final=execute(g,encoding,p[-1],v[-1],prev)
    phase=ctrl.signal(tuple(m.rule.origin^v for m,v in zip(s.modes,block.initial,strict=True)))
    taps=(0,g.XOR(final,phase),g.XOR(prev,phase),g.XOR(prev,final))
    ctl=Control(g,[pins[i] for i in c.extra])
    for j,idx in enumerate(plan['pins']):
        def resolve(q):
            return taps[q>>1]^(q&1)
        g.out[idx]=ctl.choose(ctrl.choose(resolve(row[j+l*len(plan['pins'])])
                          for row in plan['signals']) for l in range(1<<len(c.extra)))
    require(all(v is not None for v in g.out),'incomplete output')
    return g.prune(),share


def run(a):
    lib=library()
    for name,src in sources(a):
        t=cpu()
        top,mod=module(src)
        rec,bound=next(discover(top,mod))
        rec,tap=recover(rec)
        print(name,len(tap['signals']),tap['unambiguous'],tap['states'],tap['nodes'],tap['pins'],flush=True)
        path=a.out/(name+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        cfg=dict(source=sha(src),engine=code(),contract=bound,plan=sha(raw(tap)),arms=a.arms,
                 trees=a.trees,mapping=a.map)
        record=dict(cfg=cfg,actions={},metrics={})
        if path.exists():
            old=json.loads(path.read_bytes())
            require(old['cfg']==cfg,'changed run')
            record['metrics']=old['metrics']
        texts={}
        for block,desc in programs(rec,lib,a.arms,['free']):
            for tree in a.trees:
                g,shared=emit(rec,tap,block,tree)
                h=sha(g.binary())
                proof=verify(rec.subject,g)
                text=rtl(rec.subject,g)
                texts[h]=text
                k=desc['arm']+'.'+tree
                record['actions'][k]=dict(desc,tree=tree,graph=h,proof=proof,aliases=shared,
                                        score=g.score(),text=sha(text))
                print(k,h[:9],g.score(),proof['nodes'],cpu()-t,flush=True)
        record['seal']=sha(raw(record['actions']))
        write(path,record)
        if a.map:
            for k,data in record['actions'].items():
                h=data['graph']
                if h not in record['metrics']:
                    record['metrics'][h]=measure(texts[h],top)
                    write(path,record)
                m=record['metrics'][h]
                print(k,h[:9],m.get('area'),m.get('slack'),m.get('error'),cpu()-t,flush=True)
        record.update(cpu=cpu()-t,peak=resource.getrusage(0).ru_maxrss)
        write(path,record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--trees',nargs='+',default=['bk','sk'])
    p.add_argument('--arms',nargs='+',default=['static','catalogue','select','suppress','generate'])
    p.add_argument('--map',action='store_true')
    run(p.parse_args())
