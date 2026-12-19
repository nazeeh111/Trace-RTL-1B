"""Incremental, multi-output resynthesis with explicitly computed observability.

A replacement for r is legal if (new XOR r) AND D_r is unsatisfiable,
where D_r is the OR of output changes after flipping r. The solver checks
this on free primary inputs. Each accepted substitution changes the graph
before another observability relation can be used.
"""
from collections import Counter,defaultdict
from functools import lru_cache
import time,sys
from predicate import Predicates,Task,key,decode,Graph
from build import complete,State,verify

def clone(g,model,beam,seed):
    h=Predicates(g.n,model,beam,seed,max_queries=2500)
    names=[2*i for i in range(g.n+1)]
    def val(x):return names[x>>1]^(x&1)
    for a,b in g.gates[g.n+1:]:names.append(h.AND(val(a),val(b)))
    h.out=list(map(val,g.out))
    h.freeze(h.out)
    return h

def snap(g):
    todo=[x>>1 for x in g.out]
    refs=Counter(todo)
    parents=defaultdict(list)
    sinks=set(todo)
    seen=set()
    while todo:
        i=todo.pop()
        if i<=g.n or i in seen:continue
        seen.add(i)
        for x in g.gates[i]:
            j=x>>1
            todo.append(j)
            refs[j]+=1;parents[j].append(i)
    return seen,refs,parents,sinks,max(g.level[k] for k in sinks)

def cone(g,r,refs,cap=240):
    dead={r}
    hits=Counter()
    todo=[r]
    while todo and len(dead)<cap:
        i=todo.pop()
        for x in g.gates[i]:
            k=x>>1
            hits[k]+=1
            if k>g.n and hits[k]==refs[k]:
                dead.add(k)
                todo.append(k)
    return dead,set(hits.keys())-dead-{0}

def observed(g,r,parents,sinks,budget=80):
    if r in sinks:return 1
    # Stop at an internal frontier if a root fans out widely. Requiring
    # that *all* boundary signals agree is conservative.
    todo=[r]
    active=set()
    while todo:
        i=todo.pop()
        if i in active:continue
        active.add(i)
        if len(active)>budget:return 1
        todo.extend(parents[i])
    flip={r:r*2+1}
    def map_lit(v):return flip.get(v>>1,v&~1)^(v&1)
    for i in sorted(active-{r}):
        a,b=g.gates[i]
        flip[i]=g.AND(map_lit(a),map_lit(b))
    return g.ANY(g.XOR(flip[k],k*2) for k in sinks&active)

def replace(g,live,r,t):
    changed={r:t}
    def val(v):return changed.get(v>>1,v&~1)^(v&1)
    for i in sorted(live):
        if i<=r:continue
        a,b=g.gates[i]
        u,v=val(a),val(b)
        if u!=a or v!=b:changed[i]=g.AND(u,v)
    return list(map(val,g.out))

def firstset(x,k=12):
    bits=[]
    while x and len(bits)<k:
        b=x&-x;bits.append(b);x-=b
    return bits

@lru_cache(maxsize=16384)
def expand(bits,n):
    u=(1<<n)-1;v=0
    while bits:
        k=bits&-bits;bits-=k
        v|=u<<((k.bit_length()-1)*n)
    return v

def choose(g,r,lo,hi,refs,available,edge,mode=0):
    low=g.signal(lo);high=g.signal(hi)
    care=low|high
    if not low or not high:return [],None,int(bool(high))
    target=g.dependencies(r*2)
    seen=set()
    order=[]
    for i in available:
        if i==0 or g.level[i]>=g.level[r] or not (g.dependencies(i*2)&target):continue
        sig=g.signal(i*2)&care
        if sig==high:return [],None,i*2
        if sig==low:return [],None,i*2+1
        if not sig or sig==care:continue
        equiv=key(sig,care)
        if equiv in seen:continue
        seen.add(equiv)
        matches=(sig&high).bit_count()
        errors=(sig&low).bit_count()
        gap=abs(matches*low.bit_count()-errors*high.bit_count())
        closeness=int(i in edge)
        overlap=(g.dependencies(i*2)&target).bit_count()
        order.append(((gap,closeness,int(refs[i]>1),overlap,-g.level[i],-i),i,sig))
    if not order:return [],None,None
    order.sort(reverse=True)
    top=order[:64]+[row for row in order[64:] if row[1] in edge][:16]
    pos=firstset(high);neg=firstset(low)
    m=len(neg)
    uncovered=(1<<(m*len(pos)))-1
    dup=uncovered//((1<<m)-1)
    # Each bit is a pair of counterposed rows. A useful divisor separates it.
    hits={}
    vals={}
    for _,i,z in top:
        p=sum((1<<k) for k,b in enumerate(pos) if b&z)
        q=sum((1<<k) for k,b in enumerate(neg) if b&z)
        hits[i]=expand(p,m)^(dup*q)
        vals[i]=z
    chosen=[]
    cap=11
    while uncovered and len(chosen)<cap:
        x=max(hits,key=lambda j:(hits[j]&uncovered).bit_count())
        if not hits[x]&uncovered:break
        chosen.append(x)
        uncovered&=~hits[x]
    if uncovered:return [],None,None
    leading=[i for _,i,_ in top[:(2 if mode==0 else 4)]]
    inner=[i for _,i,_ in top if i in edge][:5]
    keep=list(dict.fromkeys(chosen+leading+inner+list(vals)))[:cap]
    return [i*2 for i in keep],([vals[i] for i in keep],high,care),None

def solve(g,x,spec,budget):
    if not spec or len(x)<2:return None
    vals,y,care=spec
    t=Task(tuple(vals),y,care,budget)
    if g.net is None:
        sol=complete(State(0,t.leaves,(),0.),t)
    else:
        [sol],count=decode([t],g.net,beam=g.beam,seed=g.seed)
        g.hist['policies']+=int(count>0)
        g.hist['states']+=count
    if sol is None:return None
    if not verify(t,sol):raise ValueError('invalid truth program')
    prog,k,inv=sol
    wires=x.copy()
    for i,j,op in prog:
        a,b=wires[i],wires[j]
        v=g.XOR(a,b) if op==4 else g.AND(a^(op&1),b^((op>>1)&1))
        wires.append(v)
    return (wires[k] if k>=0 else 0)^inv,len(prog)

def resub(src,model,beam=4,seed=31,limit=120,tries=3,cares=True):
    t=time.process_time()
    g=clone(src,model,beam,seed)
    try:
        snapshot=snap(g)
        live,refs,users,sinks,depth=snapshot
        start=len(live)
        def priority(i):
            n=len(cone(g,i,refs)[0])
            support=g.dependencies(2*i).bit_count()
            return (int(i in sinks),int(3<=n<=30),int(support<=16),n,min(8,refs[i]),g.level[i],-i)
        order=sorted(live,key=priority,reverse=True)
        # Enrich the initial truth sample without asking for labels on invalid states.
        for r in order[:limit]:
            x=g.signal(2*r)
            if min(x.bit_count(),g.samples-x.bit_count())>=4:continue
            ce=g.witness((2*r)^int(x.bit_count()>=4))
            if ce is not None and ce is not False:g.record(ce)
        for r in order:
            live,refs,users,sinks,depth=snapshot
            if r not in live:continue
            if g.hist['queries']>=limit or g.hist['sat']>=g.limit or len(g.gates)>70000:break
            dead,edge=cone(g,r,refs)
            if len(dead)<2 or len(edge)>28:continue
            domain=observed(g,r,users,sinks) if cares else 1
            hi=g.AND(2*r,domain);lo=g.AND(2*r+1,domain)
            g.hist['queries']+=1
            budget=min(6,len(dead)-1)
            pool=sorted(set(refs)-dead)
            for attempt in range(tries):
                xs,spec,wire=choose(g,r,lo,hi,refs,pool,edge,attempt%2)
                length=0
                if wire is None:
                    proposal=solve(g,xs,spec,budget)
                    if proposal is None:break
                    wire,length=proposal
                if wire==2*r:break
                if g.level[wire>>1]>g.level[r]+2:break
                if r in g.cone(wire):break
                ce=g.witness(domain,g.XOR(r*2,wire))
                if ce is None:break
                if ce is not False:
                    g.hist['counterexamples']+=1
                    g.record(ce)
                    continue
                prev=g.out
                g.out=replace(g,live,r,wire)
                new=snap(g)
                if len(new[0])<len(live) and new[4]<=max(depth+1,12):
                    snapshot=new
                    g.hist['changed']+=1
                    g.hist['generated']+=int(length>1)
                    g.hist['learned_gate_delta' if length>1 else 'local_gate_delta']+=len(live)-len(new[0])
                else:g.out=prev
                break
        result=g.prune()
        g.hist.update(dict(initial=start,final=result.score()[0]))
        return result,dict(**g.hist,cpu=round(time.process_time()-t,4))
    finally:g.close()

if __name__=='__main__':
    from study import *
    p=parser()
    p.add_argument('--limit',type=int,default=120)
    p.add_argument('--post',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    model=load_model(a.model) if a.model!='none' else None
    for top in a.tops:
        mod=json.loads((a.dev/(top+'.json')).read_text())['modules'][top]
        net=Datapath(mod,Plan(),model,beam=a.beam)
        base=net.run()
        for k in a.abc:
            h=abc(base,k) if a.post else base
            n,r=resub(h,model,beam=a.beam,limit=a.limit)
            h=n if a.post else abc(n,k)
            code=h.verilog(top,net.ports)
            path=a.out/f'{top}_{k}.v'
            path.write_text(code)
            path.with_suffix('.json').write_text(json.dumps(r))
            print(path.name,r,h.score(),flush=True)
