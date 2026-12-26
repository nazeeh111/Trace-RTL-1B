"""Offer observationally equivalent alternatives to a signed choice graph.

Two internal gates may change together. Materialize every externally
observed descendant of the pair and require a proof against the original
literal at that boundary before transferring its definition. New logic
can reuse signed predecessors from other implementations. Training and
prediction see no SAT solver state or measured cost at inference.
"""
from guidance import (check,sha,Path,Counter,file_sha,torch,np)
from coupling import (batch,restore,encode,code as score_revision)
from specification import Graph,Problem,signed
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import time


def code():
    return sha(Path(__file__).read_bytes()+score_revision().encode())


@dataclass
class Context:
    source:object
    cut:object
    outputs:tuple
    binding:object
    task:Problem

    def expression(self,answer):
        # Compute actual boundary expressions. Neither the two replacement
        # roots nor the unwritten internal nodes are observable by default.
        q=self.cut
        n=len(self.task.inputs)
        index={v>>1:2*j+2 for j,v in enumerate(q.divisors)}
        check(all(v%2==0 for v in q.divisors) and len(index)==len(q.divisors),'unexpected boundary')
        def translate(x):return index[x>>1]^(x&1)
        g=Graph(n)
        if answer is not None:
            values=answer.verify(self.task).emit(g,tuple(range(2,2*n+1,2)))
            index.update(zip(q.roots,values,strict=True))
            gates=q.tail-set(q.roots)
        else:gates=q.footprint
        for i in sorted(gates):
            x,y=self.source.gates[i]
            index[i]=g.AND(translate(x),translate(y))
        g.out=[index[v] for v in self.outputs]
        return g.prune()

    def signature(self,g):
        signals=[0,*self.task.inputs]
        mask=self.task.mask
        def read(v):return signals[v>>1]^(mask if v&1 else 0)
        for x,y in g.gates[g.n+1:]:signals.append(read(x)&read(y))
        return tuple(map(read,g.out))


@dataclass
class Program:
    g:Graph

    def emit(self,graph,columns):
        check(self.g.n==len(columns),'width')
        ids=[0,*columns]
        def lit(x):return ids[x>>1]^(x&1)
        for a,b in self.g.gates[self.g.n+1:]:
            ids.append(graph.AND(lit(a),lit(b)))
        return [lit(v) for v in self.g.out]


def context(module,view,q,table,uses,paid,borrow,stats):
    roots=tuple(sorted(i for i in q.tail if i in view.sinks or not view.used[i]<=q.tail))
    check(roots,'unobservable')
    labels=[table[v>>1]^(v&1) for v in q.divisors]
    values=list(q.problem.inputs)
    keep=q.problem.mask
    base=len(labels)
    novel=set()
    if borrow:
        exclude={table[j]>>1 for j in q.footprint}
        stop={table[j]>>1 for j in q.tail}
        known,keep=module.closure(uses,list(zip(labels,values,strict=True)),keep,stop)
        stats['inconsistent_rows']+=(q.problem.mask^keep).bit_count()
        seen={0,*(signed(v&keep,keep) for v in values)}
        choices=[]
        for u,truth in known.items():
            v=truth&keep
            if u in exclude or signed(v,keep) in seen:continue
            # Rank divisors by closeness on relevant assignments. A signal
            # already materialized on this path has lower incremental cost.
            dist=min(min(t,keep.bit_count()-t) for t in (((v^r)&keep).bit_count() for r in q.goal))
            choices.append((int(u not in paid),dist,-min(6,len(uses.get(u,()))),u,v))
        for _,_,_,u,v in sorted(choices):
            if len(labels)>=min(10,base+borrow):break
            if signed(v,keep) in seen:continue
            if u not in paid:novel.add(len(labels))
            seen.add(signed(v,keep))
            labels.append(2*u)
            values.append(v)
    task=Problem(tuple(v&keep for v in values),tuple(a&keep for a in q.problem.allowed),keep)
    check(task.valid(*(k&keep for k in q.goal)),'inconsistent task')
    pins=tuple(table[i] for i in roots)
    binding=module.Binding(pins,tuple(labels),base,q.cost,frozenset(novel))
    return Context(view.g,q,roots,binding,task)


def cost_model(spec):
    if spec in ('size','nominal','flow'):return spec,dict(critic=spec)
    net,info=restore(Path(spec))
    return net,dict(critic='learned',weights=file_sha(Path(spec)),precision=info['precision'])


@torch.inference_mode()
def estimate(circuits,model):
    if isinstance(model,str) and model in ('size','nominal'):
        return [g.score()[0] for g in circuits]
    # A constant or directly forwarded primary does not require logic.
    # Negated primaries stay in the cost graph to charge the inverter.
    keys=[]
    graphs={}
    for g in circuits:
        outputs=list(dict.fromkeys(v for v in g.out if v>=2 and (v&1 or v>>1>g.n)))
        if not outputs:keys.append(None);continue
        old=g.out
        try:
            g.out=outputs
            h=g.prune()
        finally:g.out=old
        token=h.binary()
        graphs[token]=h
        keys.append(token)
    costs={None:0.}
    items=list(graphs)
    for start in range(0,len(items),96):
        chunk=items[start:start+96]
        features=[encode(graphs[k]) for k in chunk]
        if model=='flow':
            scores=[v[-1][0] for v in features]
        else:
            raw=model(*batch(features))
            check(torch.isfinite(raw).all(),'non-finite critic')
            scores=raw[:,0].tolist()
        costs.update(zip(chunk,scores,strict=True))
    return [costs[k] for k in keys]


def expand(module,pool,src,table,model,*,sites,beam,limit,borrow,single=False,
           depth=3,critic='nominal',peers=8):
    check(len(table)==len(src.gates) and 0<=borrow<=4 and 1<=sites<=384 and
          1<=beam<=16 and 2<=limit<=10 and 1<=depth<=6 and 1<=peers<=16,'saturation bounds')
    view=module.Enumerate(src)
    start=time.process_time()
    stats=Counter()
    uses=module.dependencies(pool)
    paid={x>>1 for x in table}
    groups=defaultdict(list)
    for _,patches in view.proposals(sites*2,depth=depth):
        for q in patches[:peers]:
            item=context(module,view,q,table,uses,paid,borrow,stats)
            groups[item.task].append(item)
    def weight(p):
        items=groups[p]
        return max(e.cut.cost for e in items)*len(items)**.45*(1+.6*(not p.cartesian()))/len(p.inputs)**.4
    tasks=sorted(groups,key=weight,reverse=True)[:sites]
    requests=[(p,min(limit,max(e.cut.cost for e in groups[p])+1)) for p in tasks]
    answers,visits=module.solve(requests,model,beam=beam,limit=limit,extra=0)
    stats.update(tasks=len(tasks),expanded=sum(visits),solved=sum(map(bool,answers)))
    digest=hashlib.sha256()
    starting=len(pool.gates)
    created=set()
    batches=[]
    all_versions=[]
    for p,offers in zip(tasks,answers,strict=True):
        if not offers:continue
        for e in groups[p]:
            base=e.expression(None)
            goal=e.signature(base)
            versions=[]
            seen={base.binary()}
            for a in offers:
                if len(a.gates)>e.cut.cost+1:continue
                alt=e.expression(a)
                token=alt.binary()
                if token in seen:continue
                seen.add(token)
                check(e.signature(alt)==goal,'changed an observed output')
                versions.append((a,alt))
            if versions:
                batches.append((e,len(all_versions),versions))
                all_versions.extend([base,*[g for a,g in versions]])
    stats.update(offers=len(all_versions)-len(batches),windows=len(batches))
    begin=time.process_time()
    prices=estimate(all_versions,critic)
    stats.update(critic_cpu=time.process_time()-begin)
    for e,i,offers in batches:
        order=list(range(len(offers)))
        if critic!='nominal':order.sort(key=lambda j:prices[i+j+1])
        for j in order[:1 if single else 3]:
            a,g=offers[j]
            cover=e.cut
            bound=e.binding
            used={v for gate in a.gates for v in gate[:2]}|{v>>1 for v in a.roots}
            old=e.task.mask
            goal=tuple(x&old for x in cover.goal)
            x,y=a.run(e.task)
            mutual=not (e.task.valid(x,goal[1]) and e.task.valid(goal[0],y))
            ok,gates=module.install(pool,bound,Program(g),'observed')
            created.update(gates)
            stats.update(tried=1,aligned=int(ok),added=len(gates),new_choices=sum(v<starting for v,p in gates),
                         predicted=int(prices[i+j+1]<prices[i]),coupled=int(not e.task.cartesian()),
                         changed=int((x,y)!=goal),mutual=int(mutual),observables=len(e.outputs),
                         extended=int(bound.base<len(bound.labels)),reuse=int(any(bound.base<=v<len(bound.labels) for v in used)),
                         cross=int(bool(used&bound.novel)))
            digest.update(repr((bound.roots,bound.labels,a,ok,sorted(gates))).encode())
            if len(pool.witnesses)>=64:pool.enrich()
    pool.enrich()
    return dict(stats,vertices=len(pool.gates)-starting,digest=digest.hexdigest(),
                cpu=time.process_time()-start),created
