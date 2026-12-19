"""Prune and resynthesize live CPU cones. All edits need SAT and graph-level verification."""
import math,time,resource
from dataclasses import dataclass
from logic import *
from build import decode,load_model,Task,State,complete,key

def attach(g,node,values):
    op,args=g.nodes[node]
    return g.make(op,*[pos(values,j) for j in args])

def region(g,r,users,scope=6):
    internal={r}
    edges={abs(x) for x in g.nodes[r][1]}
    while len(internal)<scope:
        pool=[]
        for h in edges:
            if h not in g.nodes or not all(v in internal for v in users[h]):continue
            add={abs(x) for x in g.nodes[h][1]}-internal
            if len(add|edges)>10:continue
            score=(g.level[h]+(len(add&edges)*3),-len(add),h)
            pool.append(score)
        if not pool:break
        h=max(pool)[-1]
        internal.add(h)
        edges.update(abs(x) for x in g.nodes[h][1])
        edges.difference_update(internal)
    return internal,edges

def saving(g,refs,r,candidate):
    # Exact reference-accounted delta for this single replacement on the original graph.
    delta={r:-refs[r]}
    def walk(t,sgn):
        if t not in g.nodes:return 0
        k,inputs=g.nodes[t]
        cost=UNITS[k]
        for x in inputs:
            j=abs(x)
            if j not in g.nodes:continue
            prev=refs[j]+delta.get(j,0)
            delta[j]=delta.get(j,0)+sgn
            if prev==(1 if sgn<0 else 0):cost+=walk(j,sgn)
        return cost
    old=walk(r,-1)
    j=abs(candidate)
    new=walk(j,1) if refs[j]+delta.get(j,0)==0 else 0
    return old-new

@dataclass(frozen=True)
class Edit:
    root:int
    heads:tuple  # (parent,child) chain from root to observed subexpression
    inputs:tuple
    gates:tuple
    output:int
    inv:int
    def build(self,src,dst,values):
        def get(x):
            return x if values is None else pos(values,x)
        vals=list(map(get,self.inputs))
        for i,j,k in self.gates:
            a,b=vals[i],vals[j]
            val=dst.make('xor',a,b) if k==4 else dst.make('and',-a if k&1 else a,-b if k&2 else b)
            vals.append(val)
        y=(1 if self.output<0 else vals[self.output])*(-1 if self.inv else 1)
        for parent,child in reversed(self.heads):
            tag,args=src.nodes[parent]
            y=dst.make(tag,*[(y if x>0 else -y) if abs(x)==child else get(x) for x in args])
        return y

def rebuild(g,edits):
    n=Logic(g.top,g.ports)
    out={j:j for j in range(1,g.first)}
    for v in sorted(g.live(),key=lambda x:(g.level[x],x)):
        out[v]=edits[v].build(g,n,out) if v in edits else attach_to(g,v,n,out)
    n.targets=[pos(out,j) for j in g.targets]
    return n.rewrite({})

def attach_to(g,v,n,table):
    tag,xs=g.nodes[v]
    return n.make(tag,*[pos(table,j) for j in xs])

def guarded(g,root,signals,mask,depth,users):
    # Formal proof always checks the *entire* parent including the guard.
    work=[(root,mask,())]
    while work:
        t,m,path=work.pop()
        yield t,m,path
        if not depth or len(path)>=depth:continue
        k,xs=g.nodes[t]
        for i,x in enumerate(xs):
            child=abs(x)
            if child not in g.nodes or len(users[child])!=1:continue
            if k=='and':cond=lit(signals,xs[1-i],mask)
            elif k=='mux' and i<2:cond=lit(signals,xs[2] if i else -xs[2],mask)
            else:continue
            d=cond&m
            if d!=m and d:work.append((child,d,path+((t,child),)))

def heuristic_candidates(g,t,leaves,users,refs,vals,target,m,extra=4):
    base=set(leaves)
    near=set()
    for u in base:
        if u in g.nodes:near.update(abs(j) for j in g.nodes[u][1])
        for v in users[u][:16]:
            if v:near.update(abs(j) for j in g.nodes[v][1]);near.add(v)
    def score(j):
        d=((vals[j]^target)&m).bit_count()
        corr=abs(2*d-m.bit_count())
        return (int(not(g.support[j]&~g.support[t])),corr,refs[j],-g.level[j],-j)
    pool=[j for j in sorted(near-base-{1}) if g.level[j]<g.level[t] and refs[j] and g.support[t]&g.support[j]]
    pool=sorted(pool,key=score,reverse=True)
    chosen=[];seen={0}
    for j in sorted(base)+pool:
        function=key(vals[j]&m,m)
        if function not in seen:
            chosen.append(j)
            seen.add(function)
        if len(chosen)>=min(10,len(leaves)+extra):break
    return tuple(chosen)

def one_pass(g,model=None,beam=3,seed=233,limit=280,depth=2,retries=2,scope=6,observe=192,fast=False):
    t0=time.process_time()
    original=g.live()
    refs=Counter(map(abs,g.targets))
    users=defaultdict(list)
    for x in g.targets:users[abs(x)].append(0)
    for t in original:
        for j in g.nodes[t][1]:refs[abs(j)]+=1;users[abs(j)].append(t)
    oracle=Oracle(g)
    cols,n,extra=patterns(g,oracle,seed=seed,extra=observe)
    mask=(1<<n)-1
    signals=simulate(g,cols,mask)
    attempts=Counter()
    success=Counter()
    gain=Counter()
    best={}
    witnesses={}
    wrong=Counter()
    tried=set()
    def proposal(tag,edit):
        if edit in tried:return False
        tried.add(edit)
        root=edit.root
        y=edit.build(g,g,None)
        if abs(y)==root:return False
        price=saving(g,refs,root,y)
        if price<=best.get(root,(0,))[0]:return False
        if g.level[abs(y)]>g.level[root]+2:return False
        attempts[tag]+=1
        probe=oracle.equivalent(root,y)
        if probe is False:
            best[root]=(price,edit,tag)
            success[tag]+=1
            return True
        if probe:
            witnesses[probe]=True
            wrong[tag]+=1
        return False

    equal=defaultdict(list)
    for j in sorted([1,*range(2,g.first),*original],key=lambda v:(g.level[v],v)):
        val=signals[j]
        same=key(val,mask)
        slots=equal[same]
        if j in g.nodes:
            for p in slots[:2]:
                if g.level[p]<g.level[j] and proposal('merge',Edit(j,(),(p,),(),0,int(signals[p]!=val))):break
        if len(slots)<4:slots.append(j)

    queue=[]
    for root in original:
        if root in best or g.level[root]<2:continue
        for t,care,path in guarded(g,root,signals,mask,depth,users):
            internal,bound=region(g,t,users,scope)
            area=sum(UNITS[g.nodes[h][0]] for h in internal)
            new=heuristic_candidates(g,t,bound,users,refs,signals,signals[t],care)
            xs=tuple(signals[j]&care for j in new)
            y=signals[t]&care
            budget=min(6,(area-1)//10)
            if not budget and not path:continue
            task=Task(xs,y,care,max(1,budget))
            easy=complete(State(0,xs,(),0),task)
            if easy:
                edit=Edit(root,path,new,*easy)
                ok=proposal('direct' if not path else 'guard',edit)
                if ok or not fast:continue
            if model is not None and budget>=2 and 2<=len(new)<=10:
                queue.append(((int(bool(path)),len(internal)-len(bound),area,-g.level[t]),root,t,path,new,care,budget))
    queue.sort(reverse=True)
    queue=queue[:limit]
    rounds=[];calls=0
    for step in range(retries+1):
        items=[];specs=[]
        for pri,r,t,path,keys,m,budget in queue:
            if r in best:continue
            items.append((pri,r,t,path,keys,m,budget))
            specs.append(Task(tuple(signals[k]&m for k in keys),signals[t]&m,m,budget))
        if not items:break
        sols,expanded=decode(specs,model,beam=beam,seed=seed+step)
        calls+=expanded
        bad=[]
        before=len(witnesses)
        for item,sol in zip(items,sols):
            pri,r,t,path,keys,_,budget=item
            if sol is None:continue
            edit=Edit(r,path,keys,*sol)
            old=wrong['decode']
            proposal('decode',edit)
            if wrong['decode']>old:bad.append(item)
        rounds.append([len(items),sum(z is not None for z in sols),len(bad)])
        if not bad or step==retries:break
        # Add formal witnesses to the observation matrix. Preserve previous care bits.
        more=list(witnesses)[before:]
        if not more:break
        for w in more:
            for i,j in enumerate(w):cols[i]|=j<<n
            n+=1
        if n>8192:break
        mask=(1<<n)-1
        signals=simulate(g,cols,mask)
        queue=[]
        for pri,r,t,path,keys,m,budget in bad:
            cm=next(c for x,c,p in guarded(g,r,signals,mask,depth,users) if x==t and p==path)
            queue.append((pri,r,t,path,keys,cm,budget))
    oracle.close()
    # Drop edits that are themselves dominated by rewrites of their only users.
    ngraph=rebuild(g,{i:e for i,(_,e,_) in best.items()})
    for p,e,k in best.values():gain[k]+=p
    report=dict(area_before=g.cost(),area_after=ngraph.cost(),nodes_before=len(original),nodes_after=len(ngraph.live()),
                sat_calls=oracle.queries,unknown=oracle.unknown,patterns=n,initial_witnesses=extra,failed=dict(wrong),
                attempted=dict(attempts),proved=dict(success),individual_gain=dict(gain),
                cpu=round(time.process_time()-t0,4),rounds=rounds,expanded=calls)
    return ngraph,report
