"""Minimum-cost acyclic subgraphs by merging identical pending demands.

States identify the truth functions yet to be built. When processing
a function, all potential consumers are already fixed. This prices each
selected production once even if several outputs require it. Retain the
three cheapest witnesses per state. An optional beam limits live states
and invalidates any claim of exact optimality on truncated instances.
"""
from latent_nodes import (Path,sys,sha,raw,require,Graph,eval_all,axes,random,product,Counter,
      defaultdict,time,resource,json,argparse,ROOT,HERE,code as grammar,Catalog)
from heapq import nsmallest


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def depth(pool,xor_cost):
    costs={n:0 for n in pool.terminals}
    record={}
    for _ in range(len(pool.nodes)):
        changed=0
        for h,options in pool.operators.items():
            for t in options:
                a,b,k=t
                l=pool.same(a)
                r=pool.same(b)
                if l not in costs or r not in costs:continue
                bill=costs[l]+costs[r]+(xor_cost if k else 10)
                if h in costs and bill>=costs[h]:continue
                costs[h]=bill
                record[h]=t
                changed+=1
        if not changed:break
    require(len(costs)==len(pool.nodes),'no acyclic cover')
    return record,costs


def language(pool,initial,costs,keep,acyclic=True):
    reached=set(pool.goals)
    stack=list(pool.goals)
    menu={}
    def rank(h,v):
        a,b,k=v
        source=pool.operators[h][v]
        return (v!=initial[h],source=='closure',costs[pool.same(a)]+costs[pool.same(b)],k,v)
    def admitted(h,v):
        return all((costs[pool.same(w)],pool.same(w))<(costs[h],h) for w in v[:2])
    while stack:
        h=stack.pop()
        values=pool.operators[h]
        if acyclic:values=[v for v in values if admitted(h,v)]
        menu[h]=sorted(values,key=lambda v:rank(h,v))[:keep]
        require(initial[h] in menu[h],'missing finite cover')
        for a,b,k in menu[h]:
            for x in (pool.same(a),pool.same(b)):
                if x not in pool.terminals and x not in reached:
                    reached.add(x)
                    stack.append(x)
    return {t:menu[t] for t in sorted(menu)}


def compile_menu(pool,xor_cost,keep):
    initial,costs=depth(pool,xor_cost)
    menu=language(pool,initial,costs,keep)
    ordered=sorted(menu,key=lambda t:(costs[t],t))
    cols={t:1<<i for i,t in enumerate(ordered)}
    goals=sum(cols[t] for t in pool.goals)
    index={}
    rules=[]
    total=0
    for h in ordered:
        current=[]
        for v in menu[h]:
            a,b,k=v
            need=cols.get(pool.same(a),0)|cols.get(pool.same(b),0)
            value=xor_cost if k else 10
            require(need<cols[h],'noncausal')
            index[total]=(h,v)
            current.append((total,need,value))
            total+=1
        rules.append((cols[h],current))
    return goals,index,rules


def solve(pool,width=256,k=3,xor_cost=19,keep=9):
    start=time.process_time()
    goals,index,rules=compile_menu(pool,xor_cost,keep)
    table={goals:[(0,())]}
    work=lost=peak=0
    for bit,actions in reversed(rules):
        group={}
        for state,paths in table.items():
            if not state&bit:
                group.setdefault(state,[]).extend(paths)
            else:
                rest=state^bit
                for edge,need,fee in actions:
                    fresh=group.setdefault(rest|need,[])
                    for cost,previous in paths:
                        fresh.append((cost+fee,previous+(edge,)))
                    work+=len(paths)
        peak=max(peak,len(group))
        new={s:sorted(z)[:k] for s,z in group.items()}
        if len(new)>width:
            # Each unsupplied value incurs at least one primitive cost.
            score=lambda s:(new[s][0][0]+10*s.bit_count(),new[s][0],s)
            lost+=len(new)-width
            table={s:new[s] for s in nsmallest(width,new,key=score)}
        else:table=new
    require(list(table)==[0],'unfulfilled request')
    note=dict(variables=len(index),monotone=True,rows=len(rules),work=work,
              complete=lost==0,pruned=lost,peak=peak,beam=width,scope='ordered menu',
              cpu=time.process_time()-start)
    for rank,(cost,packet) in enumerate(table[0],1):
        selection=[index[j] for j in packet]
        g,used=pool.emit(dict(selection))
        require(sorted(used.items())==sorted(selection) and
            sum(xor_cost if v[-1] else 10 for v in used.values())==cost,'incorrect accounting')
        yield g,used,dict(note,cost=cost,rank=rank,optimal=lost==0 and cost==table[0][0][0])


def plans(pool,limit=3):
    seen=set()
    for g,m,stats in solve(pool,k=limit):
        k=sha(g.binary())
        if k in seen:continue
        seen.add(k)
        src=Counter(pool.operators[h][v] for h,v in m.items())
        all_=Counter(t for h,v in m.items() for t in pool.origin[h,v])
        signature=sha(raw(sorted(m.items())))
        yield g,dict(program=signature,selected=dict(src),provenance=dict(all_),
                     candidate=k,graph=g.score(),price=stats)


def synthetic(seed,n=5):
    r=random.Random(201749+seed)
    g=Graph(n)
    pins=list(range(2,2*n+1,2))
    for k in range(14):
        a,b=r.sample(pins,2)
        h=[g.AND,g.OR,g.XOR,g.MUX][k%4]
        if k%4==3:x=h(a,b,r.choice(pins))
        else:x=h(a^r.randrange(2),b^r.randrange(2))
        if x>=2 and x>>1>n:pins.append(x)
    a,b=pins[-2:]
    g.out=[a,b,g.AND(a,b),g.OR(a,b),g.XOR(a,b)]
    return g.prune()


def tests():
    z=Counter()
    t=time.process_time()
    for j in range(144):
        g=synthetic(j,4+j%5)
        pool=Catalog(g)
        pool.strengthen()
        pool.close()
        for graph,record in plans(pool):
            require(eval_all(graph)==eval_all(g),'bad emission')
            z.update(outputs=1,exact=int(record['price']['complete']),minimum=int(record['price']['optimal']),work=record['price']['work'],
                     variables=record['price']['variables'],before=g.score()[0],after=graph.score()[0])
        if (j+1)%12==0:print(j+1,dict(z),round(time.process_time()-t,3),flush=True)
    require(z['outputs']>=144 and z['exact']>0,'no exact programs')


if __name__=='__main__':tests()
