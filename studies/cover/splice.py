"""Exchange implementations at proved literals, then synthesize a joint cell graph.

SAT timeout leaves literals separate. Acyclicity removes only alternatives
that run backwards *within* a strongly connected component. Outside these
components even a late-discovered supplier can feed an earlier result.
"""
from actions import (FORGE,Network,Move,Graph,check,cpu,sys,collections,np,Path,
                     itertools,json,zlib,sqlite3,math)
from cost import Schedule
sys.path.insert(0,str(FORGE/'choice'))
from unify import Arena

def components(adj):
    """Iterative two-pass SCC, returning label and reverse dependency order."""
    seq=[];seen=set()
    back=collections.defaultdict(list)
    for i,subitems in adj.items():
        for v in subitems:back[v].append(i)
    for root in adj:
        if root in seen:continue
        todo=[root]
        while todo:
            i=todo.pop()
            if i<0:seq.append(-i);continue
            if i in seen:continue
            seen.add(i);todo.append(-i)
            todo.extend(adj[i])
    ids={};blocks=[]
    for root in reversed(seq):
        if root in ids:continue
        todo=[root];part=[]
        while todo:
            i=todo.pop()
            if i in ids:continue
            ids[i]=len(blocks);part.append(i);todo.extend(back[i])
        blocks.append(sorted(part))
    return ids,blocks[::-1]

def join(networks,cap=65000):
    check(len(networks)>0,'empty splice')
    n=len(networks[0].input)
    pool=Arena(n,limit=cap)
    moves=collections.defaultdict(dict)
    first={}
    seeds=[{} for _ in networks]
    try:
        for trial,a in enumerate(networks):
            check(len(a.input)==n and len(a.roots)==len(networks[0].roots),'different dimensions')
            pool.insert(a.g,'source-'+str(trial))
            table=pool.models[-1]
            def translate(pin):return table[pin>>1]^(pin&1)
            for i in range(n+1,a.n):
                lit=table[i]
                v=lit>>1
                if v<=n:continue
                for j,m in enumerate(a.choices[i]):
                    pins=tuple(translate(p) for p in m.pins)
                    if any(p>>1==v for p in pins):continue
                    translated=Move(m.gate,m.phase^(lit&1),pins,m.area)
                    moves[v][translated]=moves[v].get(translated,0)|(1<<trial)
                    if j==a.seed[i]:
                        first.setdefault(v,translated)
                        seeds[trial].setdefault(v,translated)
        report=pool.report()
        outputs=pool.out
    finally:pool.close()
    adj={v:sorted({p>>1 for m in group for p in m.pins if p>>1>n}) for v,group in sorted(moves.items())}
    check(all(u in adj for inputs in adj.values() for u in inputs),'missing implementation')
    labels,order=components(adj)
    table={i:i for i in range(n+1)}
    for group in order:
        for i in group:table[i]=len(table)
    def translate(pin):return 2*table[pin>>1]+(pin&1)
    b=Network.__new__(Network)
    b.input=networks[0].input;b.output=networks[0].output
    b.roots=tuple(translate(x) for x in outputs)
    b.source=networks[0].source
    b.n=len(table)
    b.choices=[[]]+[[Move('input',0,(),0)] for i in range(n)]
    b.origin=[[]]+[[0] for i in range(n)]
    b.seed=[0]*(n+1)
    b.anchors=[[0]*(n+1) for _ in networks]
    removed=0
    for group in order:
        for i in group:
            candidates={}
            for m,bits in moves[i].items():
                p=tuple(translate(x) for x in m.pins)
                if any(x>>1>=table[i] for x in p):
                    check(all(x>>1<table[i] or labels[y>>1]==labels[i] for x,y in zip(p,m.pins)),'bad SCC')
                    removed+=1
                    continue
                mm=Move(m.gate,m.phase,p,m.area)
                candidates[mm]=bits,m==first.get(i)
            check(candidates,'cyclic-only class')
            opts=sorted(candidates,key=lambda m:(m.area,m.gate,m.phase,m.pins))
            b.choices.append(opts)
            b.origin.append([candidates[m][0] for m in opts])
            b.seed.append(next((k for k,m in enumerate(opts) if candidates[m][1]),0))
            for trial,source in enumerate(seeds):
                active=source.get(i)
                idx=b.seed[-1]
                if active:
                    converted=active._replace(pins=tuple(translate(x) for x in active.pins))
                    idx=opts.index(converted) if converted in candidates else idx
                b.anchors[trial].append(idx)
    b.count=sum(map(len,b.choices))
    report.update(components=len(order),cyclic=sum(len(q)>1 for q in order),
                  max_cycle=max([0]+list(map(len,order))),lost=removed,moves=b.count)
    return b,report

def dependence(a,plan):
    v,refs=a.walk(plan)
    usage=collections.Counter()
    for i in range(1,a.n):
        if refs[2*i] or refs[2*i+1]:
            m=a.choices[i][plan[i]]
            if m.gate!='input':
                usage[a.origin[i][plan[i]]]+=1
    common=-1
    for tag in usage:common&=tag
    return v,dict(usage),not common

def source_sets(db,fold='train',stop=1200,limit=3,seen=None):
    with sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True) as conn:
        for seed,root,record in conn.execute('select seed,root,record from cases where split=? and seed<? order by seed',(fold,stop)):
            raw=json.loads(zlib.decompress(record))
            if seen is not None and seed not in seen:continue
            use=raw['scores'][:limit]
            if len(use)<2 or use[0]['v']!=0:continue
            check(all(r['v']==0 or r['proof']=='sat' for r in use),'unverified peer')
            yield seed,raw['kind'],use

if __name__=='__main__':
    from check import table
    t=cpu()
    for seed,kind,use in itertools.islice(source_sets(sys.argv[1]),int(sys.argv[2])):
        standalone=[Network(r['post']) for r in use]
        merged,report=join(standalone)
        s=Schedule(merged)
        plan,data=s.teacher(seed,walks=8)
        area,usage,mix=dependence(merged,plan)
        reference=min(a.source for a in standalone)
        independent=min(Schedule(a).teacher(seed,walks=8)[1]['teacher'] for a in standalone)
        if len(merged.input)<=14:
            check(table(use[0]['post'])==table(merged.walk(plan,True)[2]),'bad hybrid')
        print(seed,kind,merged.n,report['cyclic'],report['lost'],reference,independent,data['descend'],area,mix,round(cpu()-t,3),flush=True)
