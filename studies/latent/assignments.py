"""Collect outcomes of complete and partial code assignments.

Build alternatives before mapping. Interventions alter either the chosen
alphabet, the supports of its two basis expressions or the assignment of
instructions within them. The last change leaves local capability cost
unchanged but can change global control minimization and the entire mapper.
"""
from codebook import (Alphabet,library,arm,static,sha,raw,require,cpu,time,resource,random,
       Counter,reference,read,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,argparse,
       costs,low,apply,variable,lru_cache,C,composition,semantic,Relation,restore,Path,shared,
       code as semantics)


def code():return sha(Path(__file__).read_bytes()+semantics().encode())


@lru_cache(60000)
def possible(p,v,z,t,m,n):
    # Map the allowable choices for the two programs back to output rows.
    keys=[]
    image=[]
    for i in range(16):
        if not m>>i&1:continue
        for j in range(16):
            if not n>>j&1:continue
            u=apply(j,*((10,12),(10,i),(12,i))[t])
            x,y,w=[apply(f,i,u) for f in (p,v,z)]
            a=[1<<((x>>k&1)+2*(y>>k&1)+4*(w>>k&1)) for k in range(4)]
            keys.append(i+16*j)
            image.append(a)
    return np.array(keys,np.int32),np.array(image,np.uint16)


def choices(net,design):
    b,t,i,k,_=map(int,design)
    idx,rows=possible(*map(int,net.lex[b]),t,int(net.bank[i]),int(net.bank[k]))
    ok=((rows[None,None,:,:]&net.masks[:,:,None,:])!=0).all(-1)
    demands=(idx[None]+np.arange(2)[:,None]*256).flatten()
    legal=[np.sort(demands[valid.flatten()]) for valid in ok]
    require(all(len(v) for v in legal),'empty assignment')
    return legal


def rank(table,legal,strategy,rng):
    # These alternatives retain the capability masks, not necessarily
    # the same inferred subexpressions when fewer terminals are used.
    if strategy=='reverse':return [int(v[-1]) for v in legal]
    if strategy=='sample':return [int(rng.choice(v)) for v in legal]
    if strategy in ('flip','one'):
        arr=list(map(int,table))
        ids=[j for j,x in enumerate(legal) if len(x)>1]
        rng.shuffle(ids)
        for j in ids[:1 if strategy=='one' else max(1,len(ids)//2)]:
            arr[j]=int(rng.choice([x for x in legal[j] if x!=arr[j]]))
        return arr
    if strategy=='few':
        # First try to avoid adding new tables to either demand mask.
        seen=[set(),set()]
        out=[0]*len(legal)
        for j in sorted(range(len(legal)),key=lambda i:len(legal[i])):
            def penalty(k):
                return int((k&15) not in seen[0])+int((k>>4&15) not in seen[1])
            v=int(min(legal[j],key=penalty))
            out[j]=v
            seen[0].add(v&15)
            seen[1].add(v>>4&15)
        return out
    raise ValueError(strategy)


def alternatives(net,w,rng,keep,limit,changes):
    bills,designs,tables=net.solve(keep)
    result=[]
    polys=set()
    # Cover several low-cost designs as well as an unpriced tail.
    order=bills.argsort(kind='stable')
    if len(order)==0:return []
    lead=list(order[:min(limit*3,len(order))])
    tail=list(order[len(lead):])
    rng.shuffle(tail)
    for i in lead+tail[:limit]:
        plan=designs[i].tolist()
        witness=tables[i].tolist()
        block=net.lower(plan,witness)
        if block in polys:continue
        polys.add(block)
        q=dict(design=plan,table=witness,price=int(bills[i]),cost=shared(block.cols),
               origin='canonical',score=composition(block,w))
        result.append((block,q))
        if len(result)==limit:break
    keys=[0,min(range(len(result)),key=lambda i:result[i][1]['score'])]
    rest=list(range(len(result)))
    rng.shuffle(rest)
    methods=['few','one','sample','flip','reverse']
    rng.shuffle(methods)
    counter=0
    for i in dict.fromkeys(keys+rest):
        parent=result[i][1]
        design=parent['design']
        legal=choices(net,design)
        require(all(u in v for u,v in zip(parent['table'],legal,strict=True)),'invalid interpreter')
        success=0
        for method in methods:
            table=rank(parent['table'],legal,method,rng)
            if table==parent['table']:continue
            b=net.lower(design,table)
            if b in polys:continue
            polys.add(b)
            result.append((b,dict(design=design,table=table,price=parent['price'],cost=shared(b.cols),
                origin=method,source=i,score=composition(b,w))))
            counter+=1
            success+=1
            if counter>=changes:return result
            if success==2:break
    return result


def collect(r,lib,a):
    words=restore(r)
    s=arm(r)
    rel=Relation(words,s)
    model=Alphabet(rel,lib)
    w=r['width']
    rng=random.Random('learned-alphabet.1/'+r['digest'])
    choices=alternatives(model,w,rng,a.keep,a.limit,a.changes)
    price,base=static(rel,lib)
    cat,_=generate(Task(rel,lib),w,'catalogue',None,None)
    refs={'static':(base,dict(price=price)),'catalogue':(cat[0][1],dict(path=cat[0][0]))}
    variants={}
    graphs={}
    def add(label,b,q):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        graphs[h]=g
        q.update(graph=h,whole=g.score(),seal=sha(raw([b.cols,b.initial,b.terminal,b.gate,b.enable])))
        variants[label]=q
    for k,(b,q) in refs.items():add(k,b,q)
    order=sorted(range(len(choices)),key=lambda i:choices[i][1]['score'])
    chosen=[]
    if order:
        varied=[i for i,z in enumerate(choices) if z[1]['origin']!='canonical']
        fixed=[i for i,z in enumerate(choices) if z[1]['origin']=='canonical']
        rng.shuffle(fixed)
        rng.shuffle(varied)
        chosen=list(dict.fromkeys([0,order[0]]+varied+fixed+order))
        anchors=[i for i in chosen if i in varied][:max(1,(a.maps-2)//2)]
        chosen=list(dict.fromkeys([0,order[0]]+
                    [k for i in anchors for k in (choices[i][1]['source'],i)]+chosen))
        for i in chosen[:a.maps]:add(str(i),*choices[i])
    meta=dict(style=s,options=[z[1] for z in choices],mapped=variants)
    return meta,graphs,words


def sample(r,lib,a):
    t=cpu()
    wall=time.monotonic()
    meta,pool,words=collect(r,lib,a)
    building=cpu()-t
    u,y=reference(words,r['width'])
    for g in pool.values():require(u.load(g)==y,'complete synthetic equivalence')
    proof=cpu()-t-building
    mapped=outcome(pool) if a.maps else {}
    return dict(parent=r['digest'],meta=meta,seal=sha(raw(meta)),metrics=mapped,proof=proof,
              prep=building,cpu=cpu()-t,wall=time.monotonic()-wall,nodes=len(u.nodes))


def summarize(v,z):
    z.update(n=1,graphs=len(v['metrics']),failed=sum('area' not in t for t in v['metrics'].values()),
        late=sum(t.get('slack',0)<0 for t in v['metrics'].values()),
        cpu=v['cpu'],prep=v['prep'],proof=v['proof'])
    m=v['meta']
    entries=m['mapped']
    z['programs']+=len(m['options'])
    eligible={k:v['metrics'][r['graph']]['area'] for k,r in entries.items()
             if v['metrics'].get(r['graph'],{}).get('slack',-1)>=0}
    if not ('static' in eligible and 'catalogue' in eligible):return
    basis=min(eligible['static'],eligible['catalogue'])
    z['eligible']+=1
    def record(label,area):
        z[label+'.win']+=int(area is not None and area<basis)
        z[label+'.gain']+=100*(1-area/basis) if area else 0.
    record('first',eligible.get('0'))
    if not m['options']:return
    least=min(range(len(m['options'])),key=lambda j:m['options'][j]['score'])
    record('proxy',eligible.get(str(least)))
    picks={k:y for k,y in eligible.items() if k.isdigit()}
    fixed=[y for k,y in picks.items() if entries[k]['origin']=='canonical']
    record('fixed',min(fixed,default=None))
    record('oracle',min(picks.values(),default=None))
    for k,cost in picks.items():
        if 'source' not in entries[k]:continue
        h=picks.get(str(entries[k]['source']))
        if not h:continue
        z.update(pairs=1,distinct=cost!=h,differ=100*abs(cost/h-1),improve=cost<h)


def run(a):
    lib=library()
    book=read(a.parents)
    require(0<a.maps<=a.limit+a.changes and 0<a.changes and a.limit>=2,'trial budget')
    cfg=dict(engine=code(),technology=stamp(),file=sha(raw(book)),keep=a.keep,limit=a.limit,
             changes=a.changes,maps=a.maps)
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=sample(r,lib,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['seal']==sha(raw(v['meta'])) and v['parent']==key[0],'case integrity')
        summarize(v,z)
        if z['n']<=3 or z['n']%16==0:print(i,{k:round(v,4) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','out'):p.add_argument(k,type=Path)
    for k,x in dict(keep=4,limit=14,changes=6,maps=9,start=1472,end=2048,stride=1).items():
        p.add_argument('--'+k,type=int,default=x)
    run(p.parse_args())
