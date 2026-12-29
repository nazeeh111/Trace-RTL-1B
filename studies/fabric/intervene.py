"""Map controlled pairs, reversals and single instructions from the same root.

All labels come from the training fold. Programs for mapping are chosen
without seeing any cell costs. Preserve impossible reverse paths and
failed implementation outcomes. The offline full table is a teacher only.
"""
from atlas_pairs import (Task,Relation,static,Counter,sha,raw,style,library,cpu,np,require,
                Path,db_open,zlib,time,resource,json,argparse,random,composition,position,path,
                N,base64,cases,recover,code as procedure)
from mesh import fetch,outcome,reference,stamp,generate


def code():return sha(Path(__file__).read_bytes()+procedure().encode())


def reader(book,source):
    d=db_open(source)
    cfg=json.loads(d.execute('select config from header').fetchone()[0])
    r=cases(book,cfg['source'])
    require(cfg['engine']==procedure() and cfg['book']==sha(raw(r)),'wrong parent file')
    return d,r,cfg


def proposals(q):
    body=base64.b64decode(q['cost'],validate=True)
    require(len(body)==1+N+N*N and sha(body)==q['seal'],'wrong teacher')
    values=np.frombuffer(body,np.uint8)
    candidates={path(int(j)):v[0] for j,v in q['detailed'].items() if int(j)>N}
    if not candidates:return [],values
    best=min(candidates,key=lambda p:candidates[p])
    p=values[1:N+1]
    def bad(k):
        u,v=k
        return max(p[u],p[v])<255 and min(p[u],p[v])>values[0] and values[position(k[::-1])]<255
    rng=random.Random('intervention.1/'+q['parent'])
    edges=list(candidates)
    rng.shuffle(edges)
    bestprice=min(edges,key=lambda pair:values[position(pair)])
    trap=min((k for k in edges if bad(k)),key=lambda k:candidates[k],default=edges[0])
    return list(dict.fromkeys((best,bestprice,trap))),values


def collect(r,lib,src,q):
    values=recover(r,src)
    task=Task(Relation(values,style(r,src)),lib)
    w=r['width']
    selected,price=proposals(q)
    p,b=static(task.rel,lib)
    cat,_=generate(task,w,'catalogue',None,None)
    refs={'static':(None,b,p),'catalogue':cat[0][:3]}
    paths=list(dict.fromkeys([()]+[k for l in selected for k in (l,l[::-1],l[:1],l[1:])]))
    y,_=task.run(paths)
    require([position(v) for v in paths]==list(dict.fromkeys(position(k) for k in paths)),'paths')
    for j,(k,row) in enumerate(zip(paths,y,strict=True)):
        charge=int(row[0])
        require(int(price[position(k)])==(255 if charge<0 else charge),'inconsistent table')
        refs[str(j)]=(k,task.lower(k,row) if charge>=0 else None,charge)
    plans={}
    graphs={}
    for tag,(prefix,b,cost) in refs.items():
        a=plans[tag]=dict(path=prefix,price=cost)
        if b is None:continue
        g=b.graph(w,'bk')
        h=sha(g.binary())
        graphs[h]=g
        a.update(graph=h,gates=g.score(),proxy=composition(b,w),words=sha(raw([b.cols,b.witness])))
    return dict(selected=selected,candidates=plans),graphs,values


def trial(r,q,lib,source):
    t=cpu()
    wall=time.monotonic()
    p,pool,values=collect(r,lib,source,q)
    prep=cpu()-t
    u,y=reference(values,r['width'])
    for g in pool.values():require(u.load(g)==y,'formal cross-check')
    proof=cpu()-t-prep
    measured=outcome(pool)
    return dict(parent=r['digest'],source=q['seal'],payload=p,proof=proof,prepare=prep,
                bdd=len(u.nodes),stamp=sha(raw(p)),metrics=measured,cpu=cpu()-t,wall=time.monotonic()-wall)


def describe(t,z):
    m=t['metrics']
    acts=t['payload']['candidates']
    def area(a):
        h=a.get('graph')
        return m[h]['area'] if h and m[h].get('slack',-1)>=0 else None
    z.update(n=1,panels=len(t['payload']['selected']),mapped=len(m),proof=t['proof'],cpu=t['cpu'],
         failures=sum('area' not in v for v in m.values()),late=sum(v.get('slack',0)<0 for v in m.values()))
    by_key={tuple(a['path']):area(a) for k,a in acts.items() if k.isdigit()}
    base=by_key[()]
    classic=area(acts['static'])
    cat=area(acts['catalogue'])
    best=[c for k,c in by_key.items() if len(k)==2 and c]
    if best and classic and cat:
        ref=min(classic,cat)
        z.update(eligible=1,win=min(best)<ref,mean=100*(1-min(best)/ref),save=100*max(0,1-min(best)/ref))
    trap=False
    for pair in t['payload']['selected']:
        k=tuple(pair)
        y=by_key.get(k)
        first=by_key.get(k[:1])
        last=by_key.get(k[1:])
        swap=by_key.get(k[::-1])
        if not all((base,y,first,last,swap,classic,cat)):continue
        z['complete']+=1
        if min(first,last)>base and y<min(base,swap):
            z['reversal']+=1
            trap|=y<min(classic,cat)
    z['strong']+=int(trap)


def run(a):
    source,book,cfg=reader(a.parents,a.source)
    lib=library()
    db=db_open(a.out,dict(engine=code(),technology=stamp(),teacher=cfg))
    z=Counter()
    for j in range(a.start,a.end,a.stride):
        r=book['parts']['train'][j]
        key=r['digest'],'train',j
        q=fetch(source,key)
        if not q:break
        require(q['parent']==key[0] and style(r,cfg['source'])==q['style'],'task mismatch')
        v=fetch(db,key)
        if not v:
            v=trial(r,q,lib,cfg['source'])
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['source']==q['seal'] and v['stamp']==sha(raw(v['payload'])),'case mismatch')
        describe(v,z)
        if z['n']<=3 or z['n']%32==0:print(j,{k:round(v,4) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('parents','source','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=1024,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
