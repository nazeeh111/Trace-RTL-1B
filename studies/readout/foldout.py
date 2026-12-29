"""Price closed readout, prior-only and reference programs on equal layouts."""
from archive import (sha,raw,require,cpu,time,Program,space,PATHS,tables,Counter,gc,
       json,library,read,restore,stamp,code as discovery,composition,Task,Relation,
       contract,arm,static,generate,GATES,gate_seeds,db_open,fetch,resource,zlib,
       outcome,random,reference,argparse,np,Path,decode,run_card)


def code():return sha(Path(__file__).read_bytes()+discovery().encode())


def checked(book,path):
    db=db_open(path)
    cfg=json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['engine']==discovery() and cfg['data']==sha(raw(book)),'prior records changed')
    return db,cfg


def restore_cost(task,a):
    ids=task.eligible()
    require(a['encoding']==task.encoding and a['valid']==len(ids) and
           sha(ids.tobytes())==a['mask'],'different field')
    return ids,decode(a['raw'],len(ids))


def playbacks(a):
    # Charge the original plan even if it is later found to be a plateau.
    costs,_=tables()
    chosen={}
    best=None
    for j,r in enumerate(a['play']):
        x=r['id']
        raw_=decode(r['trace'],len(PATHS))
        require(raw_[0]>=0,'missing plain choice')
        ok=np.flatnonzero(raw_>=0)
        k=int(ok[raw_[ok].argmin()])
        p=int(raw_[k]+costs[x])
        if j==0:
            chosen['initial']=x,0,int(raw_[0])
            chosen['extend']=x,k,int(raw_[k])
        if best is None or p<best:
            chosen['settle']=x,k,int(raw_[k])
            chosen['entry']=x,0,int(raw_[0])
            best=p
    return chosen


def expand(task,triples):
    keys=list(dict.fromkeys(triples))
    ids=[x for x,j,fee in keys]
    paths=[PATHS[j] for x,j,fee in keys]
    rows,_,m=task.run(ids,paths)
    blocks={}
    for q,(x,j,fee) in zip(rows,keys,strict=True):
        require(fee==q[0],'replay price')
        b=task.lower(x,PATHS[j],q)
        blocks[(x,j,fee)]=b
    return blocks


def baselines(words,w,style,lib):
    rel=Relation(words,style)
    yield 'static',static(rel,lib)[1]
    opt,_=generate(Task(rel,lib),w,'catalogue',None,None)
    yield 'catalogue',opt[0][1]
    for k in (0,2):
        roots=gate_seeds(contract(words,style,k,lib),list(PATHS),w,5)
        if roots:yield 'flat'+str(k),min(roots,key=lambda t:t[1]['proxy'])[0]


def create(r,v,lib,tree):
    w=r['width']
    words=restore(r)
    require(v['parent']==r['digest'] and v['seal']==sha(raw(v['actions'])),'unmatched record')
    pool={}
    actions={}
    def add(k,b,extra):
        g=b.graph(w,tree)
        h=sha(g.binary())
        plan=sha(raw([b.cols,b.witness,b.gate,b.initial,b.enable,b.terminal]))
        actions[k]=dict(graph=h,score=g.score(),logic=plan,**extra)
        pool[h]=g
    for k,b in baselines(words,w,arm(r),lib):add(k,b,{})
    for a in v['actions']:
        idx=a['encoding']
        task=Program(words,idx,lib)
        restore_cost(task,a)
        offers=playbacks(a)
        items=expand(task,offers.values())
        for tag,token in offers.items():
            x,j,u=token
            k=str(idx)+'.'+tag
            add(k,items[token],dict(index=x,command=j,charge=u,fee=space()[x].cost,
                      decoder=space()[x].state(),encoding=idx))
    return actions,pool,words


def validate(words,w,pool):
    u,y=reference(words,w)
    high=0
    for key,g in pool.items():
        if len(u.nodes)>200000:
            del u
            u,y=reference(words,w)
        require(sha(g.binary())==key and u.load(g)==y,'full circuit mismatch')
        high=max(high,len(u.nodes))
    return high


def trial(r,v,lib,tree):
    start=cpu()
    t=time.monotonic()
    actions,pool,words=create(r,v,lib,tree)
    prep=cpu()-start
    high=validate(words,r['width'],pool)
    proof=cpu()-start-prep
    m=outcome(pool)
    return dict(parent=v['parent'],source=v['seal'],actions=actions,seal=sha(raw(actions)),metrics=m,
              cpu=cpu()-start,wall=time.monotonic()-t,prep=prep,proof=proof,peak_nodes=high)


def stats(v,obs):
    a=v['actions']
    m=v['metrics']
    require(sha(raw(a))==v['seal'] and set(m)=={x['graph'] for x in a.values()},'incomplete measurements')
    obs.update(n=1,graphs=len(m),late=sum(x.get('slack',0)<0 for x in m.values()),
             failed=sum('area' not in x for x in m.values()),cpu=v['cpu'],proof=v['proof'])
    valid={k:m[q['graph']]['area'] for k,q in a.items() if m[q['graph']].get('slack',-1)>=0}
    refs=[k for k in ('static','catalogue','flat0','flat2') if k in a]
    if not all(k in valid for k in refs):return
    obs['eligible']+=1
    prior=min(valid[k] for k in refs)
    for key in ('initial','extend','settle','entry'):
        best=min([prior]+[z for k,z in valid.items() if k.endswith('.'+key)])
        obs.update({key+'.count':best<prior,key+'.area':100*(1-best/prior)})
    for k in (0,2,1):
        x,y,z,c=[valid.get(str(k)+'.'+tag) for tag in ('initial','extend','settle','entry')]
        if x and y and z and c and c>x and z<min(prior,y):obs['adverse']+=1


def run(a):
    lib=library()
    b=read(a.book)
    src,h=checked(b,a.archive)
    cfg=dict(engine=code(),source=h,tree=a.tree,technology=stamp())
    db=db_open(a.out,cfg)
    obs=Counter()
    for i in range(a.start,a.end,a.stride):
        r=b['parts']['train'][i]
        key=r['digest'],'train',i
        x=fetch(src,key)
        require(x,'no source '+str(i))
        v=fetch(db,key)
        if not v:
            v=trial(r,x,lib,a.tree)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),6)))
        require(v['parent']==key[0] and v['source']==x['seal'],'identity')
        stats(v,obs)
        if obs['n']<=2 or obs['n']%8==0:
            gc.collect()
            print(i,{k:round(v,4) for k,v in obs.items()},resource.getrusage(0).ru_maxrss,flush=True)
    print('total',dict(obs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','archive','out'):p.add_argument(k,type=Path)
    p.add_argument('--tree',default='bk')
    for k,v in dict(start=0,end=300,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
