"""Map paired edits, controls, and their continuations.

Each query has the same bit width, opcodes, external wires and prefix
geometry. Evaluate a submitted circuit only after a new whole-design
Boolean check. A missing or slow implementation never earns a reward.
"""
from mutation_log import (library,read,arm,restore,starts,program,score,walk,raw,sha,require,db_open,stamp,
       bind,complete,reference,outcome,fetch,zlib,json,contract,static,Relation,generate,Task,
       random,np,cpu,time,resource,argparse,Path,Counter,code as recording)


def code():return sha(Path(__file__).read_bytes()+recording().encode())


def protocol(book,source):
    d=db_open(source)
    h=json.loads(d.execute('select config from header').fetchone()[0])
    require(h['book']==sha(raw(book)) and h['rollout']==recording() and
            len(h['codes'])==1 and h['steps']>=1,'different rollouts')
    return d,h


def candidates(trace):
    return [((k,),x) for k,x in trace['results'].items()]+[
          ((k,l),y) for k,x in trace['results'].items() if 'more' in x for l,y in x['more']['results'].items()]


def select(row,case):
    pairs=candidates(case['trace'])
    chosen={}
    if not pairs:return chosen
    first=[p for p in pairs if len(p[0])==1]
    by_id=dict(pairs)
    def est(p):return score(p[1]['estimate'])
    chosen['cost']=min(first,key=lambda p:(p[1]['price'],p[0]))
    chosen['proxy']=min(first,key=est)
    chosen['lottery']=random.Random(int(row['digest'][:12],16)).choice(first)
    final=[p for p in pairs if len(p[0])==2]
    if final:
        # Compare a predicted good two-step trajectory and its own
        # counterfactual first step, including a possible regression.
        chosen['pair']=min(final,key=est)
        path=chosen['pair'][0][:1]
        chosen['prefix']=(path,by_id[path])
        change=case['start']['estimate']
        delayed=[q for q in final if score(by_id[q[0][:1]]['estimate'])>score(change)]
        if delayed:
            chosen['delayed']=min(delayed,key=est)
            path=chosen['delayed'][0][:1]
            chosen['entry']=(path,by_id[path])
    return chosen


def render(row,v,cfg,lib):
    k=cfg['codes'][0]
    case,=v['cases']
    require(case['encoding']==k and v['parent']==row['digest'] and v['seal']==sha(raw(v['cases'])),'binding')
    words=restore(row)
    w=row['width']
    rel=Relation(words,arm(row))
    task,b,plan,net,pins=starts(row,lib,k,cfg['limit'])
    require(net==program(case['start']['network']) and raw([plan,pins])==raw(
        [case['start']['source'],case['start']['pins']]),'starting graph')
    pool={}
    actions={}
    def add(tag,b,path=None):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        pool[h]=g
        actions[tag]=dict(graph=h,path=path,score=g.score(),logic=sha(raw([b.cols,b.witness])))
    add('initial',b)
    add('fixed',static(rel,lib)[1])
    cat,_=generate(Task(rel,lib),w,'catalogue',None,None)
    add('catalogue',cat[0][1])
    rebound,rec=complete(task,net,w,cfg['binding'])
    require(rec==case['start']['rebound'],'controller')
    add('rebound',rebound)
    for tag,(path,x) in select(row,case).items():
        q,rec=complete(task,program(x['network']),w,cfg['binding'])
        require(all(raw(x[key])==raw(val) for key,val in rec.items()),'replay')
        add(tag,q,path)
    return actions,pool,words


def trial(row,v,h,lib):
    t=cpu()
    wall=time.monotonic()
    actions,pool,words=render(row,v,h,lib)
    prep=cpu()-t
    u,y=reference(words,row['width'])
    for key,g in pool.items():
        require(sha(g.binary())==key and u.load(g)==y,'unsafe edit')
    proof=cpu()-t-prep
    measurements=outcome(pool)
    return dict(parent=v['parent'],source=v['seal'],actions=actions,seal=sha(raw(actions)),
             metrics=measurements,cpu=cpu()-t,wall=time.monotonic()-wall,proof=proof,prep=prep,nodes=len(u.nodes))


def stats(v,d):
    m=v['metrics']
    a=v['actions']
    require(sha(raw(a))==v['seal'] and {r['graph'] for r in a.values()}==set(m),'incomplete panel')
    d.update(n=1,cpu=v['cpu'],proof=v['proof'],distinct=len(m),
        late=sum(q.get('slack',0)<0 for q in m.values()),failed=sum('area' not in q for q in m.values()))
    good={k:m[z['graph']]['area'] for k,z in a.items() if m[z['graph']].get('slack',-1)>=0}
    if not all(k in good for k in ('initial','fixed','catalogue')):return
    d['eligible']+=1
    base=good['initial']
    best=min(good['initial'],good['fixed'],good['catalogue'])
    improved=min(good.values())
    d.update(better=improved<best,oracle=100*(1-improved/best))
    for k in ('rebound','cost','proxy','pair','delayed','entry','lottery'):
        delta=100*(1-good.get(k,base)/base)
        d[k+'.gain']+=delta
        d[k+'.win']+=int(delta>0)
    if 'entry' in good and 'delayed' in good and good['entry']>base and good['delayed']<best:
        d['barrier']+=1


def run(a):
    lib=library()
    b=read(a.book)
    source,h=protocol(b,a.source)
    cfg=dict(source=h,engine=code(),technology=stamp())
    d=db_open(a.out,cfg)
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        row=b['parts']['train'][i]
        key=row['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            log=fetch(source,key)
            require(log,'missing rollout '+str(i))
            v=trial(row,log,h,lib)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        stats(v,z)
        if z['n']<4 or z['n']%8==0:print(i,{k:round(v,3) for k,v in z.items()},flush=True)
    print('total',dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','source','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=512,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
