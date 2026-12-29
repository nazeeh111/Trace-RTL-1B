"""Do the *same* two decisions help in isolation and in combination?

The first intervention changes the decoder while holding the carry law
fixed. The second constrains a pair of inputs to a reverse synthesis
step. Apply exactly that command to the old decoder too, even when a
different command was optimal there. Include the third fixed carry law.
All screens concern a fixed training prefix. Never use their win rates
as an estimate of policy generalization.
"""
from foldout import (Program,PATHS,playbacks,expand,create,validate,read,library,
     stamp,raw,sha,Path,resource,time,cpu,Counter,checked,code as prior,
     db_open,fetch,require,outcome,argparse,arm,contract,gate_seeds,zlib,json,gc)
from physical_carry import check,valid,measure,result_db,environment,code as physical

CONTROL=('static','catalogue','flat0','flat2')
STAGES=('initial','extend','entry','settle')


def code():return sha(Path(__file__).read_bytes()+(prior()+physical()).encode())


def screen(record):
    a=record['actions']
    m=record['metrics']
    require(sha(raw(a))==record['seal'] and set(m)=={q['graph'] for q in a.values()},'records')
    observed={k:m[q['graph']]['area'] for k,q in a.items() if m[q['graph']].get('slack',-1)>=0}
    if not all(k in observed for k in CONTROL):return
    prior=min(observed[k] for k in CONTROL)
    for k in range(3):
        tags=[f'{k}.{s}' for s in STAGES]
        x,y,u,v=(observed.get(s) for s in tags)
        if x and y and u and v and u>x and v<min(prior,y,x):yield k


def intervene(row,trace,first,lib):
    spec,pool,values=create(row,trace,lib,'bk')
    require(raw(spec)==raw(first['actions']),'construction changed')
    w=row['width']
    actions={}
    def append(key,b,**kwargs):
        g=b.graph(w,'bk')
        h=sha(g.binary())
        pool[h]=g
        actions[key]=dict(graph=h,score=g.score(),**kwargs)
    opts=gate_seeds(contract(values,arm(row),1,lib),list(PATHS),w,5)
    require(opts,'fixed control')
    append('flat1',min(opts,key=lambda t:t[1]['proxy'])[0])
    ids=list(screen(first))
    for k in ids:
        q=next(x for x in trace['actions'] if x['encoding']==k)
        plays=playbacks(q)
        x=plays['initial'][0]
        j=plays['settle'][1]
        require(j and plays['entry'][0]!=x,'missing intervention')
        problem=Program(values,k,lib)
        choices,_,_=problem.run([x],[PATHS[j]])
        price=int(choices[0][0])
        t=str(k)+'.single'
        if price<0:actions[t]=dict(index=x,command=j,reason='infeasible')
        else:append(t,problem.lower(x,PATHS[j],choices[0]),index=x,command=j)
    return ids,actions,pool,values


def trial(row,trace,first,lib):
    t=cpu()
    ids,actions,pool,values=intervene(row,trace,first,lib)
    new={r['graph']:pool[r['graph']] for r in actions.values()
         if 'graph' in r and r['graph'] not in first['metrics']}
    start=cpu()
    nodes=validate(values,row['width'],new)
    proof=cpu()-start
    stats=outcome(new)
    return dict(parent=row['digest'],source=sha(raw(first)),actions=actions,ids=ids,
                metrics=stats,seal=sha(raw(actions)),proof=proof,nodes=nodes,cpu=cpu()-t)


def review(v,first,z):
    require(v['source']==sha(raw(first)) and v['seal']==sha(raw(v['actions'])) and
            list(screen(first))==v['ids'],'wrong parent')
    m=first['metrics']|v['metrics']
    z.update(parents=1,graphs=len(v['metrics']),screened=len(v['ids']),cpu=v['cpu'],proof=v['proof'])
    a=first['actions']|v['actions']
    available={k:m[r['graph']]['area'] for k,r in a.items()
          if 'graph' in r and m[r['graph']].get('slack',-1)>=0}
    passed=[]
    for k in v['ids']:
        tag=f'{k}.single'
        if tag not in available or 'flat1' not in available:
            if 'graph' not in a[tag]:z['infeasible']+=1
            else:z['unchecked']+=1
            continue
        z['checked']+=1
        x,y,u,v1=(available[f'{k}.{s}'] for s in STAGES)
        b=min(available[s] for s in (*CONTROL,'flat1'))
        c=available[tag]
        z['same_command']+=int(a[tag]['command']==a[str(k)+'.extend']['command'])
        z['both_lost']+=int(c>x and u>x)
        if v1<min(x,y,b,u,c) and c>x:
            passed.append((k,round(100*(1-v1/min(x,y,b,u,c)),4)))
    if passed:z['passed']+=1
    z['interactions']+=len(passed)
    return passed


def origin(a):
    b=read(a.book)
    d,setup=checked(b,a.archive)
    ledger=db_open(a.measured)
    contract=dict(engine=prior(),source=setup,tree='bk',technology=stamp())
    require(raw(contract)==raw(json.loads(ledger.execute('select config from header').fetchone()[0])),'input')
    return b,d,ledger,dict(engine=code(),source=contract)


def run(a):
    b,d,ledger,cfg=origin(a)
    store=db_open(a.out,cfg)
    lib=library()
    z=Counter()
    for i in range(a.start,a.end,a.stride):
        row=b['parts']['train'][i]
        key=row['digest'],'train',i
        trace=fetch(d,key)
        first=fetch(ledger,key)
        require(first and first['source']==trace['seal'] and first['parent']==key[0],'unmatched')
        z['total']+=1
        if not list(screen(first)):continue
        v=fetch(store,key)
        if v is None:
            v=trial(row,trace,first,lib)
            with store:store.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        got=review(v,first,z)
        if got:print(i,got,flush=True)
        if z['parents']%12==0:print(dict(z),flush=True);gc.collect()
    print(dict(z),resource.getrusage(0).ru_maxrss,flush=True)


def route(a):
    b,archive,ledger,cfg=origin(a)
    store=db_open(a.out,cfg)
    lib=library()
    spec=dict(cfg,env=environment(a.platform),controls=CONTROL,stages=STAGES)
    results=result_db(a.layout,spec)
    stats=Counter()
    for i in a.cases:
        row=b['parts']['train'][i]
        key=row['digest'],'train',i
        trace,first,v=[fetch(db,key) for db in (archive,ledger,store)]
        accepted=review(v,first,Counter())
        require(accepted or a.all,'not a strict example')
        ids,extra,pool,values=intervene(row,trace,first,lib)
        require(raw(extra)==raw(v['actions']) and ids==v['ids'],'assembly')
        actions=first['actions']|extra
        tags=[*CONTROL,'flat1']
        for k in ids if a.all else [q[0] for q in accepted]:
            tags.extend(f'{k}.{s}' for s in (*STAGES,'single') if 'graph' in actions[f'{k}.{s}'])
        seal=sha(raw([first['actions'],extra,tags]))
        groups={}
        for name in tags:groups.setdefault(actions[name]['graph'],[]).append(name)
        root=actions['static']['graph']
        proof=validate(values,row['width'],{k:pool[k] for k in groups})
        jobs=[(t,h) for t in range(2) for h in groups]
        for t,h in jobs[a.start::a.stride]:
            pk=key[0],h,t
            q=results.execute('select payload from vertices where parent=? and graph=? and trial=?',pk).fetchone()
            if q:r=json.loads(zlib.decompress(q[0]))
            else:
                r=measure(pool[root],pool[h],a.platform)
                r.update(index=i,trial=t,programs=groups[h],seal=seal,proof_nodes=proof)
                with results:results.execute('insert into vertices values(?,?,?,?)',(*pk,zlib.compress(raw(r),6)))
            for tag in groups[h]:check(r,i,tag,h,root,t,seal)
            s=r.get('physical',{})
            stats.update(n=1,cpu=r['cpu'],checked=valid(r))
            print(i,t,groups[h],valid(r),s.get('area'),s.get('slack'),round(r['cpu'],2),s.get('error',''),flush=True)
    print(dict(stats),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','archive','measured','out'):p.add_argument(k,type=Path)
    for k in ('layout','platform'):p.add_argument('--'+k,type=Path)
    p.add_argument('--cases',type=int,nargs='+')
    p.add_argument('--all',action='store_true')
    for k,v in dict(start=0,end=300,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if a.layout:
        require(a.cases and a.platform and 0<=a.start<a.stride,'layout')
        route(a)
    else:run(a)

