"""Hold proposal identities fixed before exposing any measured evidence."""
from propose_cubes import (construct_solution,code as generate,load,restore,torch,time,Path,
                  reconstruct,sha,raw,require,Counter,tuples,construct,equivalent)
from counterfactual import (code as labels,canonical,remap,cpu,stamp,db_open,
              validate,resource,mapped,zlib,json,argparse)


def code():return sha(Path(__file__).read_bytes()+(generate()+labels()).encode())


def setup(a,book):
    models={}
    logs={}
    for pair in a.model:
        name,v=pair.split('=',1)
        require(name.isidentifier() and name not in models,'invalid method name')
        file=Path(v)
        net,meta=restore(file)
        models[name]=net
        logs[name]=dict(sha=sha(file.read_bytes()),info=meta)
    actors={}
    if a.classic:
        for u in ('binary','gray','components','semantic'):actors[u]=(u,None,1)
    for k,v in models.items():
        require(k not in actors and k not in ('total','classic','scatter'),'duplicate name')
        actors[k]=('model',v,1)
    for cap in a.slots:
        if a.classic:
            for u in ('classic','total','scatter','semantic'):actors[u+'.'+str(cap)]=(u,None,cap)
        for k,v in models.items():
            actors[k+'.'+str(cap)]=('model',v,cap)
    require(actors and all(8<=v<=128 for v in a.slots),'empty experiment')
    spec=dict(book=sha(raw(book)),version=code(),mapping=stamp(),effort=a.effort,measured=a.measure,
              seed=a.seed,actors=list(actors),weights=logs,fold=a.fold,limit=a.limit)
    return actors,spec


def trial(row,actors,a):
    start=time.monotonic()
    tick=cpu()
    c=reconstruct(row)
    ref=canonical(c)
    actions={}
    graphs={}
    seed=a.seed+int(row['digest'][:14],16)
    for name,(role,net,cap) in actors.items():
        g,r=construct_solution(c,role,net,cap,seed=seed,effort=a.effort)
        h=r['result']['hash']
        graphs[h]=g
        actions[name]=r
    signature=sha(raw({k:v['result'] for k,v in actions.items()}))
    info=dict(identity=row['digest'],decisions=actions,proposals=signature,prepare=cpu()-tick,
              distinct=len(graphs),source=sha(ref.binary()))
    info['bdd']=equivalent(c,[ref,*graphs.values()])
    if a.measure:
        t=cpu()
        info['measurements'],info['constants']=remap(c,graphs)
        info['measurement']=cpu()-t
    return dict(info,cpu=cpu()-tick,wall=time.monotonic()-start)


def check(item,row,spec):
    c=reconstruct(row)
    ref=canonical(c)
    require(item['identity']==row['digest'] and item['source']==sha(ref.binary()) and
            set(item['decisions'])==set(spec['actors']),'case changed')
    out={}
    graphs={}
    for k,v in item['decisions'].items():
        g,result=construct(c,tuples(v['program']),spec['effort'])
        require(result==v['result'],'changed program')
        graphs[result['hash']]=g
        out[k]=result
    require(sha(raw(out))==item['proposals'] and len(graphs)==item['distinct'],'different proposals')
    if spec['measured']:require(set(item['measurements'])==set(graphs),'incomplete measurement')
    require(equivalent(c,[ref,*graphs.values()])==item['bdd'],'truth replay')
    return graphs


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    actors,spec=setup(a,book)
    if a.freeze:
        if a.register:
            with a.freeze.open('xb') as f:f.write(raw(spec))
            print('freeze',sha(raw(spec)))
            return
        require(a.freeze.read_bytes()==raw(spec),'unregistered variation')
    require(not a.register and (a.fold=='selection' or a.freeze),'freeze transfer first')
    d=db_open(a.out,spec if not a.audit else None)
    validate(d,spec)
    totals=Counter()
    report={k:Counter() for k in actors}
    print('protocol',sha(raw(spec)),list(actors),flush=True)
    for i,row in enumerate(book['parts'][a.fold][:a.limit]):
        if i%a.lanes!=a.lane:continue
        key=(row['digest'],a.fold,i)
        q=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if q:
            item=json.loads(zlib.decompress(q[0]))
            if a.audit:check(item,row,spec)
        else:
            require(not a.audit,'case missing')
            item=trial(row,actors,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),3)))
        obs=item.get('measurements',{})
        totals.update(n=1,cpu=item['cpu'],wall=item['wall'],graphs=item['distinct'],
                  mapping=item.get('measurement',0.),invalid=sum(not mapped(q) for q in obs.values()))
        for k,q in item['decisions'].items():
            v=q['result']
            s=mapped(obs.get(v['hash'],{}))
            report[k].update(n=1,units=v['units'],aig=v['aig'],free=v['free'],calls=q['calls'],
                pairs=q['pairs'],forced=len(q['forced']),cpu=q['cpu'],area=s or 0.,met=s is not None)
        if totals['n']<=2 or totals['n']%10==0:print(i,dict(totals),flush=True)
    for k,z in report.items():print(k,dict(z))
    print('all',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--fold',choices=['selection','transfer'],default='selection')
    p.add_argument('--slots',nargs='*',type=int,default=[])
    p.add_argument('--freeze',type=Path)
    for k in ('measure','classic','register','audit'):p.add_argument('--'+k,action='store_true')
    for k,v in dict(effort=1,limit=190,seed=615,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(1<=a.limit<=(190 if a.fold=='selection' else 120) and 0<=a.lane<a.lanes,'cohort')
    run(a)
