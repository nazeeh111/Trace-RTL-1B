"""Challenge the neural proposer with an optimizer using exact live gates."""
from supply import stream,code as dynamic
from evaluate_states import (remap,equivalent,reconstruct,restore,load,time,cpu,Counter,json,
        require,sha,raw,db_open,validate,stamp,code as evaluation,Path,argparse,zlib,resource,
        canonical,torch,accumulate,recover)


def code():return sha(Path(__file__).read_bytes()+(dynamic()+evaluation()).encode())


def trial(row,methods):
    start=time.monotonic()
    tick=cpu()
    c=reconstruct(row)
    origin=canonical(c)
    source=sha(origin.binary())
    pool={source:origin}
    actions={}
    for name,(method,net,weight,alpha) in methods.items():
        g,dec=stream(c,method,net,weight,alpha)
        pool[dec['result']['hash']]=g
        actions[name]=dec
    sealed=sha(raw({k:v['result'] for k,v in actions.items()}))
    result=dict(digest=row['digest'],origin=source,decisions=actions,sealed=sealed,
                candidates=len(pool),construct=cpu()-tick)
    try:result['bdd']=equivalent(c,pool.values())
    except ValueError as e:
        if str(e) not in ('decision node cap','operation cap'):raise
        result['failure']=str(e)
    else:
        t=cpu()
        result['metrics'],result['constant_outputs']=remap(c,pool)
        result['measurement']=cpu()-t
    return dict(result,cpu=cpu()-tick,wall=time.monotonic()-start)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    methods={'ratio':('ratio',None,1.,1.5),'analytic':('analytic',None,.4,1.5)}
    nets={}
    for item in a.model:
        key,file=item.split('=',1)
        path=Path(file)
        require(key.isidentifier() and key not in methods,'unique key')
        net,info=restore(path)
        if key.startswith('tail'):
            methods[key]=('tail',net,1.,.72)
            methods[key+'wide']=('tail',net,.4,1.5)
        else:methods[key]=('logits',net,.4,1.5)
        nets[key]=dict(sha=sha(path.read_bytes()),meta=info)
    settings=dict(version=code(),tools=stamp(),book=sha(raw(book)),part='selection',end=a.end,
                  actors=list(methods),weights=nets)
    d=db_open(a.out,settings if not a.audit else None)
    validate(d,settings)
    total=Counter()
    actors={}
    print('protocol',sha(raw(settings)),list(methods),flush=True)
    for i,row in enumerate(book['parts']['selection'][:a.end]):
        if i%a.lanes!=a.lane:continue
        key=(row['digest'],'selection',i)
        q=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if q:
            result=json.loads(zlib.decompress(q[0]))
            require(result['digest']==row['digest'],'parent')
            if a.audit:recover(result,reconstruct(row))
        else:
            require(not a.audit,'incomplete')
            result=trial(row,methods)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(result),3)))
        total.update(n=1,cpu=result['cpu'],wall=result['wall'],calls=result['candidates'],
              failure=int('failure' in result),mapping=result.get('measurement',0.),
              errors=sum('error' in v for v in result.get('metrics',{}).values()))
        accumulate(result,actors)
        if total['n']<=2 or total['n']%10==0:print(i,dict(total),flush=True)
    print('cost',dict(total),'peak_kib',resource.getrusage(0).ru_maxrss)
    for k,v in actors.items():print(k,dict(v))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='+',required=True)
    p.add_argument('--audit',action='store_true')
    for k,v in dict(lane=0,lanes=1,end=64).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<a.end<=250 and 0<=a.lane<a.lanes,'settings')
    run(a)
