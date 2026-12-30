"""Do neural proposals add any reusable symbolic repertoires?

Decode before opening the comparison catalogs. Condition exclusively on
training instructions. Audit the complete capability of every proposed
program. Compare ordinary retrieval, pin and data symmetries, and the
wider handcrafted and exhaustive shared-expression collections. Overlap
between the enumerated instruction subsets makes them highly correlated.
"""
from beam import (Path,sha,raw,Decoder,torch,np,json,cpu,require,Counter,boot,argparse,restore,read,
        code as search,solve,Policy,asdict,Bank,resource,gen,defaultdict)
from lattice import Index,transform,improvement,need,code as symbolic
from rollouts import code as archive
import gzip,os


def code():return sha(Path(__file__).read_bytes()+(search()+symbolic()+archive()).encode())


def digest(p):return sha(p.read_bytes())


def save(path,item):
    tmp=path.with_suffix('.writing')
    tmp.write_bytes(gzip.compress(raw(item),mtime=0,compresslevel=5))
    os.replace(tmp,path)


def load(path):return json.loads(gzip.decompress(path.read_bytes()))


def decode(a):
    boot()
    t=cpu()
    dec=Decoder(a.net)
    data=read(a.book)
    rows=data['parts']['train'][:a.parents]
    goals={}
    for i,r in enumerate(rows):
        key=dec.target(restore(r))
        if key:goals.setdefault(key,[]).append(i)
    order=list(goals)
    policy=Policy(**{k:getattr(a,k) for k in vars(Policy())})
    seed=a.seed
    identity=dict(engine=code(),model=dec.digest,book=sha(raw(data)),parents=a.parents,
                  policy=asdict(policy),seed=seed,batch=a.batch,split='train')
    require(1<=a.batch<=32 and 1<=a.parents<=len(data['parts']['train']),'collection')
    trials=load(a.out) if a.out.exists() else dict(config=identity,rows=[],measurements=[])
    log=trials['rows']
    require(trials['config']==identity and len(log)<=len(order) and
            (len(log)==len(order) or not len(log)%a.batch),'changed job')
    print('requests',len(order),sha(raw(identity)),flush=True)
    for j in range(0,len(order),a.batch):
        stage=order[j:j+a.batch]
        if j>=len(log):
            outputs,timing=solve(dec,stage,policy,seed+j)
            trials['measurements'].append(timing)
            for q,values in zip(stage,outputs,strict=True):
                log.append(dict(request=q,instances=goals[q],circuits=[
                     [k.hex(),*v] for k,v in values.items()]))
            save(a.out,trials)
        else:
            require([(r['request'],r['instances']) for r in log[j:j+a.batch]]
                    ==[(q,goals[q]) for q in stage],'condition changed')
        print(j,len(log),sum(bool(x['circuits']) for x in log),
                sum(len(x['circuits']) for x in log),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)


def combine(rules,files):
    larger=Index.create(rules)
    for file in files:
        tab,src=Index.restore(file)
        require(tab.rules.modes==rules.modes,'different alphabet')
        for mask,v in tab.books.items():
            if tab.cost[mask]<larger.cost[mask]:
                larger.cost[mask]=tab.cost[mask]
                larger.books[mask]=v
    larger.audit()
    return larger


def audit(a):
    boot()
    t=cpu()
    dec=Decoder(a.net)
    rules=dec.rules
    bank=Bank(a.corpus,dec)
    book=read(a.book)
    log=load(a.ledger)
    cfg=log['config']
    require(cfg['engine']==code() and cfg['model']==dec.digest and cfg['book']==sha(raw(book))
            and cfg['split']=='train','wrong sample')
    reference=combine(rules,a.rival)
    conventional,src=Index.restore(a.signed)
    require(src['source']==digest(a.corpus) and conventional.rules.modes==rules.modes,'different archive')
    restricted=need(rules)
    baseline=reference.labels()
    signed=conventional.labels()
    domain=reference.universe()
    require(np.all(baseline[domain]<=signed[domain]),'non-nested archive')
    inventory={}
    values={}
    score=Counter()
    collected=[]
    assigned=set()
    for row in log['rows']:
        q=row['request']
        require(q not in assigned and q&restricted==restricted,'task domain')
        assigned.add(q)
        for i in row['instances']:
            require(0<=i<cfg['parents'] and q==dec.target(restore(book['parts']['train'][i])),'task')
        opts=row['circuits']
        stats=dict(request=q,n=len(opts))
        scores=[]
        for key,j,bill,p in opts:
            require(int(j)>=0 and np.isfinite(p),'search receipt')
            k=bytes.fromhex(key)
            if k not in values:
                ev=rules.evaluate([k])
                mask=int(ev.masks[0,0])
                money=int(gen.fee(ev.meta)[0])
                values[k]=(mask,money)
                inventory[key]=dict(mask=mask,bill=money,**bank.describe(k))
            m,b=values[k]
            require(m&q==q and b==bill,'invalid graph')
            scores.append((b,key))
        teacher=bank.lookup(q,1)
        require(teacher,'reference')
        stats.update(retrieved=teacher[0][1],signed=int(signed[q]),rich=int(baseline[q]))
        score.update(requests=1,covered=bool(scores),proposals=len(opts))
        if scores:
            low,k=min(scores)
            stats.update(best=k,price=low)
            for tag in ('retrieved','signed','rich'):
                score[tag]+=int(low<stats[tag])
                score[tag+'_units']+=int(low//1024<stats[tag]//1024)
            score.update(new=any(not inventory[key]['seen'] for price,key in scores))
        collected.append(stats)
    expected={dec.target(restore(r)) for r in book['parts']['train'][:cfg['parents']]}-{0}
    require(assigned==expected,'incomplete run')
    enlarged=reference.fork()
    over=conventional.fork()
    keys=list(values)
    for i in range(0,len(keys),1024):
        ev=rules.evaluate(keys[i:i+1024])
        enlarged.add(ev)
        over.add(ev)
    enlarged.audit()
    candidate=enlarged.labels()
    score.update(unique=len(keys),unseen=sum(not r['seen'] for r in inventory.values()))
    attributes=Counter()
    for m in log['measurements']:attributes.update(m)
    report=dict(engine=code(),search=digest(a.ledger),config=cfg,rivals=list(map(digest,a.rival)),
        signed=digest(a.signed),totals=dict(score),full=improvement(baseline,candidate,domain),
        symmetries=improvement(signed,over.labels(),domain),timing=dict(attributes),cpu=cpu()-t,
        results=collected,proposals=inventory)
    save(a.out,report)
    print('counts',dict(score),'seconds',cpu()-t,flush=True)
    print('signed',report['symmetries'],'full',report['full'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    tasks=p.add_subparsers(dest='mode',required=True)
    d=tasks.add_parser('decode')
    b=tasks.add_parser('audit')
    for q in (d,b):
        for k in ('net','book','out'):q.add_argument(k,type=Path)
    for k,v in dict(parents=256,batch=8,seed=3079,**vars(Policy())).items():
        d.add_argument('--'+k,type=type(v),default=v)
    for k in ('ledger','corpus','signed'):b.add_argument(k,type=Path)
    b.add_argument('rival',nargs='+',type=Path)
    a=p.parse_args()
    if a.mode=='decode':decode(a)
    else:audit(a)
