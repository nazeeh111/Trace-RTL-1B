"""Turn incomplete circuit proposals into exact three-wire programming problems."""
from trident import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
        training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
        argparse,challenge,CELLS,PIN_LIMIT,code as engine,time,fee,key_for,db_open,fetch,zlib,make,
        factors,defaultdict,dataclass,math,verify,normalize,dataset,lru_cache,novelty,sqlite3,
        Library,Space,truth_set,masks,unpack_masks,header,OPS,ARITY,FEE,Macro,parse)
from repair import code as inputs
import base64


def code():return sha(Path(__file__).read_bytes()+engine().encode())


def select(x,rng,n):
    # Transparent pre-screen with no queries to the formula catalog.
    # Retain cheap boundaries and diverse negated or partial settings.
    if len(x)<=n:return x
    cost=x.positions[:,6].astype(float)
    rank=cost+rng.gumbel(size=len(cost))*2.
    first=np.argsort(rank,kind='stable')[:n//2]
    used=np.zeros(len(x),bool);used[first]=True
    rest=rng.permutation(np.flatnonzero(~used))[:n-len(first)]
    return x.index(np.concatenate((first,rest)))


def clause_string(clauses):
    return base64.b64encode(b''.join(int(x).to_bytes(32,'little') for x in clauses)).decode('ascii')


def recover(key):
    d=base64.b64decode(key,validate=True)
    require(d and len(d)%32==0,'clause format')
    return tuple(int.from_bytes(d[i:i+32],'little') for i in range(0,len(d),32))


def choose(k,x,bank,candidates,keep,controls):
    indices=candidates[:,0]
    fee0=x.positions[indices,6]+bank.table[candidates[:,1],0]
    rank=np.lexsort((candidates[:,1],fee0))
    if len(rank)>keep:
        q=rank[:keep//2]
        extra=controls.permutation(rank[len(q):])[:keep-len(q)]
        rank=np.concatenate((q,extra))
    rows=[]
    for j in rank:
        s,p=map(int,candidates[j])
        form=bank.rows[p]
        clauses=x.clauses(s)
        require(all(g&form.cover for g in clauses) and int(x.positions[s,5])+form.pins<=PIN_LIMIT,
                'invalid teacher label')
        rows.append([s,p,clause_string(clauses),int(fee0[j]),x.positions[s].tobytes().hex()])
    return rows


def task_example(old,ops,rules,bank,a,rng):
    src=bytes.fromhex(old['program'])
    start=cpu()
    space=Space.create(src,ops,a.ceiling)
    selected=select(space,rng,a.tries)
    h=cpu()
    candidates,stats=selected.solve(bank,a.ceiling)
    t=cpu()
    labels=choose(src,selected,bank,candidates,a.keep,rng)
    take=[]
    if labels:
        for s,p,g,price,pos in labels[:min(len(labels),a.examples)]:
            out=selected.lower(s,bank.rows[p].form)
            take.append(out)
    best=None
    if take:
        fits=rules.evaluate(take)
        mask=rules.demand(ops)
        require((fits.masks[:,0]&mask==mask).all(),'unmet operation')
        cost=fee(fits.meta)
        n=int(cost.argmin())
        best=[n,take[n].hex(),int(cost[n])]
    return dict(source=old['program'],live=old['live'],original=old['price'],primitive=old['value'],
           possible=space.possible,unrestricted=space.examined,valid=len(space),selected=len(selected),
           solves=len(candidates),counts=stats,labels=labels,best=best,
           compile=h-start,enumeration=t-h,lower=cpu()-t)


def which(rng,n,width):
    # In repair.py positions 0..7 prefer correct low-cost sources. The
    # remaining strata permit intermediate failures, at several distances.
    parts=np.array_split(np.arange(n),8)
    order=np.stack([rng.permutation(t) for t in parts]).T.ravel()
    return order[:width].tolist()


def parent_example(parent,v,old,rules,bank,a):
    h=cpu()
    ops=tuple(sorted(set(map(challenge,v))))
    require(old['parent']==parent['digest'] and old['mask']==rules.demand(ops),'origin mismatch')
    rng=np.random.default_rng(a.seed+int(parent['digest'][:8],16))
    ids=which(rng,len(old['steps']),a.take)
    rows=[task_example(old['steps'][j],ops,rules,bank,a,rng) for j in ids]
    choices=[(q['best'][2],i) for i,q in enumerate(rows) if q['best'] is not None]
    winner=min(choices) if choices else None
    graphs={}
    if winner is not None:
        r=unpack(bytes.fromhex(rows[winner[1]]['best'][1]))
        table=r.solve(v)
        require(all(table.values()),'independent program check failed')
        cell=Instantiated.checked(v,r,[table[t][0] for t in v])
        graph=cell.graph(parent['width'],'linear')
        graphs[sha(graph.binary())]=graph
    proof=validate(v,parent['width'],graphs)
    return dict(parent=parent['digest'],draw=old['draw_hash'],width=parent['width'],family=parent['family'],
          bank=old['bank'],primitive=old['top'],slots=ids,examples=rows,winner=winner,proof=proof,
          hashes=sorted(graphs),cpu=cpu()-h)


def report(row,d,pool,forms):
    d.update(origins=1,cpu=row['cpu'],proved=int(row['winner'] is not None))
    if row['winner']:
        cost=row['winner'][0]
        d.update(lower=int(row['bank'] is not None and cost//1024<row['bank']//1024),
                 cheaper=int(row['primitive'] is None or cost//1024<row['primitive']//1024))
    for r in row['examples']:
        d.update(programs=1,open=int(r['valid']>0),resolved=int(r['best'] is not None),
             slots=r['possible'],eligible=r['valid'],selected=r['selected'],matches=r['solves'],
             tries=r['counts'][0],further=r['counts'][1],labels=len(r['labels']),
             compile=r['compile'],enumeration=r['enumeration'],lowering=r['lower'])
        if r['best'] is not None:
            d.update(repairs=int(not r['live']),extra=int(r['primitive'] is None))
        for s,p,k,c,f in r['labels']:
            pool.add(sha(k.encode()))
            forms.add(p)


def run(a):
    require(0<=a.start<a.end and 0<a.take<=64 and 0<a.examples<=a.keep<=a.tries,'counts')
    torch.set_num_threads(1)
    data=training(a.src,a.book,a.end)
    bank=Library.read(a.lib)
    source=header(a.input)
    require(source['source']==inputs() and source['book']==sha(raw(read(a.book))) and
            source['settings']['repair']==64,'incompatible programs')
    rules=Spectrum.make(map(tuple,source['modes']))
    cfg=dict(engine=code(),parent=source,library=sha(a.lib.read_bytes()),seed=a.seed,
        take=a.take,tries=a.tries,keep=a.keep,examples=a.examples,ceiling=a.ceiling)
    db=db_open(a.out,cfg)
    print('configuration',sha(raw(cfg)),len(bank.rows),flush=True)
    records=dataset(a.input,a.end,a.start)
    d=Counter()
    pool=set();forms=set()
    for j,r in enumerate(records,a.start):
        parent,v,_=data[j]
        key=parent['digest'],'train',j
        item=fetch(db,key)
        if item is None:
            item=parent_example(parent,v,r,rules,bank,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(item),4)))
        require(item['parent']==key[0] and item['draw']==r['draw_hash'],'changed input')
        report(item,d,pool,forms)
        if d['origins']<=2 or d['origins']%8==0:
            print(j,dict(d),len(pool),len(forms),resource.getrusage(0).ru_maxrss,flush=True)
    print('done',dict(d),len(pool),len(forms))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','lib','input','out'):p.add_argument(k,type=Path)
    for k,v in dict(take=16,tries=160,keep=80,examples=8,ceiling=43,seed=14022,start=0,end=32).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
