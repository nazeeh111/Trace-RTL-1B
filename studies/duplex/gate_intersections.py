"""Label exact replacement languages for proposed intermediate graphs.

The observed value records two distinct horizons. One action in the
primitive grammar may replace a gate, wire or edge. Here a whole program
may replace a gate and it may refer to later independent wires. Preserve
failure rows and old attempts to separate retrieval and the extra search.
"""
from hinge import (Path,np,sha,raw,json,require,read,restore,unpack,pack,assignments,
          training,Program,truth,Spectrum,Instantiated,validate,torch,cpu,resource,Counter,
          argparse,challenge,CELLS,PIN_LIMIT,code as backend,Machine,STEPS,START,END,NT,META,
          alphabet,decode,outcome_set,stream,open_net,time,Corpus,goal,draw,fee,key_for,db_open,
          fetch,zlib,Domain,nearest,make,factors,defaultdict,dataclass,math,distance,cheapest,
          bits,verify,normalize,dataset,lru_cache,novelty,sqlite3,Library,Space,load,evaluate,
          Macro,OPS,ARITY,FEE,term,tags,signature)
from repair import code as parents
import gzip


def code():return sha(Path(__file__).read_bytes()+backend().encode())


def header(path):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(db.execute('select config from header').fetchone()[0])
    db.close()
    return cfg


def kernel(rows):
    # Antichain of clauses. Hitting a smaller set also hits a superset.
    support=[]
    for c in sorted(set(rows),key=lambda n:(n.bit_count(),n)):
        if not any(u&c==u for u in support):support.append(c)
    return tuple(support)


def classify(row,spec,operations,task,bank,a):
    source=bytes.fromhex(row['program'])
    space=Space.compute(source,operations)
    answer=space.pick(bank,1,a.ceiling)
    scores=space.scores(answer,bank)
    label=[]
    for m,(i,j) in enumerate(answer.tolist()):
        c=kernel(space.relation[i].tolist())
        label.append([space.slots[i].tobytes().hex(),c,j,int(scores[m])])
    # Ranking by the syntax charge is deterministic. A full rebuild can
    # discover additional sharing or a slow path, so reprice all finalists.
    order=np.lexsort((answer[:,1],scores))[:a.keep]
    chosen=None
    if len(answer):
        keys=[space.lower(i,bank.rows[j]) for i,j in answer[order]]
        data=spec.evaluate(keys)
        require((data.masks[:,0]&task==task).all(),'inverse-image violation')
        values=fee(data.meta)
        j=int(values.argmin())
        chosen=[int(order[j]),keys[j].hex(),int(values[j])]
    return dict(source=row['program'],valid=row['live'],before=row['price'],primitive=row['value'],
                feasible=len(space),witnesses=label,winner=chosen)


def article(row,values,pre,spec,bank,a):
    start=cpu()
    ops=tuple(sorted(set(map(challenge,values))))
    task=spec.target(values)
    require(row['digest']==pre['parent'] and pre['mask']==task,'wrong origin')
    tiles=[classify(s,spec,ops,task,bank,a) for s in pre['steps'][:a.take]]
    index=[(r['winner'][2],i) for i,r in enumerate(tiles) if r['winner']]
    oracle=min(index) if index else None
    proofs={}
    if oracle:
        template=bytes.fromhex(tiles[oracle[1]]['winner'][1])
        x=unpack(template)
        table=x.solve(values)
        require(all(table.values()),'illegal generated word')
        b=Instantiated.checked(values,x,[table[t][0] for t in values])
        g=b.graph(row['width'],'linear')
        proofs[sha(g.binary())]=g
    nodes=validate(values,row['width'],proofs)
    return dict(parent=row['digest'],width=row['width'],family=row['family'],original=pre['draw_hash'],
          operations=ops,tiles=tiles,bank=pre['bank'],start=pre['price'],primitive=pre['top'],
          oracle=oracle,graphs=sorted(proofs),proof=nodes,cpu=cpu()-start)


def tally(row,d,families,forms):
    d.update(tasks=1,cpu=row['cpu'])
    for x in row['tiles']:
        d.update(rows=1,active=int(bool(x['feasible'])),matched=int(bool(x['witnesses'])),
                 solved=int(bool(x['winner'])),slots=len(x['witnesses']))
        for slot,k,i,cost in x['witnesses']:
            families.add((bytes.fromhex(slot)[3],tuple(k)))
            forms.add(i)
        if x['winner'] is not None:
            cost=x['winner'][2]
            d.update(repaired=int(not x['valid']),extra=int(x['primitive'] is None),
                     cheaper=int(x['primitive'] is not None and cost//1024<x['primitive']//1024))
    if not row['oracle']:return
    z=row['oracle'][0]
    d.update(proof=1,lower=int(row['bank'] is not None and z//1024<row['bank']//1024),
             stronger=int(row['primitive'] is None or z//1024<row['primitive']//1024))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=training(a.src,a.book,a.end)
    library=Library.create(load(a.lib))
    origin=header(a.input)
    require(origin['source']==parents() and origin['book']==sha(raw(read(a.book))) and
            origin['settings']['repair']==a.take,'wrong proposal file')
    rules=Spectrum.make(map(tuple,origin['modes']))
    cfg=dict(code=code(),parent=origin,actions=sha(a.lib.read_bytes()),
          take=a.take,keep=a.keep,ceiling=a.ceiling)
    conn=db_open(a.out,cfg)
    print('labels',sha(raw(cfg)),flush=True)
    records=dataset(a.input,a.end,a.start)
    d=Counter()
    languages=set();forms=set()
    for j,part in enumerate(records,a.start):
        row,v,_=data[j]
        ident=row['digest'],'train',j
        r=fetch(conn,ident)
        if r is None:
            r=article(row,v,part,rules,library,a)
            with conn:conn.execute('insert into attempts values(?,?,?,?)',(*ident,zlib.compress(raw(r),3)))
        require(r['parent']==ident[0] and r['original']==part['draw_hash'],'incompatible resume')
        tally(r,d,languages,forms)
        if d['tasks']<3 or d['tasks']%8==0:
            print(j,dict(d),len(languages),len(forms),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(d),len(languages),len(forms))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','lib','input','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=32,keep=12,take=64,ceiling=46).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
