"""Crossed trials of abstract topology, inferred controls and technology mapping."""
from mesh import (Mesh,SHAPES,ORDERS,SIZE,sha,raw,require,cpu,time,random,restore,Relation,
                 Counter,reference,read,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,
                 argparse,Path,static,library,resource,composition,code as generator)
from lab import arm


def code():return sha(Path(__file__).read_bytes()+generator().encode())


def actions(r,j,count):
    rng=random.Random('construction.2/'+str(j)+'/'+r['digest'])
    size=len(ORDERS)
    result=[i*size+k for i in range(len(SHAPES)) for k in rng.sample(range(size),count)]
    rng.shuffle(result)
    return result


def collect(row,mesh,keys,fan):
    w=row['width']
    bill,idx,proof,rest=mesh.run(keys)
    grade=bill.argsort(kind='stable')
    seen=set()
    unique=[]
    checked=set()
    circuits=[]
    for pos in grade:
        k=keys[pos]
        price=int(bill[pos])
        if price==10000:break
        key=tuple(idx[pos]),k//len(ORDERS),tuple(proof[pos])
        if key in seen:continue
        seen.add(key)
        q=mesh.materialize(k,idx[pos],proof[pos])
        # Exclude syntactically identical circuits before expansion.
        if q in checked:continue
        checked.add(q)
        item=dict(key=k,price=price,masks=list(map(int,mesh.bank[idx[pos]])),
            proof=proof[pos].tolist(),free=rest[pos].tolist(),score=composition(q,w))
        unique.append(item)
        circuits.append(q)
        if len(unique)==fan:break
    require(unique,'no construction')
    return unique,circuits,bill


def lower(row,lib,a,seed=0):
    w=row['width']
    rel=Relation(restore(row),arm(row))
    mesh=Mesh(rel,lib)
    keys=actions(row,seed,a.orders)
    unique,circuits,bill=collect(row,mesh,keys,a.fan)
    p,fixed=static(rel,lib)
    lower,_=generate(Task(rel,lib),w,'catalogue',None,None)
    specs={'classic':(fixed,p),'catalogue':(lower[0][1],lower[0][2])}
    best=min(range(len(unique)),key=lambda t:unique[t]['score'])
    ids=[best] if best==0 else [0,best]
    rng=random.Random('technology.2/'+row['digest'])
    pool=list(range(len(unique)))
    rng.shuffle(pool)
    for k in pool:
        if len({circuits[j].cols for j in ids})>=a.maps:break
        if circuits[k].cols not in [circuits[t].cols for t in ids]:ids.append(k)
    for k in ids:specs[str(k)]=(circuits[k],unique[k]['price'])
    variants={}
    graphs={}
    for label,(b,charge) in specs.items():
        g=b.graph(w,'bk')
        h=sha(g.binary())
        variants[label]=dict(graph=h,price=charge,score=g.score(),identity=sha(raw([b.cols,b.witness])))
        graphs[h]=g
    info=dict(keys=sha(raw(keys)),style=rel.style,costs=bill.tolist(),best=best,pool=unique,variants=variants)
    return info,graphs


def trial(row,lib,a):
    t=cpu()
    start=time.monotonic()
    info,graphs=lower(row,lib,a)
    prep=cpu()-t
    u,y=reference(restore(row),row['width'])
    for g in graphs.values():require(u.load(g)==y,'word verification')
    checking=cpu()-t-prep
    measure=outcome(graphs)
    return dict(source=row['digest'],meta=info,records=measure,nodes=len(u.nodes),
            cpu=cpu()-t,wall=time.monotonic()-start,prep=prep,proof=checking)


def stats(result,z):
    m=result['meta']
    var=m['variants']
    report=result['records']
    z.update(n=1,candidates=len(m['pool']),graphs=len(report),failed=sum('area' not in v for v in report.values()),
             cpu=result['cpu'],prep=result['prep'],proof=result['proof'])
    def area(h):
        t=report[var[h]['graph']]
        return t['area'] if t.get('slack',-1)>=0 else None
    best=str(m['best'])
    costs=[area(j) for j in var if j.isdecimal() and area(j)]
    for rule in ('classic','catalogue'):
        base=area(rule)
        if not base:continue
        z[rule]+=1
        for tag,k in [('first',area('0')),('proxy',area(best)),('oracle',min(costs,default=None))]:
            name=rule+'.'+tag
            z[name]+=100*(1.-k/base) if k else 0.
            z[name+'.win']+=int(bool(k) and k<base)
            z[name+'.lose']+=int(not k or k>base)


def run(a):
    lib=library()
    book=read(a.parents)
    db=db_open(a.out,dict(engine=code(),technology=stamp(),book=sha(raw(book)),maps=a.maps,orders=a.orders,fan=a.fan))
    z=Counter()
    for j in range(a.start,a.end,a.stride):
        row=book['parts']['train'][j]
        k=(row['digest'],'train',j)
        item=fetch(db,k)
        if not item:
            item=trial(row,lib,a)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*k,zlib.compress(raw(item),6)))
        stats(item,z)
        if z['n'] in (1,2,4) or z['n']%8==0:print(j,{k:round(v,3) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('parents','out'):p.add_argument(k,type=Path)
    for k,v in dict(start=0,end=1024,stride=1,fan=28,orders=8,maps=7).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
