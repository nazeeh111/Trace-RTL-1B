"""Play out self-chosen readouts with every single backwards instruction.

All training parents are independent of the later selection and transfer
banks. Save the price (or an explicit impossibility) for every decision
in each played trajectory. Only a separate measured trace contains
hardware feedback. Root labels do not condition on a successful suffix.
"""
from reverse import (Program,space,read,restore,cpu,time,sha,raw,require,library,np,random,
                GATES,db_open,fetch,zlib,Path,resource,json,argparse,lru_cache,Counter,words,
                support,CODES,composition,arm,reference,stamp,outcome,contract,gate_seeds,
                code as compiler)
from algebra import static,Relation,generate,Task
import base64,gc


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


@lru_cache(1)
def tables():
    costs=np.asarray([x.cost for x in space()],np.int32)
    spans=np.array([x.when() for x in space()],np.int32)
    return costs,spans


def encode(a):
    require(a.min()>=-1 and a.max()<255,'price range')
    return base64.b64encode(a.astype(np.uint8).tobytes()).decode('ascii')


def decode(blob,n):
    a=np.frombuffer(base64.b64decode(blob,validate=True),np.uint8)
    require(a.size==n,'incomplete costs')
    return np.where(a==255,-1,a.astype(np.int32))


def menus(src):
    ids=src.eligible()
    require(len(ids)>0,'no admissible readout')
    rows,_,_=src.run(ids)
    require((rows[:,0]>=0).all(),'infeasible decomposition')
    price,arrival=tables()
    bill=price[ids]+rows[:,0]
    priority=np.lexsort((ids,arrival[ids,2],bill))
    return ids,rows,priority


def seed_set(ids,rows,priority,seed,limit):
    costs,delays=tables()
    rng=np.random.default_rng(seed)
    result={}
    first=int(priority[0])
    result[first]='direct'
    def take(j,label):result.setdefault(int(j),label)
    # Reserve a slot for the best independent projection, a low-delay
    # readout and a uniform sample. Promote distinct right-hand sides.
    take((costs[ids]+rows[:,2]).argmin(),'bound')
    take((costs[ids]+rows[:,0]+2*delays[ids,2]).argmin(),'depth')
    take(rng.integers(len(ids)),'sample')
    if len(result)<limit:
        seen={tuple(rows[k,3:6]) for k in result}
        for j in priority:
            if len(result)>=limit:break
            item=tuple(rows[j,3:6])
            if item in seen:continue
            take(j,'new')
            seen.add(item)
        for j in priority:
            if len(result)>=limit:break
            take(j,'other')
    return list(result.items())[:limit]


PATHS=((),)+tuple((j,) for j in range(len(GATES)))


def run_card(task,choices):
    ids=np.repeat(np.asarray(choices,np.int32),len(PATHS))
    rows,metadata,mask=task.run(ids,PATHS*len(choices))
    return rows.reshape(len(choices),len(PATHS),-1)


def record(task,seed,count):
    price,delays=tables()
    ids,rows,priority=menus(task)
    selected=seed_set(ids,rows,priority,seed,count)
    proposals=[int(ids[j]) for j,_ in selected]
    block=run_card(task,proposals)
    trajectory=[]
    for (j,label),k,q in zip(selected,proposals,block,strict=True):
        require(np.array_equal(rows[j],q[0]),'nonstationary root')
        trajectory.append(dict(id=k,kind=label,trace=encode(q[:,0]),rows=sha(q.tobytes())))
    return dict(encoding=task.encoding,valid=len(ids),mask=sha(ids.tobytes()),
                  raw=encode(rows[:,0]),root=sha(rows.tobytes()),play=trajectory)


def trial(r,lib,codes,limit):
    t=cpu()
    wall=time.monotonic()
    values=restore(r)
    actions=[record(Program(values,k,lib),int(r['digest'][:14],16)+k,limit) for k in codes]
    return dict(parent=r['digest'],actions=actions,seal=sha(raw(actions)),cpu=cpu()-t,wall=time.monotonic()-wall)


def summary(z,v):
    require(sha(raw(v['actions']))==v['seal'],'changed rewards')
    cost,spans=tables()
    z.update(n=1,cpu=v['cpu'])
    for plan in v['actions']:
        base=plan['play'][0]
        fee=decode(base['trace'],len(PATHS))
        initial=int(cost[base['id']]+fee[0])
        best=initial
        local=None
        z.update(roots=plan['valid'],catalogues=1)
        for k in plan['play']:
            f=decode(k['trace'],len(PATHS))
            z.update(tries=len(f)-1,possible=int((f[1:]>=0).sum()))
            total=int(cost[k['id']]+f[f>=0].min())
            if local is None:local=total
            best=min(total,best)
        z.update(saved=initial-best,behind=local>best,better=best<initial)


def collect(a):
    lib=library()
    b=read(a.book)
    cfg=dict(engine=code(),data=sha(raw(b)),codes=a.codes,limit=a.limit)
    db=db_open(a.out,cfg)
    z=Counter()
    print(sha(raw(cfg)),len(PATHS),flush=True)
    for i in range(a.start,a.end,a.stride):
        r=b['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(db,key)
        if v is None:
            v=trial(r,lib,a.codes,a.limit)
            with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),4)))
        require(v['parent']==r['digest'],'parent')
        summary(z,v)
        if z['n']<3 or z['n']%16==0:
            gc.collect()
            print(i,{k:round(v,3) for k,v in z.items()},resource.getrusage(0).ru_maxrss,flush=True)
    print('summary',dict(z),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--codes',nargs='+',type=int,default=[0,2,1])
    for k,v in dict(start=0,end=1024,stride=1,limit=6).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
