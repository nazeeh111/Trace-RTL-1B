"""Dispatch the same priors by tree leaf and restore stable row order.

Changing the batch composition can affect the last bits of CPU matrix
products. Compare to an ungrouped prefix before using these scores.
"""
from prior_bank import (Path,torch,np,check,sha,C,encode,code as bank_code,
        runtime,resource,sqlite3,zlib,argparse,json,time,hashlib,population,
        load,unpack,predict,moments)


def code():
    return sha(Path(__file__).read_bytes()+bank_code().encode())


def connect(path,config):
    db=sqlite3.connect(path)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists config(spec blob primary key);
    create table if not exists observations(width int,pos int,data blob,digest text,
                                    cpu real,wall real,primary key(width,pos));
    ''')
    if not db.execute('select 1 from config').fetchone():
        db.execute('insert into config values (?)',(config,))
        db.commit()
    check(db.execute('select spec from config').fetchall()==[(config,)],'identity')
    return db


def blocks(x,batch):
    for j in range(0,len(x),batch):yield j,x[j:j+batch]


@torch.inference_mode()
def generate(a,n,group,db,net,joint):
    cpu=time.process_time()
    clock=time.monotonic()
    model=net.model
    ids=[]
    for i,rows in blocks(group,a.batch):
        batch=[(q.inputs,q) for q,*_ in rows]
        obs=torch.from_numpy(C.encode(batch,C.Empty()).astype(np.float16)).float()
        ids.extend(model.tree(moments(obs)).tolist())
    before=model.loads
    val=np.empty((len(group),5*n*(n-1)//2,8),'<f4')
    order=np.argsort(ids,kind='stable')
    for i,index in blocks(order,a.batch):
        rows=[group[j] for j in index]
        net.model.visits.clear()
        block=predict(model,joint,rows,n)
        expected=np.bincount(np.asarray(ids)[index],minlength=model.tree.k)
        expected+=np.roll(expected,max(1,model.tree.k//3))
        actual=np.array([net.model.visits.get(k,0) for k in range(len(expected))])
        check(np.array_equal(actual,expected),'routing disagreement')
        val[index]=block
        if i%(4*a.batch)==0:print('dispatch',n,i,model.loads-before,round(time.process_time()-cpu,3),flush=True)
    with db:
        for i,rows in blocks(val,a.batch):
            data=zlib.compress(rows.tobytes(),2)
            weight=len(rows)/len(val)
            db.execute('insert into observations values (?,?,?,?,?,?)',
               (n,i,data,sha(data),weight*(time.process_time()-cpu),weight*(time.monotonic()-clock)))
    print('width',n,len(group),model.loads-before,time.process_time()-cpu,time.monotonic()-clock,flush=True)


def main(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.process_time()
    clock=time.monotonic()
    check(1<=a.batch<=512,'batch')
    groups,source=population(a.data,a.oracle,a.limit)
    net,base=runtime.build('conditional@'+str(a.base)+'@'+str(a.index))
    joint,meta=load('joint',a.joint)
    cfg=dict(source=source,base=base,compact=meta,batch=a.batch,code=bank_code())
    ref=None
    if a.reference:
        ref=sqlite3.connect('file:'+str(a.reference.resolve())+'?mode=ro',uri=True)
        check(encode(cfg)==ref.execute('select spec from config').fetchone()[0],'ungrouped model')
    spec=encode(dict(cfg,grouped=code()))
    db=connect(a.out,spec)
    digest=hashlib.sha256(spec)
    tested=changes=0
    worst=0.
    for n,group in sorted(groups.items()):
        if not db.execute('select 1 from observations where width=?',(n,)).fetchone():
            generate(a,n,group,db,net,joint)
        for i,rows in blocks(group,a.batch):
            data,stamp=db.execute('select data,digest from observations where width=? and pos=?',(n,i)).fetchone()
            v=unpack(data,stamp,len(rows),n)
            digest.update(stamp.encode())
            if not ref:continue
            w=ref.execute('select data,digest from observations where width=? and pos=?',(n,i)).fetchone()
            if not w:continue
            raw=unpack(*w,len(rows),n)
            worst=max(worst,float(np.abs(v-raw).max()))
            changes+=int((v[:,:,:4].argmax(1)!=raw[:,:,:4].argmax(1)).sum())
            tested+=len(rows)
            check(worst<.001,'prediction mismatch')
        print(n,'comparison',tested,changes,worst,flush=True)
        if n==a.until:return
    db.close()
    print('bank',digest.hexdigest(),source['n'],time.process_time()-start,time.monotonic()-clock,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','base','index','joint','out'):parser.add_argument(key,type=Path)
    parser.add_argument('--reference',type=Path)
    for key,v in dict(limit=61976,batch=512,until=0).items():
        parser.add_argument('--'+key,type=int,default=v)
    main(parser.parse_args())
