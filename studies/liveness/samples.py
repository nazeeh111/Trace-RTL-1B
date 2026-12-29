"""Bounded, discardable feature cache for the shared and routed training phases."""
from routing_data import (read,Path,torch,np,raw,argparse,check,json,sqlite3,task,code,
    sha,observe,retention,zlib,time,Counter,defaultdict,INDEX,file_sha,resource)
from fusion import PURE,WIDTH
from retirement import AUX
import random

def fingerprint():return sha(Path(__file__).read_bytes()+code().encode())


def inputs(db):
    cfg=json.loads(db.execute('select tag from header where i=0').fetchone()[0])
    check(cfg['engine']==code() and cfg['index']==file_sha(INDEX),'incorrect lesson')
    return cfg


def stages(db):
    config=inputs(db)
    check([r[0] for r in db.execute('select i from data order by i')]==
          list(range(0,config['end'],config['chunk'])),'incomplete routing')
    q=db.execute('select i,part,n,m,digest from records order by i,part,n').fetchall()
    return dict(source=config,samples=sha(raw(q)),preprocess=fingerprint())


def read_rows(cur):
    for h,b in cur:
        check(sha(b)==h,'bad sample')
        for r,x in json.loads(zlib.decompress(b)):
            yield r,x


def materialize(n,entries):
    batch=list(map(task,entries))
    x=observe(batch)
    _,r=retention(batch)
    check(x.shape[-1]==53+WIDTH and r.shape[-1]==AUX,'feature schema')
    xy=x[:,:,[*PURE,*range(53,53+WIDTH)]]
    y=torch.zeros(r.shape[:3],dtype=torch.bool)
    p,q=torch.tensor([(i,key) for i,z in enumerate(entries) for key in z[-1]]).T
    y.flatten(1)[p,q]=True
    check(not (y & ~r[:,:,:,0].bool()).any(),'target infeasible')
    return xy.half(),r.half(),y,torch.tensor([v[3:6] for v in entries]).float()


def setup(path,cfg):
    db=sqlite3.connect(path,timeout=60)
    db.executescript("""
    pragma journal_mode=wal;
    create table if not exists settings(id integer primary key,tag blob);
    create table if not exists samples(i int,n int,m int,h text,x blob,primary key(i,n));
    create table if not exists ready(i integer primary key,stat blob);
    """)
    with db:db.execute('insert or ignore into settings values (0,?)',(raw(cfg),))
    check(db.execute('select tag from settings').fetchone()[0]==raw(cfg),'incorrect cache')
    return db


def form(tensors):
    return zlib.compress(b''.join(v.numpy().tobytes() for v in tensors),1)


def parse(n,b,z):
    items=[]
    s=5*n*(n-1)//2
    buf=bytearray(zlib.decompress(z))
    off=0
    for dims,kind in (((b,s,len(PURE)+WIDTH),'<f2'),((b,s,4,AUX),'<f2'),
                     ((b,s,4),'?'),((b,3),'<f4')):
        a=np.frombuffer(buf,dtype=kind,count=int(np.prod(dims)),offset=off).reshape(dims)
        off+=a.nbytes
        items.append(torch.from_numpy(a))
    check(len(buf)==off,'incorrect sample length')
    return items


def prepare(lesson,out):
    db=sqlite3.connect(lesson,timeout=60)
    cfg=inputs(db)
    cache=setup(out,dict(source=cfg,preprocess=fingerprint()))
    total=Counter()
    for i in range(0,cfg['end'],cfg['chunk']):
        prev=cache.execute('select stat from ready where i=?',(i,)).fetchone()
        if prev:
            total.update(json.loads(prev[0]))
            continue
        if not db.execute('select 1 from data where i=?',(i,)).fetchone():
            print('awaiting',i,flush=True)
            return False
        start=time.process_time()
        rows=defaultdict(list)
        for r,x in read_rows(db.execute('select digest,body from records where i=? order by part,n',(i,))):
            rows[len(x[0])].append(x)
        blocks=[]
        count=Counter()
        for n,entries in sorted(rows.items()):
            groups=[materialize(n,entries[k:k+112]) for k in range(0,len(entries),112)]
            blob=form([torch.cat(p) for p in zip(*groups,strict=True)])
            blocks.append((i,n,len(entries),sha(blob),blob))
            count.update(bytes=len(blob),rows=len(entries),gates=len(entries)*5*n*(n-1)//2)
        count.update(cpu=time.process_time()-start)
        total.update(count)
        with cache:
            cache.executemany('insert into samples values(?,?,?,?,?)',blocks)
            cache.execute('insert into ready values(?,?)',(i,raw(dict(count))))
        if i%64==0:print(i,dict(total),resource.getrusage(0).ru_maxrss,flush=True)
    print('ready',sha(raw(stages(db))),dict(total),flush=True)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('cache',type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    if not prepare(a.data,a.cache):raise SystemExit(2)
