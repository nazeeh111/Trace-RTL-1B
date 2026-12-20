"""Checkpoint complete counterfactual order costs, never just the best move."""
from coordinates import signature,actions,permutations,evaluate,FIELDS
from problems import start,cases,version,np,json,zlib,time,sqlite3,shutil,hashlib,argparse,Path,resource
from collections import Counter
from itertools import islice

def h(b):return hashlib.sha256(b).hexdigest()
def code():return h((signature()+version()).encode()+Path(__file__).read_bytes())

def encode(n,x,c,b):
    out=[]
    for arr,typ in ((x,'<u2'),(c,'<u2'),(b,'u1')):
        narrow=arr.astype(typ)
        if not np.array_equal(narrow,arr):raise ArithmeticError('label overflow')
        out.append(narrow.tobytes())
    return zlib.compress(b''.join(out),2)

def decode(n,record):
    data=zlib.decompress(record)
    u=len(actions(n));z=u*n*FIELDS
    if len(data)!=2*z+(n+2)*u:raise ValueError('coordinate shape')
    x=np.frombuffer(data,'<u2',z).reshape(u,n,FIELDS)
    c=np.frombuffer(data,'<u2',u,2*z)
    b=np.frombuffer(data,'u1',u*n,2*z+2*u).reshape(u,n)
    return x,c,b

def identity(db):
    return h(repr(db.execute('select fold,tag from items order by fold,tag').fetchall()).encode())

def open_db(path,src,settings):
    cfg=json.dumps(settings,sort_keys=True)
    meta=(code(),identity(src),cfg)
    db=sqlite3.connect(path,timeout=100)
    db.executescript('''
    create table if not exists meta(prog text,inputs text,settings text);
    create table if not exists labels(fold text,idx int,family text,tag text unique,n int,
        key text,data blob,cpu real,wall real,primary key(fold,idx));
    ''')
    with db:
        if not db.execute('select * from meta').fetchall():db.execute('insert into meta values(?,?,?)',meta)
    if db.execute('select * from meta').fetchall()!=[meta]:raise ValueError('incompatible coordinate labels')
    return db

def read_db(path):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=100)
    ver,src,cfg=db.execute('select * from meta').fetchone()
    if ver!=code():raise ValueError('label version')
    return db,src,json.loads(cfg)

def read_blocks(db,fold,limit):
    seen=0
    for i,k,tag,n,key,b,cpu,wall in db.execute('select idx,family,tag,n,key,data,cpu,wall from labels '
        'where fold=? and idx<? order by idx',(fold,limit)):
        if i!=seen or key!=h(b):raise ValueError('label integrity')
        yield k,tag,n,key,decode(n,b),cpu,wall
        seen+=1
    if seen!=limit:raise ValueError('unfinished coordinate fold')

def teach(args):
    if shutil.disk_usage(args.out.parent).free<2<<30:raise OSError('space')
    src=start(args.source)
    db=open_db(args.out,src,{f:getattr(args,f) for f in ('fit','dev','unseen')})
    for fold in args.folds:
        initial={i:tag for i,tag in db.execute('select idx,tag from labels where fold=?',(fold,))}
        count=Counter();pending=[]
        def flush():
            if pending:
                with db:db.executemany('insert into labels values(?,?,?,?,?,?,?,?,?)',pending)
                pending.clear()
        seen=0
        for i,(name,_,tag,n,roots,best) in enumerate(islice(cases(src,fold),getattr(args,fold))):
            seen+=1
            if i%args.stripes!=args.stripe:continue
            if i in initial:
                if initial[i]!=tag:raise ValueError('source changed')
                continue
            t=time.process_time();w=time.monotonic()
            x,c,b=evaluate(n,roots,full=True)
            if int(c[0])!=best:raise ArithmeticError('reference discrepancy')
            row=encode(n,x,c,b)
            sec=time.process_time()-t;elapsed=time.monotonic()-w
            pending.append((fold,i,name,tag,n,h(row),row,sec,elapsed))
            j=1+n*(n-1)
            count.update(tasks=1,coordinates=len(c),original=best,linear=int(c[:j].min()),
                         improved=int(c.min()<best),nonlinear=int(c.min()<c[:j].min()),
                         best=int(c.min()),cpu=sec,wall=elapsed)
            if len(pending)>=(4 if fold=='unseen' else 32):flush()
            if count['tasks']%(16 if fold=='unseen' else 256)==1:
                print(fold,i,count['improved'],count['nonlinear'],round(count['cpu'],2),round(count['wall'],2),flush=True)
            if args.until and count['tasks']>=args.until:flush();return
        flush()
        if seen!=getattr(args,fold):raise ValueError('too few cases')
        print(fold,dict(count),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    for k,v in dict(fit=8192,dev=320,unseen=512,stripes=1,stripe=0,until=0).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--folds',nargs='+',choices=('fit','dev','unseen'),default=['fit','dev','unseen'])
    a=p.parse_args()
    if not 0<=a.stripe<a.stripes:raise ValueError('stripe')
    teach(a)
