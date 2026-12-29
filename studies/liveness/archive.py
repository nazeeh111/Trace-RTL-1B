"""Restore V3 lessons from the public numeric action traces.

No RTL, generated text, SQLite pages, feature vectors, Python objects or
optimizer state are distributed in this archive. Each record is a batch
with constant arity. Rebuild the compressed training blocks and match
their signatures to the frozen index before exposing the local database.
"""
from pathlib import Path
from hashlib import sha256
import argparse,gzip,json,sqlite3,zlib

HERE=Path(__file__).resolve().parent
PUBLIC=HERE/'lessons.jsonl.gz'
PIN=HERE/'results/v3/coverage.json'


def raw(s):return json.dumps(s,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
def sha(b):return sha256(b).hexdigest()


def require(ok,reason):
    if not ok:raise ValueError(reason)


def identity():return json.loads(PIN.read_bytes())['config']['routing']['source']


def emit(db,target):
    cfg=identity()
    loc=db.resolve().as_uri()+'?mode=ro'
    with sqlite3.connect(loc,uri=True) as con:
        meta=con.execute('select value from identity').fetchone()[0]
        rows=con.execute('select i,n,m,a,b,h from states where i<? order by i,n',(cfg['end'],))
        with target.open('xb') as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,
                compresslevel=6,mtime=0) as out:
            out.write(meta+b'\n')
            for i,n,m,a,b,h in rows:
                require(not b and sha(a)==h,'must be an unscored static lesson')
                line=zlib.decompress(a)
                require(not set(line).difference(b'0123456789,[]-'),'non-numeric record')
                out.write(raw([i,n,m,h])[:-1]+b','+line+b']\n')
    process(target,None)


def process(source,dest):
    cfg=identity()
    manifest=[]
    db=sqlite3.connect(':memory:') if dest is None else sqlite3.connect(dest)
    try:
        with gzip.open(source,'rb') as stream,db:
            db.execute('create table identity (value blob primary key)')
            db.execute('create table states (i integer,n integer,m integer,a blob,b blob,h text,primary key(i,n))')
            meta=json.loads(next(stream))
            require(not meta['assets'] and meta['chunk']==cfg['chunk'],'wrong archive')
            db.execute('insert into identity values(?)',(raw(meta),))
            for row in stream:
                i,n,m,h,states=json.loads(row)
                require(2<=n<=8 and len(states)==m and m>0,'invalid batch')
                body=raw(states)
                require(not set(body).difference(b'0123456789,[]-'),'invalid field type')
                a=zlib.compress(body,4)
                require(sha(a)==h,'block mismatch (check zlib version)')
                manifest.append((i,n,m,h))
                db.execute('insert into states values(?,?,?,?,?,?)',(i,n,m,a,b'',h))
            require(sha(raw([meta,manifest]))==cfg['source'],'wrong lessons')
        print('matched',sum(row[2] for row in manifest),'states',len(manifest),'batches',cfg['source'])
    finally:db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=PUBLIC)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--pack',type=Path)
    g.add_argument('--restore',type=Path)
    args=p.parse_args()
    if args.pack:emit(args.pack,args.file)
    elif not args.restore:process(args.file,None)
    elif args.restore.is_file():
        print('checking existing cache')
        with sqlite3.connect(args.restore.resolve().as_uri()+'?mode=ro',uri=True) as con:
            manifest=[]
            meta=json.loads(con.execute('select value from identity').fetchone()[0])
            for i,n,m,a,b,h in con.execute('select i,n,m,a,b,h from states order by i,n'):
                require(not b and sha(a)==h,'existing block differs')
                manifest.append((i,n,m,h))
            require(sha(raw([meta,manifest]))==identity()['source'],'different cache')
    else:
        temp=args.restore.with_suffix('.sqlite.part')
        require(not temp.exists(),'use a clean intermediate path')
        process(args.file,temp)
        temp.rename(args.restore)

