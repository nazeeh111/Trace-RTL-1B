"""Attach local cell-pattern statistics to complete, measured networks."""
from sequence_data import (Path,np,sha,check,verify,emit,raw,revision,restore,read,open_sequence,
                           open_db,fetch,dump,cpu,Counter,time,zlib,argparse)
from routing import lru_cache,C

BANDS=48
FIELDS=16


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_suffix('.cpp').read_bytes()+revision().encode())


@lru_cache(None)
def library():
    api=C.CDLL(str(Path(__file__).with_name('_inventory.so'))).inventory
    arr=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    api.argtypes=[C.c_int]*4+[arr(np.int32)]*2+[C.c_int]*2+[arr(np.float32)]*2
    api.restype=C.c_int
    return api


def describe(g,inputs):
    m=len(g.gates)-g.n-1
    gates=np.ascontiguousarray(g.gates[g.n+1:],np.int32).reshape(-1,2)
    output=np.ascontiguousarray(g.out,np.int32)
    data=np.zeros((BANDS+1,FIELDS),np.float32)
    ok=library()(g.n,inputs,m,len(output),gates,output,BANDS,FIELDS,data[1:],data[0])
    check(ok==1 and np.isfinite(data).all() and data.min()>=0 and
          data[0,0]==m and data[0,4]==g.score()[1] and data[1:,0].sum()+data[0,11]==m,
          'cell inventory')
    return data


def observe(row):
    x=np.frombuffer(zlib.decompress(bytes.fromhex(row['signals'])),'<f4')
    return x.reshape(BANDS+1,FIELDS)


def collect(a):
    start=cpu()
    wall=time.monotonic()
    book=read(a.book)
    source,meta=open_sequence(a.data,book)
    db=open_db(a.out,dict(inventory=code(),source=meta))
    stats=Counter()
    for part,limit in [('selection',a.val),('train',a.count)]:
        for idx,r in enumerate(book['parts'][part][:limit]):
            item=fetch(source,r)
            check(item,'missing parent')
            previous=fetch(db,r)
            if previous:
                check(sha(raw(item))==previous['source'],'changed observations')
                continue
            t=restore(r)
            rec={}
            for row in item['rows']:
                h=row['graph']
                if h in rec:continue
                g=verify(t,emit(t,row['plan']))
                check(h==sha(g.binary()),'graph changed')
                x=describe(g,t.inputs)
                rec[h]=dict(signals=zlib.compress(x.astype('<f4').tobytes(),4).hex(),
                            graph=h,mapped=row['mapped'])
                stats.update(nodes=int(x[0,0]),graphs=1)
            with db:
                payload=dump(dict(record=r,source=sha(raw(item)),graphs=rec))
                db.execute('insert into trials values(?,?,?,?)',(r['hash'],part,idx,payload))
            stats.update(parents=1)
            if stats['parents']%50==0:print(part,idx,dict(stats),round(cpu()-start,3),flush=True)
    print('ready',dict(stats),cpu()-start,time.monotonic()-wall)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','data','out'):p.add_argument(key,type=Path)
    p.add_argument('--count',type=int,default=840)
    p.add_argument('--val',type=int,default=140)
    collect(p.parse_args())
