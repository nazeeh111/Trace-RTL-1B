"""Bind the four-gate labels to cached policy states without lookahead leakage.

Two examples can have identical lossy network observations. Derive
features afresh for every starting state, including the ones outside the
teacher's domain, and drop ambiguous matches. At read time require the
same input bytes, position, root, expert and split. Only targets change.
"""
from root_data import code as root_code,unpack
from augment import (token,code as pair_code,INDEX,STRIPE,PURE,Empty,batches,file_sha,
                     weights,sha,Tree,moments,check,Path,torch,np)
from curriculum import WITNESS,SHORTEST,XOR,CELLS
from bank import fold_batch
from collections import Counter,defaultdict
import sqlite3
import hashlib
import json
import zlib
import time
import resource
import argparse


def code():
    return sha(Path(__file__).read_bytes()+(root_code()+pair_code()).encode())


def open_read(path):
    return sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=60)


def encode(rows,tree):
    items=defaultdict(list)
    for tag,p,a,d,y,z,w in rows:
        n=len(p.inputs)
        target=tuple((i*n+j)*5+k for i,j,k in a.gates if j<n)
        check(target,'empty witness')
        items[n].append((tag,p,target,d,y,z))
    data=[]
    for n,batch in sorted(items.items()):
        for i in range(0,len(batch),64):
            part=batch[i:i+64]
            x,y=fold_batch([(p.inputs,p,g) for tag,p,g,*_ in part],Empty())
            route=tree(moments(torch.from_numpy(x)))
            x=np.ascontiguousarray(x[:,:,PURE])
            for j,(tag,p,g,d,u,c) in enumerate(part):
                r=int(route[j])
                key=token(x[j],n,r,0,0).hex()
                record=[tag,key,r,d,y[j].tobytes().hex()]
                if d>0:
                    charge=(c==c.min()).astype(np.uint8)
                    xor=(u==u.min()).astype(np.uint8)
                    valid=(c!=255).astype(np.uint8)
                    truth=charge*CELLS+xor*XOR+valid*SHORTEST
                    record.extend((truth.tobytes().hex(),c.tobytes().hex()))
                data.append(record)
    return zlib.compress(json.dumps(data,separators=(',',':')).encode(),3)


def build(a):
    torch.set_num_threads(1)
    root=open_read(a.roots)
    key,cfg=root.execute('select * from meta').fetchone()
    check(key==root_code(),'bound solver changed')
    cfg=json.loads(cfg)
    db=sqlite3.connect(a.out,timeout=60)
    db.executescript('''
        pragma journal_mode=WAL;
        create table if not exists meta(code text,index_sha text,cfg text);
        create table if not exists records(fold text,i int,src text,h text,data blob,cpu real,wall real,
            primary key(fold,i));
    ''')
    stamp=(code(),file_sha(a.index),json.dumps(cfg,sort_keys=True))
    if not db.execute('select * from meta').fetchall():
        with db:db.execute('insert into meta values(?,?,?)',stamp)
    check(db.execute('select * from meta').fetchall()==[stamp],'metadata changed')
    meta,params=weights(a.index)
    tree=Tree(params['routing'],meta['parameters']['experts'])
    for fold in ('dev','fit'):
        need=a.limit if fold=='fit' and a.limit else cfg[fold]
        if need:check(need%cfg['batch']==0 or need==cfg[fold],'partial chunk')
        tasks=list(batches(a.source,cfg['stop'],fold,need))
        check(tasks and (not need or len(tasks)==need),'missing source rows')
        fresh=0
        for i in range(0,len(tasks),cfg['batch']):
            tpl=fold,i
            item=root.execute('select src,hash,buf from chunks where fold=? and i=?',tpl).fetchone()
            if item is None:
                if a.partial:break
                raise ValueError('finish root cache first')
            rows=tasks[i:i+cfg['batch']]
            src,h,buf=item
            check(src==sha(repr(rows).encode()) and sha(buf)==h,'label inputs')
            entry=db.execute('select src,h,data from records where fold=? and i=?',tpl).fetchone()
            if entry:
                check(entry[0]==h and entry[1]==sha(entry[2]),'bad cached labels')
                continue
            cpu=time.process_time();wall=time.monotonic()
            data=encode(unpack(buf,rows),tree)
            check(len(json.loads(zlib.decompress(data)))==len(rows),'wrong number of records')
            with db:db.execute('insert into records values(?,?,?,?,?,?,?)',
                               (fold,i,h,sha(data),data,time.process_time()-cpu,time.monotonic()-wall))
            fresh+=1
        cpu,wall,n=db.execute('select sum(cpu),sum(wall),count(*) from records where fold=?',(fold,)).fetchone()
        print(fold,fresh,n,cpu,wall,resource.getrusage(0).ru_maxrss)
        if not a.partial:
            base=Overlay(a.out,a.index,a.limit,fold,len(tasks))
            print(fold,base.tag,base.stats)


class Overlay:
    def __init__(self,path,index,limit,fold,size):
        db=open_read(path)
        rev,k,raw=db.execute('select * from meta').fetchone()
        check(rev==code() and k==file_sha(index) and fold in ('dev','fit'),'model or configuration')
        cfg=json.loads(raw)
        if limit and fold=='fit':check(limit==size,'prefix size')
        seen=set()
        collided=set()
        self.buckets=defaultdict(dict)
        self.stats=Counter()
        m=hashlib.sha256()
        for i in range(0,size,cfg['batch']):
            item=db.execute('select src,h,data from records where fold=? and i=?',(fold,i)).fetchone()
            check(item and sha(item[2])==item[1],'incomplete overlay')
            m.update((item[0]+item[1]).encode())
            rows=json.loads(zlib.decompress(item[2]))
            check(len(rows)==min(cfg['batch'],size-i),'incomplete overlay tail')
            for tag,key,r,d,y,*extra in rows:
                key=bytes.fromhex(key)
                self.stats['tasks']+=1
                if key in seen:collided.add((r,key))
                seen.add(key)
                if d<2:continue
                witness,truth,cost=map(bytes.fromhex,[y,*extra])
                self.buckets[r][key]=(d,witness,truth,cost)
                self.stats['price']+=1
        for r,key in collided:self.buckets[r].pop(key,None)
        self.stats['ambiguous']=len(collided)
        self.stats['usable']=sum(map(len,self.buckets.values()))
        self.tag=m.hexdigest()
        db.close()

    def apply(self,row):
        r,n,x,y,c,s,d,t,*extra=row
        if s or t:return row
        key=token(x,n,r,0,0)
        data=self.buckets[r].get(key)
        if data is None:return row
        depth,bits,target,cost=data
        check((y&WITNESS).tobytes()==bits,'witness disagreement')
        v=np.frombuffer(target,np.uint8)
        price=np.frombuffer(cost,np.uint8)
        labels=v|(y&WITNESS)
        if d>0:
            check(depth==d and np.array_equal(price,c) and np.array_equal(labels,y),'short teacher disagreement')
            self.stats['confirmed']+=1
        else:
            check(depth>(3 if n<=6 else 2),'missed short proof')
            self.stats['new']+=1
        return r,n,x,labels,price,s,depth,t,*extra


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('source','roots','out'):p.add_argument(field,type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    build(p.parse_args())
