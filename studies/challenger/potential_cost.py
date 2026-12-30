"""Describe three approximate covers and the original AIG before submitting.

No control table, design name, opcode, family, program, topology ID or
implementation result appears in the features. Every feature is derived
from the candidate AIG and the cell library. Normalization is fit on the
training graphs only. Labels stay grouped by original specification.
"""
from cohort import (HERE,ROOT,Path,sha,raw,require,parents,cpu,resource,Counter,
    json,np,os,torch,sqlite3,zlib,db_open,decode,stamp,argparse,code as compiler)
from estimator import describe, DIM, FIELD, STRIDE, NAMES, code as cover
from pathgrad import features,code as local
from dataclasses import dataclass
from collections import defaultdict
import math

BETA=(.0,5.,120.)
ITER=(3,3,1)
AIG=4+44*4
GLOBAL=AIG+len(BETA)*FIELD
SIZE=AIG+len(BETA)*DIM


def code():
    return sha(Path(__file__).read_bytes()+(cover()+local()).encode())


def weighted(x,w):
    return (w@x)/max(.001,w.sum())


def feature(g):
    h,e=features(g)
    x=h[g.n+1:]
    n,level=g.score()
    active=np.exp(12*(x[:,8]+x[:,9]-level/32))
    loads=np.expm1(x[:,1]*2.5)
    sizes=np.array([n,level,g.n,len(g.out)],np.float32)
    aig=np.concatenate([sizes,x.mean(0),weighted(x,active),weighted(x,loads),x.std(0)])
    approx=describe(g,BETA,ITER)
    head=approx[:,:FIELD]
    bills=approx[:,FIELD:].copy().reshape(len(BETA),len(NAMES),STRIDE)
    bills[:,:,:7]/=n
    bills[:,:,8]/=head[:,11,None].clip(1)
    bills[:,:,9]/=head[:,1,None].clip(.1)
    bills[:,:,10]/=head[:,12,None].clip(1)
    bills[:,:,11]/=head[:,1,None].clip(.1)
    result=np.concatenate([aig,head.ravel(),bills.ravel()]).astype(np.float32)
    require(len(result)==SIZE and np.isfinite(result).all(),'invalid descriptor')
    return result


def clean(rawdata):
    """Make extensive features comparable across widths without a family ID."""
    n,k,m,w=rawdata[:,:4].T
    x=rawdata.copy()
    x[:,:4]=np.log1p(x[:,:4])
    q=x[:,AIG:GLOBAL].reshape(len(x),len(BETA),FIELD)
    q[:,:,[0,2,3,5,6,7]]/=n[:,None,None]
    q[:,:,[8,9,10]]/=w[:,None,None]
    q[:,:,[4,11,12,13,15,16,17,18,19]]=np.log1p(q[:,:,[4,11,12,13,15,16,17,18,19]])
    return x


def controls(data):
    n,depth,inputs,outputs=data[:,:4].T
    cuts=data[:,AIG:GLOBAL].reshape(len(data),len(BETA),FIELD)
    return np.hstack([data[:,:4],cuts[:,:,:2].reshape(len(data),-1)]).astype(np.float64)


def scale(x):
    n,k,m,w=x[:,:4].T
    return np.column_stack((.61*n+10.,.016*k+.76))


class Cache:
    def __init__(self,path):
        self.d=sqlite3.connect(path,timeout=60) if path else None
        if self.d:
            self.d.executescript('''
                pragma journal_mode=wal;
                create table if not exists approx(code text,h text,v blob,primary key(code,h));
            ''')
        self.engine=code()

    def item(self,h,blob):
        d=self.d
        if d:
            got=d.execute('select v from approx where code=? and h=?',(self.engine,h)).fetchone()
            if got:return np.frombuffer(zlib.decompress(got[0]),'<f4').copy()
        y=feature(decode(blob,h))
        if d:d.execute('insert or ignore into approx values(?,?,?)',(self.engine,h,
                       zlib.compress(y.astype('<f4').tobytes(),3)))
        return y

    def save(self):
        if self.d:self.d.commit()

    def close(self):
        if self.d:self.d.close()


@dataclass
class Panel:
    idx:int
    parent:str
    hashes:list
    x:np.ndarray
    y:np.ndarray
    row:dict


def material(path,allowed,cache,*,limit=100000):
    db=db_open(path)
    cfg=json.loads(db.execute('select meta from job').fetchone()[0])
    require(cfg['code']==compiler() and cfg['tech']==stamp(),'incompatible measures')
    require(sha(raw(list(allowed.items())))==cfg['parents'],'parent pool')
    result=[]
    for i,p,b in db.execute('select idx,parent,item from records order by idx limit ?',(limit,)):
        row=allowed[i]
        record=json.loads(zlib.decompress(b))
        require(p==row['digest']==record['parent'] and i==record['i'],'wrong parent')
        ids=list(record['chosen'])
        require(len(ids)==cfg['limit'] and set(ids)==record['proof'].keys()==record['metrics'].keys(),
                'incomplete cohort')
        x=[]
        y=[]
        for h in ids:
            v=record['metrics'][h]
            require('area' in v and v['area']>0 and -100<v['slack']<2 and len(v['net'])==64,
                    'invalid labels')
            y.append([v['area'],round(2-v['slack'],7)])
            blob=db.execute('select g from graphs where h=?',(h,)).fetchone()[0]
            x.append(cache.item(h,blob))
        cache.save()
        result.append(Panel(i,p,ids,np.stack(x),np.array(y),record))
    db.close()
    return result


def historical(path,allowed,cache,skip,signal):
    """Optionally add only same-families, same-fit sources from earlier studies."""
    require(signal in ('proxy','rtl'),'unknown prior label')
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    groups=defaultdict(list)
    for i,p,h,blob,data in db.execute('''select idx,parent,g.h,g.g,v.data from circuits g
          join labels v on g.h=v.h where idx<3200 and v.signal=? order by idx,g.h''',(signal,)):
        if i not in allowed or h in skip:continue
        require(allowed[i]['digest']==p,'wrong historical source')
        x=cache.item(h,blob)
        labels=json.loads(data)
        require(len(labels)==2 and 0<min(labels)<=max(labels)<10000,'invalid historical label')
        groups[i].append((h,x,labels))
        skip.add(h)
        if len(skip)%250==0:cache.save()
    cache.save()
    db.close()
    out=[]
    for i,rows in sorted(groups.items()):
        hashes,x,y=zip(*rows,strict=True)
        out.append(Panel(i,allowed[i]['digest'],list(hashes),np.stack(x),np.array(y),{}))
    return out


def signature(panels):
    return sha(raw([(q.idx,q.parent,q.hashes,sha(q.x.astype('<f4').tobytes()),q.y.tolist()) for q in panels]))


def load(a):
    cache=Cache(a.cache)
    fitting=dict(parents(a.book,'fit'))
    tuning=dict(parents(a.book,'dev'))
    x=material(a.train,fitting,cache,limit=a.limit)
    y=material(a.dev,tuning,cache,limit=a.dev_limit)
    seen={h for q in x for h in q.hashes}
    extras=[]
    for path in a.legacy:
        extras+=historical(path,fitting,cache,seen,a.signal)
    cache.close()
    require(x and y,'empty labels')
    require(not ({q.parent for q in x+extras}&{q.parent for q in y}),'training overlap')
    return x+extras,y


def options(p):
    for k in ('book','train','dev','cache'):p.add_argument(k,type=Path)
    p.add_argument('--legacy',nargs='*',default=[],type=Path)
    p.add_argument('--signal',choices=('rtl','proxy'),default='proxy')
    p.add_argument('--limit',type=int,default=100000)
    p.add_argument('--dev-limit',type=int,default=100000)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    options(p)
    start=cpu()
    for group in load(p.parse_args()):
        z=np.concatenate([v.x for v in group])
        y=np.concatenate([v.y for v in group])
        print(signature(group),len(group),len(z),len({v.parent for v in group}),
              round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)

