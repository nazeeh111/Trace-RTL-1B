"""TinyLlama conditioning on functions to realize and reusable divisors.

Twelve continuous tokens encode local Boolean statistics. Their construction
is unchanged under a simultaneous permutation of truth rows, any permutation
of modes, and divisor renaming. Neither implementation labels nor a reference
program enter the encoder.
"""
from pathlib import Path
import time,sqlite3,json,zlib,resource,sys,argparse
import numpy as np
from itertools import combinations
from corpus import digest,signature
from decoder import Task
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'backbone'))
from cache import Backbone,contexts,encode,unpack,IDS,REV,torch

def describe(task):
    m=task.mask
    sz=m.bit_count()
    targets=sorted(task.targets)
    known=sorted(task.divisors)
    tokens=np.zeros((12,len(IDS)),np.float64)
    tokens[0,0]=1
    tokens[1,19]=1
    tokens[1,12]=len(targets)/8
    tokens[1,6]=len(known)/8
    tokens[1,13]=sz/16
    def frequency(values,k):
        # Mean distance to the closer constant, fraction balanced,
        # and overlap with already computed signals, including inverses.
        dist=[min(x.bit_count(),sz-x.bit_count()) for x in values]
        same=sum(int(x in known or (x^m) in known) for x in values)
        tokens[k,7 if k==2 else 8]=1
        tokens[k,14]=sum(dist)/len(dist)*2/sz
        tokens[k,15]=dist.count(0)/len(dist)
        tokens[k,5]=dist.count(sz//2)/len(dist)
        tokens[k,9]=same/len(dist)
    frequency(known,2);frequency(targets,3)
    def stats(left,right,k):
        pairs=([(a,b) for a in left for b in right] if left is not right else list(combinations(left,2)))
        tokens[k,9 if k==4 else 10 if k==5 else 11]=1
        if not pairs:return
        bins=[0]*8
        for x,y in pairs:
            four=[(u&v).bit_count() for u in (x,x^m) for v in (y,y^m)]
            bins[0]+=min(four)==0
            bins[1]+=max(four)*2>=sz
            bins[2]+=(x^y).bit_count()*2==sz
            bins[3]+=0 in (x^y,x^y^m)
            bins[4]+=sum(int(v==0) for v in four)
            bins[5]+=max(four)
            bins[6]+=min(four)
            bins[7]+=abs(2*(x^y).bit_count()-sz)
        tokens[k,[1,2,3,4,5,6,14,15]]=np.array(bins)/len(pairs)/[1,1,1,1,4,sz,sz,sz]
    stats(known,known,4);stats(known,targets,5);stats(targets,targets,6)
    # Include functions cheaply obtained from two reusable data wires.
    catalogue=set(known)|{0}
    for a,b in combinations(known,2):
        catalogue.update((a^b,a&b,(m^a)&b,a&(m^b),(m^a)&(m^b)))
    bank=catalogue|{x^m for x in catalogue}
    diffs=[min((x^b).bit_count() for b in bank) for x in targets]
    tokens[7,6]=1
    tokens[7,14]=diffs.count(0)/len(diffs)
    tokens[7,15]=max(diffs)*2/sz
    tokens[7,3]=sum(diffs)*2/len(diffs)/sz
    tokens[7,5]=min(1,len(bank)/(sz*4))
    for k,src in enumerate((known,targets),8):
        rows=[sum(int(z>>j&1) for z in src) for j in range(sz)]
        counts=[min(z,len(src)-z) for z in rows]
        tokens[k,k-1]=1
        tokens[k,14]=sum(counts)*2/len(rows)/len(src)
        tokens[k,15]=counts.count(0)/len(rows)
        tokens[k,5]=len(set(rows))/len(rows)
        tokens[k,9]=max(counts)*2/len(src)
    tokens[10,16]=1
    tokens[11,17]=1
    return (tokens/np.linalg.norm(tokens,axis=1,keepdims=True)).astype(np.float32)

def feature(tok):return tok[1:-2].flatten().copy()
def infer(model,tasks):
    batch=np.stack([describe(t) for t in tasks])
    z,u=contexts(model,torch.from_numpy(batch))
    return [(feature(tok),encode(a,b)) for tok,a,b in zip(batch,z,u)]

def initialize(db):
    code=digest(Path(__file__).read_bytes()+b''.join((ROOT/'backbone'/name).read_bytes() for name in ('llama.py','circuit.py')))
    db.execute('CREATE TABLE IF NOT EXISTS info(revision text,code text)')
    db.execute('CREATE TABLE IF NOT EXISTS context(signature text primary key,seed int,x blob,z blob)')
    refs=db.execute('select * from info').fetchone()
    if not refs:db.execute('insert into info values (?,?)',(REV,code))
    elif refs!=(REV,code):raise ValueError('invalid context checkpoint')
    db.commit()

def stream(path,stop,stall):
    start=0;wait=0
    while start<stop:
        db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
        last=db.execute('select max(seed) from problems').fetchone()[0]
        if last is None or last<start:
            db.close()
            if wait>=stall:break
            time.sleep(10);wait+=10;continue
        wait=0
        upper=min(stop,last+1,start+500)
        rows=db.execute('select seed,signature,data from problems where seed>=? and seed<? and solved>0 order by seed',(start,upper)).fetchall()
        db.close()
        for seed,key,blob in rows:
            raw=json.loads(zlib.decompress(blob))
            a,b,c=raw['task']
            task=Task(tuple(a),b,tuple(c))
            if signature(task)!=key:raise ValueError('task mismatch')
            yield seed,key,task
        start=upper

def cache(args):
    torch.set_num_threads(args.threads)
    db=sqlite3.connect(args.output)
    initialize(db)
    seen={x for x, in db.execute('select signature from context')}
    t=time.monotonic();cpu=time.process_time()
    model=Backbone(args.model)
    print('loaded',len(seen),'cpu',time.process_time()-cpu,flush=True)
    pending=[]
    n=0
    def save(batch,n):
        data=infer(model,[r[2] for r in batch])
        with db:
            db.executemany('insert into context values(?,?,?,?)',[(key,i,x.tobytes(),ctx) for (i,key,_),(x,ctx) in zip(batch,data)])
        elapsed=time.monotonic()-t
        n+=len(batch)
        print('seed',batch[-1][0],'added',n,'tokens/s',round(12*n/elapsed,3),'cpu',round(time.process_time()-cpu,3),
              'wall',round(elapsed,3),'maxrss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        return n
    for item in stream(args.input,args.stop,args.stall):
        if item[1] in seen:continue
        pending.append(item)
        if len(pending)==args.batch:
            n=save(pending,n);pending=[]
    if pending:n=save(pending,n)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['model','input','output']:p.add_argument(k,type=Path)
    for k,v in [('threads',1),('batch',64),('stop',10000),('stall',420)]:p.add_argument('--'+k,type=int,default=v)
    cache(p.parse_args())
