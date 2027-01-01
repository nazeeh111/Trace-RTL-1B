"""Read frozen sparse Transformer activations without changing inference.

Use the actual V4 inference path. Expert calls contain a subset of each
batch. Capture the dispatch once and undo its permutation. Check scores
against a pass without hooks. Cache only masked proposal scores and the
48-value embedding of each signed operand for training the wire model.
"""
from circuits import (Path,STUDY,sha,raw,check,task,np,cpu,resource,Counter,defaultdict,
   freeze,read,Problem,Solution,argparse,json,sqlite3,zlib,initialize,obtain,digest)
import circuits
from witness import prior,model,attach,torch
from unittest.mock import patch
import io


def code():return sha(Path(__file__).read_bytes()+circuits.code().encode())


def network(root,cache=48):
    actor=model(root/'liveness/common56/policy',cache=cache)
    attach(actor,root/'outcomes/full87')
    return actor


def contextual(batch,actor,audit=False):
    n=len(batch[0].inputs)
    check(1<=len(batch)<=64 and all(len(p.inputs)==n for p in batch),'mixed width')
    net=actor.model
    check(net.mode=='current' and net.precision=='int8','V4 quantized policy')
    parts=[]
    ids=[]
    def feature(module,args,output):parts.append(output.detach().numpy().copy())
    router=net.tree
    def paths(state):
        result=router(state)
        ids.append(np.array(result,copy=True))
        return result
    with net.lock,patch.object(net,'tree',paths),net.net.context.register_forward_hook(feature):
        rank=prior(batch,actor)
    check(len(ids)==1,'router calls')
    route=ids[0]
    check(route.shape==(len(batch),) and len(np.unique(route))==len(parts),'hook count')
    z=np.empty((len(batch),2*n,48),dtype=np.float32)
    for j,v in zip(np.unique(route),parts,strict=True):
        where=np.flatnonzero(route==j)
        check(v.shape==(len(where),2*n,48) and np.isfinite(v).all() and np.max(np.abs(v))<60000,
              'bad feature shape or range '+str(v.shape))
        z[where]=v
    check(rank.dtype==np.int32 and rank.max()==0 and rank.min()>=-4096,'root policy')
    if audit:
        check(np.array_equal(rank,prior(batch,actor)),'hook changed scores')
        if len(batch)>2:
            # Changing order inside a batch leaves all dispatch group
            # sizes fixed. Check the inverse permutation as well.
            _,h,r=contextual(batch[::-1],actor)
            check(np.array_equal(r[::-1],route) and np.allclose(h[::-1],z,rtol=1e-4,atol=3e-5),
                  'hook row assignment')
    return rank,z,route


def prepared(labels,restrict=None):
    db=sqlite3.connect(labels.resolve().as_uri()+'?mode=ro',uri=True)
    cfg=json.loads(db.execute('select body from config where i=0').fetchone()[0])
    check(cfg['source']==circuits.code(),'different labels')
    out=defaultdict(list)
    for i in range(0,cfg['stop'],8):
        b=obtain(db,i)
        check(b and len(b['rows'])==b['tally']['used'],'incomplete labels')
        if restrict and i>=restrict:continue
        for r in b['rows']:
            key,parent,t,x,y,_=r
            check(key==sha(raw([x,y])),'different question')
            out[len(x)].append((i,r))
    stamp=digest(db)
    db.close()
    return out,stamp


def packet(rows,actor,audit):
    p=[task(w[3:5])[1] for i,w in rows]
    ranks=[]
    features=[]
    routers=[]
    batches=0
    for j in range(0,len(p),64):
        scores,z,r=contextual(p[j:j+64],actor,audit and j==0)
        ranks.append(scores.astype('<i2'))
        features.append(z.astype('<f2'))
        routers.append(r.astype('<i2'))
        batches+=len(np.unique(r))
    buf=io.BytesIO()
    keys=np.asarray([r[0] for i,r in rows],dtype='S64')
    np.savez(buf,keys=keys,rank=np.concatenate(ranks),z=np.concatenate(features),
             route=np.concatenate(routers),calls=np.array([batches],dtype='<i4'))
    return zlib.compress(buf.getvalue(),2)


def decode(blob,h,rows):
    check(sha(blob)==h,'bad feature checkpoint')
    with np.load(io.BytesIO(zlib.decompress(blob)),allow_pickle=False) as obj:
        keys=obj['keys']
        z=obj['z']
        ranks=obj['rank']
        r=obj['route']
        calls=int(obj['calls'][0])
    n=len(rows[0][1][3])
    b=len(rows)
    check(z.shape==(b,2*n,48) and ranks.shape==(b,10*n*(n-1)) and
          r.shape==(b,) and 0<=r.min()<=r.max()<1216 and
          np.isfinite(z).all() and keys.tolist()==[row[0].encode() for i,row in rows],
          'corrupt feature rows')
    return z,ranks,r,calls


def blocks(out):
    for n,sub in sorted(out.items()):
        for start in range(0,len(sub),512):
            yield n*1000000+start,sub[start:start+512]


def run(a):
    freeze()
    t=cpu()
    out,h=prepared(a.input,a.restrict)
    actor=network(a.root,a.cache)
    cfg=dict(source=code(),actor=actor.model.metadata,labels=h,restrict=a.restrict)
    print('plan',sha(raw(cfg)),{k:len(v) for k,v in out.items()},cpu()-t,flush=True)
    db=initialize(a.output,cfg)
    stats=Counter()
    visited=set()
    for k,rows in blocks(out):
        b=db.execute('select digest,body from batches where i=?',(k,)).fetchone()
        if b is None:
            body=packet(rows,actor,a.audit)
            b=sha(body),body
            with db:db.execute('insert into batches values(?,?,?)',(k,*b))
        z,ranks,route,calls=decode(b[1],b[0],rows)
        visited.update(route.tolist())
        stats.update(cases=len(rows),forwards=calls,bytes=len(b[1]))
        print(k,dict(stats),len(visited),round(cpu()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    print('features',digest(db),dict(stats),len(visited),round(cpu()-t,4),resource.getrusage(0).ru_maxrss)
    db.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--audit',action='store_true')
    ap.add_argument('--cache',type=int,default=72)
    ap.add_argument('--restrict',type=int,default=0)
    run(ap.parse_args())
