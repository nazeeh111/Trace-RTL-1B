"""Prepare multimodal supervision for a conditional gate composer.

Classify a program from its unresolved truth relations alone. Fit a
local teacher on many commands, and a separate correction from complete
measured implementations. Hold out originals by fingerprint before
joining programs. Unobserved programs have no measured loss.
"""
from projection import (Task,Relation,Counter,sha,raw,style,library,cpu,np,require,Path,
             db_open,zlib,time,resource,json,argparse,random,composition,position,path,
             N,base64,cases,recover,lru_cache,GATES,grammar,fetch,predict,controls,
             code as relaxation)
from intervene import reader,stamp,code as lab
from dataclasses import dataclass
import math


def code():return sha(Path(__file__).read_bytes()+(relaxation()+lab()).encode())


def decode(v,b):
    q=v['payload']
    require(v['parent']==b['parent'] and v['source']==b['seal'] and sha(raw(q))==v['stamp'],'wrong labels')
    out={}
    for k,m in q['candidates'].items():
        if not k.isdecimal() or 'graph' not in m:continue
        key=position(m['path'])
        result=v['metrics'][m['graph']]
        if 'area' not in result:continue
        require(key not in out and all(math.isfinite(result[g]) for g in ('slack','area')),'label')
        out[key]=(m['price'],result['area'],result['slack'],m['graph'])
    return out


def data(a,lib,labels=True):
    source,book,cfg=reader(a.book,a.labels)
    kind=cfg['source']
    table=None
    cap=a.first+a.measured
    if labels:
        table=db_open(a.maps)
        c=json.loads(table.execute('select config from header').fetchone()[0])
        require(c==dict(engine=lab(),technology=stamp(),teacher=cfg),'label source')
    for i in range(a.first,a.end):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        b=fetch(source,key)
        require(b and b['parent']==key[0] and b['style']==style(r,kind),'task '+str(i))
        body=base64.b64decode(b['cost'],validate=True)
        require(sha(body)==b['seal'] and len(body)==len(grammar()),'price identity')
        y=np.frombuffer(body,np.uint8)
        measured={}
        if table and i<cap:
            m=fetch(table,key)
            require(m,'missing measurements '+str(i))
            measured=decode(m,b)
            require(all(y[j]==v[0] for j,v in measured.items()),'teacher mismatch')
        hold=int(key[0][:10],16)%7==0
        task=Task(Relation(recover(r,kind),b['style']),lib)
        yield i,task,r,y,measured,hold,b['detailed']


def tokens(task,w,encoder=0):
    # Input truth tables and control geometry. Only the current
    # obligations, never completed witnesses, are visible to the writer.
    n=task.rel.n
    freq=controls(task.rel).astype(np.float32)/255.
    z=np.stack([((task.spec>>j)&1).sum(1) for j in range(32)],axis=1)
    u=np.maximum(1,(task.spec!=0).sum(1))
    x=np.concatenate(((z>0),z/u[:,None],freq),1).astype(np.float32)
    s=task.rel.style
    g=(float(n)/16.,task.rel.m/6.,w/32.,16./w,float(s=='free'),float(s=='steady'),float(s=='blank'))
    algebra=tuple(float(v==encoder) for v in range(6))
    return x,np.array(g+algebra,np.float32)


def choose(q,price,observed,extra,rng,n,hold):
    keys=np.flatnonzero(q[:,0]>=0)
    order=keys[np.lexsort((rng.random(len(keys)),q[keys,0]))]
    if hold:
        # The first n entries are obtainable at inference without any
        # completion or measurements. The rest only measure calibration.
        blind=order[:n].tolist()
        selected=blind+sorted(observed)
    else:
        winner=keys[np.lexsort((rng.random(len(keys)),price[keys]))]
        frontier=order[:min(len(order),8*n)].copy()
        rng.shuffle(frontier)
        random_keys=rng.choice(keys,min(len(keys),n),replace=False)
        selected=sorted(observed)+list(map(int,extra))+[int(v) for col in
                  zip(order,frontier,winner,random_keys) for v in col]
        selected=selected[:5*n]
        blind=[]
    out=np.unique(np.array(list(dict.fromkeys(selected))[:n+len(observed) if hold else n],np.int64),
            return_index=True)
    ids=out[0][np.argsort(out[1])]
    require(set(observed)<=set(ids.tolist()),'observed programs truncated')
    return ids,len(blind)


def discretize(f):
    # Lossless for the mask population fields and rounded for normalized
    # counts. Identical path at fitting, auditing and inference.
    f=f.copy()
    f[:,:,4]=np.log2(f[:,:,4]+1)/17
    require(np.all((f>=0)&(f<=1)),'unsupported counts')
    return np.rint(f*255).astype(np.uint8)


@dataclass
class Example:
    id:str
    x:object
    global_:object
    indices:object
    costs:object
    masks:object
    moments:object
    teacher:object
    mapped:dict
    hold:bool
    blind:int
    best:int
    width:int


def example(task,r,y,observed,hold,extra,count,verify,encoder=0):
    q,p,f=predict(task,grammar())
    if verify:
        valid=q[:,0]>=0
        require(np.array_equal(valid,y<255) and np.all(q[valid,0]<=y[valid]),'finishability')
    rng=np.random.default_rng(int(r['digest'][:12],16))
    ids,n=choose(q,y,observed,extra,rng,count,hold)
    x,g=tokens(task,r['width'],encoder)
    return Example(r['digest'],x,g,ids,q[ids],p[ids],discretize(f[ids]),y[ids],observed,hold,
                 n,int(y.min()),r['width'])


def dataset(a):
    lib=library()
    rows=[]
    val=[]
    sig=[]
    budget=Counter()
    for first,end,cap,book,labels,maps in a.datasets:
        plan=argparse.Namespace(first=first,end=end,measured=cap,book=book,labels=labels,maps=maps)
        for i,t,r,y,obs,hold,extra in data(plan,lib):
            count=a.panel if hold else a.programs
            q=example(t,r,y,obs,hold,extra,count,True)
            budget.update(n=1,dev=hold,programs=len(q.teacher),observed=len(obs))
            sig.append((q.id,sha(y.tobytes()),sha(q.indices.tobytes()),sorted(obs.items()),hold))
            (val if hold else rows).append(q)
            if budget['n']%64==0:print('preparing',dict(budget),round(cpu(),3),flush=True)
    require(rows and val and len(set(q.id for q in rows+val))==len(sig),'distinct tasks')
    return rows,val,sha(raw(sig)),dict(budget)

def arguments(p):
    p.add_argument('--set',action='append',dest='sources',required=True,nargs=6)
    p.add_argument('--programs',type=int,default=128)
    p.add_argument('--panel',type=int,default=512)
    a=p.parse_args()
    a.datasets=[tuple(map(int,s[:3]))+tuple(map(Path,s[3:])) for s in a.sources]
    return a


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    rows,dev,sig,stats=dataset(arguments(p))
    print(sig,stats,resource.getrusage(0).ru_maxrss)
