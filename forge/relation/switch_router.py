"""Distill the base model's training residuals into a sparse routing tree.

One route is chosen for all signed literals in a gate decision. The
partition is fit on training data only. At inference it sees neither
teacher programs nor their costs. Rows are invariant to action order.
"""
from operand import Policy as Base, PURE, fingerprint
from package import sha,read,store
from switch_data import code as data_code,stream,digest
from pathlib import Path
import numpy as np
import torch
import time,argparse,sqlite3,heapq,resource

def version():
    return digest(Path(__file__).read_bytes()+data_code().encode()+fingerprint().encode())

def moments(raw):
    # Canonicalize input precision to that of the training stream.
    # The 40 channels exclude all logits of the pretrained decoder.
    x=raw[:,:,PURE].half().double()
    low=x.amin(1)
    high=x.amax(1)
    mu=x.mean(1)
    rms=x.square().mean(1)
    return torch.cat([mu,high,low,rms],1).float()

def residual(x,y,logits):
    # Exact gradient of the marginal loss with respect to additive linear
    # action features. Assign routes with similar directions of improvement.
    mass=logits.masked_fill(~y,-torch.inf).softmax(1)
    diff=mass-logits.softmax(1)
    return torch.bmm(diff[:,None],x[:,:,PURE].float()).squeeze(1)

@torch.inference_mode()
def cache(path,base,store_path,limit=0):
    torch.set_num_threads(1)
    db=sqlite3.connect(store_path)
    db.executescript('''
    create table if not exists header(tag text);
    create table if not exists features(part int,arity int,tag text,n int,x blob,r blob,cpu real,wall real,
                                       primary key(part,arity));
    ''')
    header=digest(repr([version(),sha(base),limit]).encode())
    if not db.execute('select * from header').fetchall():
        with db:db.execute('insert into header values(?)',(header,))
    if db.execute('select tag from header').fetchall()!=[(header,)]:raise ValueError('cache header')
    model=Base(base).net.eval()
    t=time.process_time();w=time.monotonic()
    seen=0;next_print=5000
    for i,n,tag,x,y in stream(path,'fit'):
        if limit and seen>=limit:break
        entry=db.execute('select tag,n from features where part=? and arity=?',(i,n)).fetchone()
        if limit:
            x=x[:limit-seen]
            y=y[:limit-seen]
        seen+=len(x)
        if entry is not None:
            if entry!=(tag,len(x)):raise ValueError('cached rows changed')
            continue
        tic=time.process_time();wall=time.monotonic()
        logits=torch.cat([model(xx,n) for xx in x.split(96)])
        a=moments(x);b=residual(x,y,logits)
        if not torch.isfinite(b).all():raise ArithmeticError('routing gradients')
        with db:
            db.execute('insert into features values(?,?,?,?,?,?,?,?)',(i,n,tag,len(x),a.numpy().tobytes(),
                       b.numpy().tobytes(),time.process_time()-tic,time.monotonic()-wall))
        if seen>=next_print:
            print('gradient',seen,round(time.process_time()-t,2),round(time.monotonic()-w,2),flush=True)
            next_print+=5000
    return db

def invalid():
    return ValueError('invalid routing tree')

class Tree:
    def __init__(self,splits,k):
        self.k=k
        if (not isinstance(k,int) or not 1<=k<=4096 or splits.shape!=(k-1,4)
                or not torch.isfinite(splits).all()):raise invalid()
        self.splits=splits.double().numpy()
        self.root=0 if k>1 else -1
        children=set()
        for i,(col,threshold,lo,hi) in enumerate(self.splits):
            if col!=int(col) or not 0<=col<4*len(PURE):raise invalid()
            for link in (lo,hi):
                if (link!=int(link) or not -k<=link<k-1 or 0<=link<=i or link in children):raise invalid()
                children.add(int(link))
    def __call__(self,q):
        if self.k==1:return np.zeros(len(q),dtype=np.int64)
        z=q.numpy()
        out=np.zeros(len(z),dtype=np.int64)
        while np.any(out>=0):
            i=np.flatnonzero(out>=0)
            col,t,a,b=self.splits[out[i]].T
            out[i]=np.where(z[i,col.astype(np.int64)]<t,a,b)
        return -1-out
    def tensor(self):return torch.from_numpy(self.splits.copy())

def split(q,g,minimum,mode):
    n=len(q)
    if n<2*minimum:return
    x=q-q.mean(0)
    norm=np.einsum('ij,ij->j',x,x)
    if norm.max()<=0:return
    diff=g-g.mean(0)
    if mode=='supervised':
        corr=x.T@diff
        importance=np.square(corr).sum(1)/norm.clip(min=1.e-9)
    elif mode=='spread':importance=norm
    else:raise ValueError('partition type')
    ids=np.argsort(-importance,kind='stable')
    best=None
    for j in ids:
        if norm[j]<=0:continue
        order=np.argsort(q[:,j],kind='stable')
        seq=q[order,j]
        choices=np.flatnonzero(seq[:-1]<seq[1:])+1
        choices=choices[(choices>=minimum)&(choices<=n-minimum)]
        if not len(choices):continue
        k=int(choices[np.argmin(abs(choices*2-n))])
        balance=.5-abs(k/n-.5)
        if mode=='supervised':
            v=diff[order[:k]].sum(0)
            gain=float(v@v)*n/(k*(n-k))
        else:gain=float(norm[j])
        score=(.05+gain)*balance**1.5
        step=(score,balance,-int(j))
        if best is None or step>best[0]:
            threshold=(float(seq[k-1])+float(seq[k]))*.5
            best=step,(int(j),threshold,order[:k],order[k:])
        if balance>=.34 and (mode!='supervised' or j not in ids[:6]):break
    return best[1] if best else None

def grow(q,g,k,mode='supervised',minimum=12):
    if not 1<=k<=4096 or minimum<1 or len(q)<k*minimum:raise ValueError('routing capacity')
    x=q.double().numpy()
    y=g.double().numpy()
    xscale=x.std(0).clip(min=.025)
    if mode=='spread':x=x/xscale
    active=[(-len(x),-1,-1,np.arange(len(x)))]
    body=[];leaves=[]
    def link(p,j,v):
        if p>=0:body[p][j]=v
    while len(body)<k-1:
        if not active:raise ValueError('not enough distinct leaves')
        _,p,pos,idx=heapq.heappop(active)
        decision=split(x[idx],y[idx],minimum,mode)
        if decision is None:
            leaves.append((p,pos,idx))
            continue
        j,t,u,v=decision
        branch=len(body)
        link(p,pos,branch)
        if mode=='spread':t=t*xscale[j]
        body.append([j,t,None,None])
        heapq.heappush(active,(-len(u),branch,2,idx[u]))
        heapq.heappush(active,(-len(v),branch,3,idx[v]))
    leaves+=[(p,j,idx) for _,p,j,idx in active]
    labels=np.zeros(len(x),dtype=np.int64)
    for i,(p,j,idx) in enumerate(sorted(leaves,key=lambda entry:(entry[0],entry[1]))):
        link(p,j,-1-i)
        labels[idx]=i
    router=Tree(torch.tensor(body,dtype=torch.float64).view(-1,4),k)
    if not np.array_equal(router(q),labels):raise ArithmeticError('tree replay')
    return router,labels

def arrays(db):
    keys=StreamManifest()
    desc=[];response=[]
    for i,n,tag,m,q,r in db.execute('select part,arity,tag,n,x,r from features order by part,arity'):
        keys.add(i,n,tag,m)
        desc.append(np.frombuffer(q,np.float32).reshape(m,4*len(PURE)))
        response.append(np.frombuffer(r,np.float32).reshape(m,len(PURE)))
    return torch.from_numpy(np.concatenate(desc)),torch.from_numpy(np.concatenate(response)),keys.key()

class StreamManifest:
    def __init__(self):self.rows=[]
    def add(self,i,n,tag,m):self.rows.append((i,n,tag,m))
    def key(self):return digest(repr(self.rows).encode())

def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    db=cache(args.data,args.base,args.out/'residual.sqlite',args.limit)
    cost=db.execute('select sum(cpu),sum(wall) from features').fetchone()
    t=time.process_time();w=time.monotonic()
    x,g,key=arrays(db)
    db.close()
    for k in args.experts:
        for mode in args.modes:
            tag=dict(kind='switch-routing-v1',source=key,mode=mode,minimum=args.minimum,
                     code=version(),count=k,states=len(x),base=sha(args.base),limit=args.limit)
            dest=args.out/(mode+'-'+str(k)+'.safetensors')
            if dest.exists():
                prev,_=read(dest)
                if any(prev[a]!=v for a,v in tag.items()):raise ValueError('routing cache changed')
                continue
            fit=time.process_time();start=time.monotonic()
            router,labels=grow(x,g,k,mode,args.minimum)
            hist=np.bincount(labels)
            summary=dict(minimum=int(hist.min()),maximum=int(hist.max()),mean=float(hist.mean()))
            tag.update(loads=summary,inputs=cost,build=[time.process_time()-fit,time.monotonic()-start],
                       rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            store(dest,{'routing':router.tensor(),'ids':torch.from_numpy(labels)},tag)
            print(k,mode,summary,cost,tag['build'],flush=True)
    print('tree CPU',time.process_time()-t,time.monotonic()-w,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for a in ('data','base','out'):p.add_argument(a,type=Path)
    p.add_argument('--experts',nargs='+',type=int,default=[1,32,1216])
    p.add_argument('--modes',nargs='+',choices=['supervised','spread'],default=['supervised'])
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--minimum',type=int,default=12)
    main(p.parse_args())
