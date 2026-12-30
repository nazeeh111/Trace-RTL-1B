"""Price a generated word at its physical boundaries.

Group gates by the last operand bit in their transitive fanin.
Bucket zero contains only decoder logic. A two-pass learned path
sweep estimates marginal delay sensitivity of each bucket. All inputs
are derived before any new ABC or OpenROAD invocation.
"""
from silhouette import (Path,torch,read,training,db_open,fetch,sha,raw,cpu,require,np,unpack,Domain,
                      json,zlib,validate,make,stamp,Counter,argparse,restore_words,sys)
from crossing import code as constructor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'arrival'))
from timing_net import load,HEADS,code as paths
from pathgrad import features,pack
import io
import sqlite3
import resource
from collections import defaultdict
WEIGHT=HERE.parent/'whole/results/weights/timing.safetensors'


def code():return sha(Path(__file__).read_bytes()+(constructor()+paths()).encode())


def locate(g):
    n=len(g.gates)
    w=len(g.out)
    m=g.n-2*w
    require(1<=m<=9 and 2<=w<=64,'word boundary')
    support=[0]*(1+m)+[1<<j for j in range(w)]*2
    control=[0]+[1<<j for j in range(m)]+[0]*(2*w)
    p=np.zeros((n,10),np.float32)
    for i,(a,b) in enumerate(g.gates[1+g.n:],1+g.n):
        lo,hi=support[a>>1],support[b>>1]
        s=lo|hi
        c=control[a>>1]|control[b>>1]
        support.append(s)
        control.append(c)
        width=s.bit_length()-(s&-s).bit_length()+1 if s else 0
        p[i]=[not s,not c,s.bit_count()==1,c.bit_count()/m,s.bit_count()/w,width/w,
              bool(lo and hi and not lo&hi),bool(s and (not lo or not hi)),
              bool(s and lo.bit_length()!=hi.bit_length()),(lo&hi).bit_count()/w]
    idx=np.array([x.bit_length() for x in support],np.int64)
    return p,idx


def bucket(g,x,location,area,delay,critical):
    w=len(g.out)
    n=len(x)
    p,row=location
    require(len(row)==n and max(row)<=w,'bucket assignment')
    u=np.zeros((w+1,n),np.float32)
    u[row,np.arange(n)]=1
    count=u.sum(axis=1)[:,None]
    denom=np.maximum(count,1.)
    total=u@area
    a=np.maximum(1.,np.sum(area,axis=0,keepdims=True))
    weighted=critical*delay
    hot=u@weighted
    q=(np.arange(w+1,dtype=np.float32)[:,None]/w)
    return np.concatenate([count/32.,(q==0).astype(np.float32),q,(q==1).astype(np.float32),
          u@x/denom,u@p/denom,total/16.,total/a,hot,u@delay/denom*20.,u@critical/6.],axis=-1)


def encode(pool,model):
    graphs=[g.prune() for g in pool.values()]
    inputs=[features(g) for g in graphs]
    parts=pack(inputs)
    with torch.enable_grad():
        parts.x.requires_grad_(True)
        y,a,d=model(parts,return_cost=True)
        critical=torch.autograd.grad(y[:,:,1].sum(),d)[0]
    q=y.detach().numpy()
    area=a.detach().numpy()
    delay=d.detach().numpy()
    r=critical.detach().numpy()
    require(q.shape==(len(graphs),4,2) and np.isfinite(q).all() and q.min()>0,'path predictions')
    output={}
    begin=0
    for i,(key,g) in enumerate(zip(pool,graphs,strict=True)):
        x=inputs[i][0]
        end=begin+len(x)
        s=slice(begin,end)
        table=bucket(g,x,locate(g),area[s],delay[s],r[s])
        output[key]=(q[i],table,g.score())
        begin=end
    require(begin==len(parts.x),'graph packing')
    return output



def example(src,record,model):
    pool={}
    order=[]
    for j,draw in enumerate(record['draws']):
        mapping,graphs=restore_words(src,record,j)
        pool.update(graphs)
        order.extend(mapping[k] for k in range(8))
    points=encode(pool,model)
    price,vectors,raw_scores=zip(*(points[h] for h in order),strict=True)
    labels=[record['measurements'][h] for h in order]
    y=np.array([[r['area'],2.-r['slack']] if 'area' in r else [-1.,-1.] for r in labels],np.float32)
    data=dict(x=np.stack(vectors),base=np.stack(price),score=np.asarray(raw_scores,np.float32),
        labels=y,identity=np.array([np.frombuffer(bytes.fromhex(h),np.uint8) for h in order]))
    require(np.isfinite(data['x']).all() and (data['base']>0).all(),'features')
    buf=io.BytesIO()
    np.savez_compressed(buf,**data)
    return buf.getvalue(),data


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model,meta=load(a.model,'dequant' if a.dequant else 'auto')
    source=db_open(a.data)
    cfg=json.loads(source.execute('select config from header').fetchone()[0])
    require(cfg['code']==constructor() and cfg['data']==sha(raw(read(a.book))) and cfg['tools']==stamp(),
            'invalid labels')
    setup=dict(root=cfg,model=sha(a.model.read_bytes()),code=code(),dequant=a.dequant)
    d=sqlite3.connect(a.out,timeout=90)
    d.executescript('''
        pragma journal_mode=wal;
        create table if not exists meta(idx int primary key,settings blob);
        create table if not exists examples(idx int primary key,parent text unique,family text,
                            labels text,body blob,cpu real);
    ''')
    with d:d.execute('insert or ignore into meta values(0,?)',(raw(setup),))
    require(d.execute('select settings from meta where idx=0').fetchone()[0]==raw(setup),'different features')
    roots=training(a.src,a.book,a.end)
    print('configuration',sha(raw(setup)),meta['precision'],HEADS,flush=True)
    total=Counter()
    for j in range(a.end):
        data=roots[j]
        key=data[0]['digest'],'train',j
        r=fetch(source,key)
        require(r,'missing label '+str(j))
        digest=sha(raw(r))
        old=d.execute('select parent,labels,cpu from examples where idx=?',(j,)).fetchone()
        if old:
            require(old[:2]==(key[0],digest),'changed example')
            time=old[2]
        else:
            t=cpu()
            blob,state=example(data,r,model)
            time=cpu()-t
            if j==0:print('vectors',state['x'].shape,state['base'][0],state['labels'][0],flush=True)
            with d:d.execute('insert into examples values(?,?,?,?,?,?)',
                             (j,key[0],data[0]['family'],digest,blob,time))
        total.update(cpu=time,parents=1,words=len(r['measurements']))
        if j<=1 or j%8==7:print(j,dict(total),resource.getrusage(0).ru_maxrss,flush=True)
    print('complete',dict(total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','src','data','out'):p.add_argument(k,type=Path)
    p.add_argument('--model',type=Path,default=WEIGHT)
    p.add_argument('--end',type=int,default=24)
    p.add_argument('--dequant',action='store_true')
    run(p.parse_args())

