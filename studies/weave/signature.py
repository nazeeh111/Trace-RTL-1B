"""Value-model input for a *partial* gate construction.

Run the exact preimage and deterministic completion first. Inspect the
unlowered truth functions, output demands, scalar decode boundary,
and suffix action order. No timing, gate counts from compiled circuits,
hand classification of the opcode or observations of unchosen actions
are included. A gate can increase its own price and still lower the
price of the unbuilt terminals, or make two of them identical.
"""
from program import (Task,Relation,GATES,load,restore,np,Path,library,raw,sha,require,
        lru_cache,random,Counter,cpu,time,argparse,db_open,json,zlib,resource,STYLES,
        semantic,code as domain)
from consequence import source,fetch
from rollout import options
import base64


def code():return sha(Path(__file__).read_bytes()+domain().encode())


@lru_cache(None)
def instruction():
    # Columns are source indices into (p,v,z,a,b,scalar). A no-op in
    # a padded suffix is the XOR of a signal with a constant zero.
    ids=np.zeros((len(GATES)+1,6),np.int32)
    shape=np.zeros((len(GATES)+1,32),np.float32)
    for j,g in enumerate(GATES):
        ids[j,0]=g.out
        ids[j,1:1+len(g.args)]=g.args
        ids[j,4]=g.neg
        kind=['land','lor','xor','mux'].index(g.op)
        ids[j,5]=kind
        shape[j,g.out]=1
        for i,s in enumerate(g.args):
            shape[j,3+6*i+s]=1
            shape[j,21+i]=(g.neg>>i)&1
        shape[j,24+kind]=1
        shape[j,28:]=(g.cost/7.,float(g.alternatives==2),len(g.args)-2,1.)
    ids[-1]=(0,0,5,0,0,2)
    return ids,shape


@lru_cache(None)
def costs(lib):return np.frombuffer(lib.cost,np.uint8)


def hist(labels):
    # Sum instead of boolean indexing when repeated modes alias.
    count=labels.shape[1]
    return np.bincount((labels+np.arange(len(labels))[:,None]*16).ravel(),
             minlength=len(labels)*16).reshape(-1,16).astype(np.float32)/count


def column(lib,labels):
    h=hist(labels)
    mask=(h>0).astype(np.uint32)@(1<<np.arange(16,dtype=np.uint32))
    price=costs(lib)[mask].astype(np.float32)/21.
    # Smoothness on opcode cube edges, independent of control order.
    q=np.arange(labels.shape[1])
    flips=[]
    for j in range(labels.shape[1].bit_length()-1):
        flips.append(np.mean(labels!=labels[:,q^(1<<j)],axis=1))
    edges=np.stack(flips,1)
    stats=np.stack((price,(h>0).mean(1),h.max(1),np.sum(h*h,1),
            edges.mean(1),edges.min(1),edges.max(1),np.mean(edges!=0,1)),1)
    return np.concatenate([h,(h>0).astype(np.float32),stats],axis=1).astype(np.float32)


def relations(table):
    out=[]
    for a,b in ((0,1),(1,2),(0,2)):
        x,y=table[:,a],table[:,b]
        out.extend(((x==y).mean(1),(x==(15^y)).mean(1),((x&~y)==0).mean(1),
                    ((y&~x)==0).mean(1),(x==y).all(1),(x==(y^15)).all(1)))
    return np.stack(out,1).astype(np.float32)


def oracle(task,width,sequences,y,side,maxdepth=4):
    b=len(sequences)
    require(b==len(y)==len(side) and (y[:,0]>=0).all(),'only live states')
    rel=task.rel
    lib=task.lib
    horizon=np.array([len(path) for path in sequences],np.int32)
    require(horizon.max()<=maxdepth,'path')
    ids,shapes=instruction()
    gates=np.full((b,maxdepth),len(GATES),np.int32)
    for j,path in enumerate(sequences):gates[j,:len(path)]=path
    positions=np.arange(b)
    terminals=y[:,18::2][:,rel.indices]
    chosen=y[:,19::2][:,rel.indices]
    table=np.zeros((b,6,1<<rel.m),np.int32)
    table[:,3]=10
    table[:,4]=12
    for j in range(3):table[:,j]=(terminals>>(j*4))&15
    signals=[column(lib,table[:,i]) for i in range(3)]
    initial=relations(table)
    controls=[]
    for j in reversed(range(maxdepth)):
        op=ids[gates[:,j]]
        control=((chosen>>(2+j))&1)*15
        table[:,5]=control
        controls.append(column(lib,control)[:,-8:])
        a,b_,c=[table[positions,op[:,i+1]]^(((op[:,4:5]>>i)&1)*15) for i in range(3)]
        k=op[:,5:6]
        result=np.where(k==3,(a&c)|(~a&b_),np.where(k==2,a^b_,np.where(k==1,a|b_,a&b_)))
        table[positions,op[:,0]]=result
    outputs=[column(lib,table[:,j]) for j in range(3)]
    top=relations(table)
    given=np.tile(np.array([width/32.,rel.m/5.,rel.n/10.,
                    *(float(rel.style==v) for v in STYLES)],np.float32),(b,1))
    phase=(chosen&1).astype(np.int32)
    start=phase^np.array([r.origin for r in rel.values],np.int32)
    inputs=np.stack((horizon/maxdepth,phase.mean(1),start.mean(1),
             (start==start[:,:1]).all(1),np.mean((chosen&2)!=0,axis=1)),1)
    features=np.concatenate([given,inputs,y[:,:3]/40.,y[:,6:9]/21.,
         y[:,12:18]/40.,side,initial,top,*signals,*outputs,*controls,shapes[gates].reshape(b,-1)],1)
    require(features.shape==(b,315+40*maxdepth),'feature width '+str(features.shape))
    return features.astype(np.float32),table[:,:3]


def profile(task,width,paths):
    y,x=task.run(paths)
    return oracle(task,width,paths,y,x)[0]


def settings(cfg):return dict(traces=cfg,engine=code(),dim=475)


def collect(a):
    book=load(a.book)
    lib=library()
    cfg,d=source(book,a.traces)
    dest=db_open(a.out,settings(cfg))
    stats=Counter()
    for i,r in enumerate(book['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        key=r['digest'],'train',i
        old=fetch(dest,key)
        t=cpu()
        record=fetch(d,key)
        require(record and record['seal']==sha(raw(record['data'])),'missing data '+str(i))
        info=record['data']
        if old and not a.check:
            require(old['seal']==record['seal'],'wrong labels')
            continue
        rel=Relation(restore(r),options(r))
        task=Task(rel,lib)
        paths=[tuple(v['gates']) for v in info['paths']]
        y,x=task.run(paths)
        for row,entry in zip(y,info['paths'],strict=True):
            require(sha(raw(row.tolist()))==entry['spec'],'wrong gate completion')
        f,out=oracle(task,r['width'],paths,y,x)
        if a.check or i<72:
            for j,path in enumerate(paths):
                block=task.lower(path,y[j])
                for k,col in enumerate(block.cols):
                    require(tuple(out[j,k])==semantic(col,2,rel.m),'wrong simulated terminal')
        pack=base64.b64encode(f.astype('<f2').tobytes()).decode()
        v=dict(seal=record['seal'],features=pack,rows=len(paths))
        if old:require(old==v,'other signals')
        else:
            with dest:dest.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),3)))
        stats.update(n=1,programs=len(paths),time=cpu()-t)
        if stats['n'] in (1,4,12) or stats['n']%256==0:print(i,dict(stats),flush=True)
    print('total',dict(stats),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('book','traces','out'):p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    for k,v in dict(start=0,end=1024,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())

