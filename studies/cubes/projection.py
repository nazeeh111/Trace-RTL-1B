"""Build a state-renaming invariant semantic graph and describe arbitrary cuts.

A node is a pair of prefix classes including self-pairs. There are edges
when both executions read the same symbol or when one prefix is tested on
two fresh symbols. Messages can describe correlations several layers away.
A prospective bit is a query on the pairs it separates and those it joins.
"""
from components import (reconstruct,load,raw,Path,sha,code as compiler,require,Counter,time,
        header,open_db,np,argparse,sqlite3,zlib,json,resource)
from relational import pairs,ints,lru_cache,itertools,norm,full,total,possibilities
from recourse import pack,unpack
from collections import defaultdict


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


@lru_cache(64)
def ids(m):return {x:i for i,x in enumerate((*pairs(m),*((j,j) for j in range(m))))}


@lru_cache(16)
def variants(m,partial=True):
    require(1<=m<=9,'predicate window')
    if not partial:return tuple(total(m,x) for x in possibilities(m))
    # Enumerate the ternary hypotheses by union domain then zero mask.
    result=[]
    for subset in range(1,1<<m):
        z=(subset-1)&subset
        while z:
            if z<subset^z:result.append((z,subset^z))
            z=(z-1)&subset
    require(len(result)==(3**m-2**(m+1)+1)//2,'partial predicate count')
    return tuple(result)


def changes(t,x,y):
    return sum(((mask>>x)^(mask>>y))&1 for mask in t.values)


def topology(chain):
    rows=[]
    src=[]
    dest=[]
    features=[]
    idx=[]
    for i,m in enumerate(chain.sizes):
        start=len(rows)
        idx.append(start)
        for j,k in ids(m):
            rows.append([m/8.,float(j==k),float(not i),float(i==len(chain.stages))])
    for i,t in enumerate(chain.stages):
        left,right=ids(t.count),ids(t.following)
        width=t.alphabet
        outputs=len(t.values)
        for j,k in left:
            node=idx[i]+left[j,k]
            for a in range(width):
                for b in (range(a,width) if j==k else (a,)):
                    x=j*width+a
                    y=k*width+b
                    q=t.destinations[x]
                    r=t.destinations[y]
                    d=changes(t,x,y)
                    src.append(node)
                    dest.append(idx[i+1]+right[min(q,r),max(q,r)])
                    features.append((float(a==b),float(j==k),float(q==r),(a^b).bit_count()/t.n,
                       float(d>0),d/max(1,outputs),min(1.,outputs/3.),t.n/3.))
    x=np.array(rows,np.float32)
    edge=np.array(features,np.float32)
    source,dst=ints(src),ints(dest)
    # All counts are intrinsic to the relation. They do not depend
    # on the number of candidate predicates generated for training.
    stats=[]
    for which in (source,dst):
        n=np.bincount(which,minlength=len(x))
        stats.append(np.log1p(n)/4.)
        for k in (0,1,2,3,4,5,6,7):
            stats.append(np.bincount(which,weights=edge[:,k],minlength=len(x))/np.maximum(1,n))
    return dict(x=np.concatenate([x,np.stack(stats,1)],1).astype(np.float32),edge=edge,src=source,dst=dst,
                state=ints(chain.sizes),positions=ints(idx))


def labels(words,m):
    masks=ints(words)
    alphabet=1<<np.arange(m,dtype=np.int32)
    return ((masks[:,1:2]&alphabet)!=0).astype(np.int8)-((masks[:,:1]&alphabet)!=0).astype(np.int8)


def describe(words,t,u):
    m=t.following
    w=labels(words,m)
    live=w!=0
    a=(w==1).sum(1)
    b=(w==-1).sum(1)
    size=a+b
    stats=[a*0.+m/8.,t.count/8.+a*0.,u.following/8.+a*0.,np.maximum(a,b)/m,np.minimum(a,b)/m,
           size/m,size==m,np.minimum(a,b)==1,2*np.minimum(a,b)==size]
    target=w[:,ints(t.destinations)].reshape(len(w),t.count,t.alphabet)
    # An indeterminate entry is compatible with either value.
    for axis in (1,2):
        lo=target.min(axis)
        hi=target.max(axis)
        stats.extend([(hi-lo==2).mean(1),(hi==lo).mean(1),
                      ((lo<0)&(hi>0)).any(1),((lo==0)&(hi==0)).mean(1)])
    fraction=(target==0).mean((1,2))
    stats.extend([fraction,abs(target.mean((1,2)))])
    # For a fixed symbol, could a single wire implement an output,
    # or can this wire pass through the stage without changing?
    agreement=np.zeros(len(w))
    exact=agreement.copy()
    constraints=[]
    for j in range(u.alphabet):
        for v in u.values:
            values=np.array([1 if v>>(q*u.alphabet+j)&1 else -1 for q in range(m)])
            constraints.append(values)
    if constraints:
        corr=np.abs(w.astype(np.int32)@np.stack(constraints,1))
        agreement=corr.max(1)/size
        exact=(corr==size[:,None]).mean(1)
    stats.extend([agreement,exact,float(bool(constraints))+a*0.])
    after=np.array(u.destinations).reshape(m,-1)
    # Pairs identified by the next step, with the same symbol and with
    # arbitrary symbols. Their relation to a proposed cut is observable.
    left,right=map(ints,zip(*pairs(m)))
    merge=after[left]==after[right]
    hit=(after[left,:,None]==after[right,None,:]).any((1,2))
    cross=w[:,left]*w[:,right]
    for cond in (cross<0,cross>0):
        d=np.maximum(cond.sum(1),1)
        stats.extend([cond.mean(1),cond@merge.mean(1)/d,(cond&hit).sum(1)/d])
    return np.stack(stats,1).astype(np.float32),cross


NODE=22
EDGE=8
PRED=28


def queries(chain,graph,options):
    words=[]
    semantics=[]
    cuts=[]
    ixs=[]
    qs=[]
    signs=[]
    lengths=[0]
    for i,t in enumerate(chain.stages):
        m=t.following
        labels=options[i+1]
        if not labels:
            lengths.append(len(words))
            continue
        require(i+1<len(chain.stages) and m>=2,'intermediate query')
        attrs,paired=describe(labels,t,chain.stages[i+1])
        x,y=np.nonzero(paired)
        ixs.append(y+graph['positions'][i+1])
        qs.append(x+len(words))
        signs.append((paired[x,y]<0).astype(np.int32))
        words.extend(labels)
        semantics.append(attrs)
        cuts.extend([i+1]*len(labels))
        lengths.append(len(words))
    require(len(words)>0,'no decisions')
    h=np.vstack(semantics)
    require(h.shape==(len(words),PRED) and graph['x'].shape[1]==NODE and graph['edge'].shape[1]==EDGE,
            'representation shape '+str(h.shape))
    return dict(sign=ints(np.concatenate(signs)),wire=ints(np.concatenate(qs)),nodes=ints(np.concatenate(ixs)),
                tests=h,words=ints(words),at=ints(cuts),offset=ints(lengths))


def queries_for_training(c,record):
    options=[]
    pos=0
    member=[]
    parent=[]
    charges=[]
    blocks=[]
    for i,level in enumerate(record['menus']):
        values=sorted({tuple(bit) for code in level for bit in code})
        where={v:j+pos for j,v in enumerate(values)}
        if c.sizes[i]>=3:
            for k,v in enumerate(level):
                member.extend(where[tuple(bit)] for bit in v)
                parent.extend([len(blocks)]*len(v))
                blocks.append(i)
                charges.append([record[q][i][k] for q in ('future','now','prefix')])
        options.append(values)
        pos+=len(values)
    graph=topology(c)
    graph.update(queries(c,graph,options))
    graph.update(block=ints(blocks),member=ints(member),plan=ints(parent),regrets=np.array(charges,np.float32))
    return graph


def new_queries(c,allow=True):
    graph=topology(c)
    graph.update(queries(c,graph,[variants(m,allow) for m in c.sizes]))
    return graph


def settings(book,prices):return dict(manifest=sha(raw(book)),version=code(),teacher=header(prices))


def build(a):
    def get(db,key):
        z=db.execute('select data from cases where part=? and idx=? and key=?',key).fetchone()
        require(z,'missing price table '+str(key[:2]))
        return json.loads(zlib.decompress(z[0]))
    book=load(a.book)
    db=open_db(a.teacher)
    cfg=settings(book,db)
    require(cfg['teacher']['manifest']==cfg['manifest'] and cfg['teacher']['version']==compiler(),'source')
    d=open_db(a.out,cfg)
    for part in a.part:
        report=Counter()
        for i,row in enumerate(book['parts'][part][:a.end]):
            key=(part,i,row['digest'])
            q=d.execute('select data,cpu,wall from cases where part=? and idx=? and key=?',key).fetchone()
            if q:
                buf,cpu,wall=q
                graph=unpack(buf)
            else:
                if a.available and not db.execute('select 1 from cases where part=? and idx=? and key=?',key).fetchone():break
                tic=time.process_time()
                start=time.monotonic()
                graph=queries_for_training(reconstruct(row),get(db,key))
                buf=pack(graph)
                cpu=time.process_time()-tic
                wall=time.monotonic()-start
                with d:d.execute('insert into cases values(?,?,?,?,?,?)',(*key,buf,cpu,wall))
            report.update(n=1,cpu=cpu,wall=wall,edges=len(graph['src']),queries=len(graph['tests']),
                        nodes=len(graph['x']),items=len(graph['wire']),bytes=len(buf))
            if report['n'] in (1,10) or report['n']%200==0:print(part,i,dict(report),flush=True)
        print('part',part,dict(report),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','teacher','out'):p.add_argument(k,type=Path)
    p.add_argument('--part',choices=['train','selection'],nargs='+',default=['selection','train'])
    p.add_argument('--end',type=int,default=10000)
    p.add_argument('--available',action='store_true')
    build(p.parse_args())

