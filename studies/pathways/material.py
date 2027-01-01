"""Tensorize the aligned data, preserving parent IDs and teacher alternatives."""
from embeddings import (Path,sha,raw,check,task,np,cpu,resource,Counter,defaultdict,freeze,
           Problem,argparse,json,sqlite3,zlib,initialize,obtain,digest,torch,prepared,
           blocks,decode,io)
import embeddings
import design
from design import K
import random


def code():return sha(Path(__file__).read_bytes()+embeddings.code().encode()+raw(K))


def bits(values,m):
    size=(m+7)//8
    b=b''.join(v.to_bytes(size,'little') for v in values)
    return np.unpackbits(np.frombuffer(b,dtype='u1').reshape(-1,size),axis=1,bitorder='little')[:,:m]


def targets(items,sig):
    # All three labels come from the same set and see the same successes.
    # Select by measured parent area, by first submission, or by a fixed
    # permutation of prices that preserves the per-state empirical marginal.
    area=[entry[2] for entry in items]
    shuffled=area.copy()
    random.Random(int(sig[-16:],16)).shuffle(shuffled)
    index=[area.index(min(area)),0,shuffled.index(min(shuffled))]
    signals=[items[j][1] for j in index]
    counts=[len(g) for g in signals]
    check(max(counts)<=K and min(area)>=0,'hidden capacity')
    return counts,[[*v,*([(0,0)]*(K-len(v)))] for v in signals],index


def samples(m,entries):
    x=[];y=[];c=[];values=[];features=[];rank=[];ids=[];parent=[];flags=[];choice=[]
    for (i,(sig,root,t,inputs,allowed,items)),z,r in entries:
        counts,v,idx=targets(items,sig)
        flags.append([i,i//8%5==4,t,len(items)])
        x.extend(inputs);y.extend(allowed)
        c.append(counts);values.extend(q for block in v for pair in block for q in pair)
        ids.append(sig);parent.append(root)
        features.append(z);rank.append(r);choice.append(idx)
    b=len(entries)
    buf=io.BytesIO()
    np.savez(buf,x=bits(x,m).reshape(b,-1,m),y=bits(y,m).reshape(b,4,m),
             teacher=bits(values,m).reshape(b,3,K,2,m),count=np.array(c,dtype='u1'),
             flags=np.array(flags,dtype='<i4'),z=np.stack(features),rank=np.stack(rank),
             ids=np.array(ids,dtype='S64'),parent=np.array(parent,dtype='S64'),
             choice=np.array(choice,dtype='<i4'))
    return zlib.compress(buf.getvalue(),2)


def metadata(db):return json.loads(db.execute('select body from config where i=0').fetchone()[0])


def open_db(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)


def build(a):
    freeze()
    start=cpu()
    archive=open_db(a.features)
    settings=metadata(archive)
    check(embeddings.accepted(settings) and settings['restrict']==0,'feature source')
    questions,h=prepared(a.input)
    check(h==settings['labels'],'task archive')
    config=dict(teacher=h,model=settings['actor'],source=code(),features=digest(archive))
    output=initialize(a.dest,config)
    print('plan',sha(raw(config)),{n:len(v) for n,v in questions.items()},flush=True)
    total=0
    count=0
    for n,group in sorted(questions.items()):
        by=defaultdict(list)
        for k,rows in blocks({n:group}):
            stamp,blob=archive.execute('select digest,body from batches where i=?',(k,)).fetchone()
            z,rank,r,_=decode(blob,stamp,rows)
            for row,f,u in zip(rows,z,rank,strict=True):
                m=task(row[1][3:5])[1].mask.bit_length()
                by[m].append((row,f,u))
        for m,entries in sorted(by.items()):
            key=n*1000+m
            rec=output.execute('select digest,body from batches where i=?',(key,)).fetchone()
            if rec:
                stamp,blob=rec
                check(stamp==sha(blob),'corrupt block')
            else:
                blob=samples(m,entries)
                with output:output.execute('insert into batches values(?,?,?)',(key,sha(blob),blob))
            total+=len(blob)
            count+=len(entries)
        group.clear()
        print(n,count,total,round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)
    print('tensors',digest(output),count,total,round(cpu()-start,3),resource.getrusage(0).ru_maxrss)
    output.close()
    archive.close()


class Dataset:
    def __init__(self,path):
        source=open_db(path)
        meta=metadata(source)
        check(meta['source']==code(),'tensor code')
        self.key=digest(source)
        self.meta=meta
        self.records=[]
        totals=Counter()
        parents=[set(),set()]
        signatures=set()
        for key,h,b in source.execute('select i,digest,body from batches order by i'):
            n,m=divmod(key,1000)
            check(sha(b)==h and 2<=n<=12 and 4<=m<=256,'bad tensor block')
            with np.load(io.BytesIO(zlib.decompress(b)),allow_pickle=False) as data:
                ids=data['ids']
                size=len(ids)
                c,indices=data['count'],data['choice']
                flags=data['flags']
                fit=flags[:,1]==0
                check(all(not q in signatures for q in ids) and len(set(ids))==size,'duplicate state')
                signatures.update(ids)
                parent=data['parent']
                for role,mask in enumerate([fit,~fit]):parents[role].update(parent[mask])
                totals.update(n=size,fit=int(fit.sum()),dev=int((~fit).sum()),
                      first_diff=int((indices[:,0]!=indices[:,1]).sum()),
                      shuffled_diff=int((indices[:,0]!=indices[:,2]).sum()),
                      roots=int((flags[:,2]==0).sum()))
                x,y,z,rank,teacher=[data[k] for k in ('x','y','z','rank','teacher')]
                check(x.shape==(size,n,m) and y.shape==(size,4,m) and z.shape==(size,2*n,48)
                      and rank.shape==(size,n*(n-1)*10) and teacher.shape==(size,3,K,2,m) and
                      c.shape==(size,3) and c.max()<=K and np.isfinite(z).all() and
                      rank.min()>=-4096 and rank.max()<=0 and (y.sum(1)>0).all(),'tensor format')
                tensors=tuple(torch.from_numpy(v) for v in (x,y,z,rank,teacher,c,flags))
                self.records.append((flags,tensors))
        source.close()
        check(not parents[0].intersection(parents[1]) and totals['fit'] and totals['dev'],'source split')
        self.summary={**totals,'fit_parents':len(parents[0]),'dev_parents':len(parents[1])}

    def schedule(self,batch,seed,dev=False,root=False):
        rng=np.random.Generator(np.random.PCG64(seed))
        seq=[]
        for key,(flags,_) in enumerate(self.records):
            eligible=(flags[:,1]==int(dev))
            if root:eligible&=flags[:,2]==0
            ix=np.flatnonzero(eligible)
            if not dev:rng.shuffle(ix)
            for i in range(0,len(ix),batch):
                seq.append((key,torch.from_numpy(ix[i:i+batch])))
        if not dev:rng.shuffle(seq)
        return seq

    def batch(self,key,ix,arm):
        _,ts=self.records[key]
        x,y,z,rank,teacher,c,flags=[v.index_select(0,ix) for v in ts]
        a=teacher[:,arm].float()
        return (x.transpose(1,2).float().mul_(2).sub_(1),y.transpose(1,2).float().mul_(2).sub_(1),
                z,rank),(a[:,:,0]*2-1,a[:,:,1],c[:,arm].int()),flags


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('input','features','dest'):ap.add_argument(arg,type=Path)
    a=ap.parse_args()
    build(a)
    obj=Dataset(a.dest)
    print('summary',obj.key,obj.summary,resource.getrusage(0).ru_maxrss,flush=True)
