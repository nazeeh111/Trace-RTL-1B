"""Build and audit the same intervention bank consumed by all treatments."""
from prior_bank import (torch,np,check,sha,Counter,encode,Path,population,load,reader,
                        hashlib,sqlite3,json,zlib,time,resource,argparse)
from rebranch import branch,audit,code as behavior
from afterstate import construct,CANDIDATES,D,code as encoder
from bucket import code as dispatch


def code():
    return sha(Path(__file__).read_bytes()+(behavior()+encoder()+dispatch()).encode())


def validate(data,stats,rows):
    outputs=json.loads(zlib.decompress(data))
    check(len(outputs)==len(rows)==stats['rows'] and sum(map(len,outputs))==stats['branches'],'rows')
    check(stats['solved']==sum(v[1] is not None for row in outputs for v in row),'solution count')
    return outputs


def matrices(features,codes,records,rows):
    """Return the ranked menu, nominal price and eligibility of each action."""
    size=(len(rows),CANDIDATES)
    inp=np.frombuffer(zlib.decompress(features),'<f2').reshape(*size,D)
    keys=np.frombuffer(zlib.decompress(codes),'<i4').reshape(size)
    check(np.isfinite(inp).all(),'nonfinite')
    price=np.full(size,-1,np.int16)
    target=np.zeros(size,bool)
    val=np.zeros(len(rows),bool)
    for j,(record,row) in enumerate(zip(records,rows,strict=True)):
        val[j]=row[1]
        check(list(keys[j][keys[j]>=0])==[v[0] for v in record],'choice set')
        for i,(idx,program,value) in enumerate(record):
            check((program is None)==(value is None) and (value is None or 0<=value<=255),'charge')
            target[j,i]=idx in row[3]
            price[j,i]=value if value is not None else 255
    return inp,keys,price,target,val


def saved(row):
    n,i,stamp,feat,codes,data,metrics,digest,spent,elapsed=row
    check(sha(stamp.encode()+feat+codes+data+metrics)==digest and spent>=0 and elapsed>=0,
          'corrupt feedback checkpoint')
    return n,i,stamp,feat,codes,data,json.loads(metrics),digest,spent,elapsed


def load_blocks(path,groups,meta):
    db=sqlite3.connect('file:'+str(path.resolve())+'?mode=ro',uri=True)
    spec=json.loads(db.execute('select config from settings').fetchone()[0])
    check(spec['code']==code() and spec['source']==meta,'incompatible feedback source')
    seen=0
    for block in db.execute('select * from records order by width,pos'):
        n,i,_,f,c,blob,s,h,_,_=saved(block)
        rows=groups[n][i:i+s['rows']]
        z=validate(blob,s,rows)
        yield n,i,rows,matrices(f,c,z,rows),h
        seen+=len(rows)
    check(seen==meta['n'],'incomplete feedback bank')
    db.close()


def main(a):
    t=time.process_time()
    wt=time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(0<=a.lane<a.lanes,'worker number')
    groups,source=population(a.data,a.oracle,a.limit)
    model,meta=load('joint',a.joint)
    prior=sqlite3.connect('file:'+str(a.bank.resolve())+'?mode=ro',uri=True)
    scored=json.loads(prior.execute('select spec from config').fetchone()[0])
    check(scored['compact']==meta and scored.get('grouped') in (None,dispatch()),'changed behavior')
    prior.close()
    cfg=encode(dict(source=source,network=meta,bank=scored,code=code()))
    db=sqlite3.connect(a.out,timeout=120)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists settings(config blob primary key);
    create table if not exists records(width int,pos int,prior text,features blob,menu blob,
                 outcomes blob,stats blob,digest text,cpu real,wall real,primary key(width,pos));
    ''')
    db.execute('insert or ignore into settings values (?)',(cfg,))
    check(db.execute('select config from settings').fetchall()==[(cfg,)],'wrong table')
    db.commit()
    total=Counter()
    cost=elapsed=0.
    digest=hashlib.sha256(cfg)
    for ix,(n,i,rows,scores,stamp) in enumerate(reader(a.bank,groups,source)):
        if ix%a.lanes!=a.lane:continue
        saved_row=db.execute('select * from records where width=? and pos=?',(n,i)).fetchone()
        if saved_row is None:
            check(not a.audit,'incomplete bank')
            tick=time.process_time()
            clock=time.monotonic()
            inp,keys=construct([(row[0].inputs,row[0]) for row in rows],scores,model.model)
            feat=zlib.compress(inp.tobytes(),3)
            codes=zlib.compress(keys.astype('<i4').tobytes(),3)
            out,stats=branch(rows,scores,model)
            body=zlib.compress(encode(out),3)
            stats=encode(stats)
            checksum=sha(stamp.encode()+feat+codes+body+stats)
            saved_row=(n,i,stamp,feat,codes,body,stats,checksum,time.process_time()-tick,time.monotonic()-clock)
            db.execute('insert into records values (?,?,?,?,?,?,?,?,?,?)',saved_row)
            db.commit()
        _,_,src,f,c,body,stats,checksum,seconds,real=saved(saved_row)
        check(stamp==src,'prior changed')
        outcomes=validate(body,stats,rows)
        x,ids,price,targets,val=matrices(f,c,outcomes,rows)
        if a.audit:
            audit(rows,scores,outcomes)
            compare,menu=construct([(row[0].inputs,row[0]) for row in rows],scores,model.model)
            check(np.array_equal(compare,x) and np.array_equal(menu,ids),'encoder changed')
        digest.update(checksum.encode())
        total.update(stats)
        total['listed_teacher']+=int(targets.any(1).sum())
        cost+=seconds
        elapsed+=real
        print(ix,n,total['rows'],total['branches'],total['lower'],total['rescue'],round(cost,3),flush=True)
        if ix==a.until:return
    db.close()
    print('finished',digest.hexdigest(),dict(total),cost,elapsed,time.process_time()-t,
          time.monotonic()-wt,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','oracle','bank','joint','out'):parser.add_argument(key,type=Path)
    for key,v in dict(limit=61976,lanes=1,lane=0,until=-1).items():
        parser.add_argument('--'+key,type=int,default=v)
    parser.add_argument('--audit',action='store_true')
    main(parser.parse_args())
