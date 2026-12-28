"""Circuit-only features and measured counterfactual labels.

Pairs of circuits come from the same parent. Reconstruct and verify
the graph for every observed treatment. Save transient features in an
indexed file, separately from implementation labels. No names, digests,
control modes, path tags or measured features are neural inputs.
"""
from basis import (np,C,lru_cache,load,library,cpu,sha,raw,require,Path,argparse,
              db_open,Counter,zlib,json,resource,equivalence,time)
import experiments,chunks,consequences,buildouts,sqlite3


def code():
    p=Path(__file__)
    return sha(p.read_bytes()+p.with_name('signals.cpp').read_bytes()+
               (experiments.code()+chunks.code()+consequences.code()).encode())


@lru_cache(None)
def extractor():
    f=C.CDLL(str(Path(__file__).with_name('_signals.so'))).signals
    f.argtypes=[C.c_int]*3+[C.c_void_p]*3
    f.restype=C.c_int
    return f


def features(g):
    gates=np.asarray(g.gates[g.n+1:],dtype=np.int32,order='C')
    ports=np.asarray(g.out,dtype=np.int32,order='C')
    fields=np.zeros((len(gates),48),np.uint8)
    if len(gates):require(gates.shape==(len(gates),2),'gates')
    require(ports.ndim==1 and len(ports)>0,'outputs')
    got=extractor()(g.n,len(gates),len(ports),*(x.ctypes.data for x in (gates,ports,fields)))
    require(got==len(gates) and not fields[:,31].any(),'invalid AIG '+str(got))
    require(np.all(fields[:,:3].sum(1)==1),'type')
    return fields


def expand(r,cfg,lib,v,trace,idx):
    if cfg['kind']=='exchange':
        pool=experiments.rebuild(r,v)
        require(equivalence(r,pool)==v['nodes'],'crossing')
    elif cfg['kind']=='interval':
        pool=chunks.rebuild(r,v)
    else:
        paths=buildouts.entry(trace,r,idx)
        actions,pool=consequences.generate(r,paths,lib,argparse.Namespace(**cfg['source']))
        require(v['seal']==sha(raw(actions)) and v['nodes']==equivalence(r,pool),'replay')
    return pool


def open_db(path,cfg=None):
    if cfg is not None:
        q=sqlite3.connect(path,timeout=60)
        q.executescript("""
        pragma journal_mode=WAL;
        create table if not exists protocol(idx integer primary key,info blob);
        create table if not exists examples(idx integer primary key,parent text unique,labels blob,patterns blob);
        """)
        with q:q.execute('insert or ignore into protocol values(0,?)',(raw(cfg),))
        require(q.execute('select info from protocol where idx=0').fetchone()[0]==raw(cfg),'wrong cache')
        return q
    return sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True,timeout=60)


def get_source(a,b):
    source=db_open(a.records)
    cfg=buildouts.params(source)
    trace=None
    if a.kind=='interval':expect=chunks.config(b,cfg['samples'])
    elif a.kind=='exchange':expect=experiments.setup(b)
    else:
        trace=db_open(a.trace)
        tag=buildouts.params(trace)
        require(tag==consequences.cfg(b,argparse.Namespace(**tag)),'trace')
        expect=consequences.configuration(b,argparse.Namespace(**cfg),tag)
    require(expect==cfg,'changed sources')
    return dict(version=code(),kind=a.kind,source=cfg),source,trace


def collect(a):
    b=load(a.book)
    lib=library()
    cfg,data,src=get_source(a,b)
    out=open_db(a.output,cfg)
    totals=Counter()
    t=cpu()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        entry=out.execute('select parent from examples where idx=?',(i,)).fetchone()
        if entry:
            require(r['digest']==entry[0],'wrong example')
            continue
        ref=buildouts.entry(data,r,i)
        pool=expand(r,cfg,lib,ref,src,i)
        require(set(pool)==set(ref['metrics']),'bad results')
        items=[]
        blocks=[]
        for h,g in sorted(pool.items()):
            m=ref['metrics'][h]
            x=features(g)
            items.append(dict(graph=h,n=len(x),levels=g.score()[1],
                       area=m.get('area'),slack=m.get('slack')))
            blocks.append(x.tobytes())
            totals.update(graphs=1,gates=len(x),missing=int('area' not in m))
        tensors=zlib.compress(b''.join(blocks),2)
        with out:
            out.execute('insert into examples values(?,?,?,?)',(i,r['digest'],raw(items),tensors))
        totals.update(n=1,bytes=len(tensors))
        if totals['n'] in (1,8) or totals['n']%128==0:
            print(i,dict(totals),round(cpu()-t,3),flush=True)
    print('done',dict(totals),round(cpu()-t,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=('exchange','interval','hidden'))
    for k in ('book','records','output'):p.add_argument(k,type=Path)
    p.add_argument('--trace',type=Path)
    for k,v in dict(start=0,end=256,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
