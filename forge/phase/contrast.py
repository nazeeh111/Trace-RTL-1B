"""Price what changes between equivalent programs.

Assign one unit of membership per signal to three categories. Across the
other candidates the Boolean function may be missing, realized using a
different pair of signed operands, or present with the same definition.
Use only SAT-proved correspondences. A missed proof can reduce the
apparent sharing and can never authorize substituting a definition.
"""
from statistics_graph import atoms,signature,Graph,ROOT,sha,np,Path,Counter
from unify import Arena
from ledger import setup
import json,sqlite3,resource,argparse,time,zlib

def version():
    return sha(Path(__file__).read_bytes()+signature().encode()+setup().encode())

def identifiers(g,table):
    values=[(i,None) for i in range(g.n+1)]
    for j,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        a=table[x>>1]^(x&1)
        b=table[y>>1]^(y&1)
        v=table[j]
        values.append((v>>1,(min(a,b),max(a,b),v&1)))
    return values

def partition(graphs):
    """Leave one variant out. Duplicate aliases within a graph count once."""
    if len(graphs)==0:raise ValueError('no cohort')
    # Sort by graph identity before allocating class names and SAT budgets.
    # This makes the representation independent of proposal enumeration.
    order=sorted(range(len(graphs)),key=lambda i:sha(graphs[i].binary()))
    pool=Arena(graphs[0].n,limit=90000)
    functions=Counter();terms=Counter()
    raw=[None]*len(graphs)
    try:
        for idx in order:
            g=graphs[idx]
            pool.insert(g,'input')
            ids=identifiers(g,pool.models[-1])
            raw[idx]=ids
            functions.update({k for k,_ in ids})
            terms.update(set(ids))
        counts=Counter(pool.stats)
    finally:pool.close()
    groups=[]
    for ids in raw:
        if len(graphs)>1:
            w=np.array([(len(graphs)-functions[k],functions[k]-terms[(k,op)],terms[(k,op)]-1)
                        for k,op in ids],dtype=np.float32)/(len(graphs)-1)
        else:
            w=np.zeros((len(ids),3),np.float32);w[:,2]=1.
        if w.min()<0 or not np.allclose(w.sum(1),1.):raise ArithmeticError('membership')
        groups.append(w)
    return groups,counts

def describe(graphs):
    classes,stats=partition(graphs)
    data=[]
    for g,z in zip(graphs,classes,strict=True):
        cost,x=atoms(g)
        if len(x)!=250 or cost.shape!=(len(z),24):raise ArithmeticError('cost basis')
        # The same multipliers can be pushed back to each AND node when
        # optimizing a different extraction from the current alternatives.
        totals=z.T@cost
        if not np.isclose(cost.sum(),totals.sum(),rtol=1.e-5):raise ArithmeticError('lost cost')
        data.append((x,totals,cost,z))
    return data,stats

def examples(args):
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as src:
        if src.execute('select code from info').fetchone()!=(setup(),):raise ValueError('ledger')
        roots=src.execute('select seed,kind,split,digest from roots where seed<? order by seed',(args.stop,)).fetchall()
        if not roots or roots[-1][0]!=args.stop-1:raise ValueError('incomplete ledger')
        if len({q[-1] for q in roots})!=len(roots):raise ValueError('repeated parent')
        db=sqlite3.connect(args.out)
        db.executescript("""
        create table if not exists meta(code text);
        create table if not exists episodes(seed int primary key,source text,kind text,fold text,
          n int,k text,features blob,stats text,cpu real,wall real);
        """)
        if not db.execute('select * from meta').fetchall():
            with db:db.execute('insert into meta values(?)',(version(),))
        if db.execute('select * from meta').fetchall()!=[(version(),)]:raise ValueError('stale pricing cache')
        total=Counter();start=time.monotonic();count=0
        for seed,kind,split,digest in roots:
            rows=src.execute('select id,n,m,a,s,bits,credit from graphs where seed=? and a>0 and s is not null order by id',(seed,)).fetchall()
            fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
            if (kind in ('mix','blend'))!=(fold=='mixed'):raise ValueError('split')
            key=sha(digest.encode()+repr((kind,fold,rows)).encode())
            prev=db.execute('select source,stats,cpu,wall from episodes where seed=?',(seed,)).fetchone()
            if prev:
                if prev[0]!=key:raise ValueError('changed episode')
                total.update(json.loads(prev[1]));total.update(cpu=prev[2],wall=prev[3])
                continue
            tic=time.process_time();tick=time.monotonic()
            graphs=[];labels=[];metrics=[]
            for tag,n,m,a,s,b,c in rows:
                raw=zlib.decompress(b)
                if sha(raw)!=tag:raise ArithmeticError('graph integrity')
                g=Graph.load(raw,n,m)
                if not g.score()[0] or not 0<2.-s<100:continue
                y=np.frombuffer(zlib.decompress(c),np.float32)
                if len(y)!=len(g.gates) or not np.isclose(y.sum(),a):raise ArithmeticError('label integrity')
                graphs.append(g);labels.append(y);metrics.append((a,2.-s,*g.score()))
            stat=Counter(roots=1)
            table=[]
            if len(graphs)>=2:
                vectors,obs=describe(graphs)
                stat.update(obs);stat.update(episodes=1,programs=len(graphs))
                for (x,u,_,z),info,y in zip(vectors,metrics,labels,strict=True):
                    target=y@z
                    if not np.isclose(target.sum(),info[0],rtol=1.e-5):raise ArithmeticError('area conservation')
                    table.append(np.concatenate((x,u.flatten(),info,target)))
            raw=np.asarray(table,dtype='<f4').tobytes()
            packed=zlib.compress(raw,level=1)
            duration=time.process_time()-tic,time.monotonic()-tick
            with db:
                db.execute('insert into episodes values(?,?,?,?,?,?,?,?,?,?)',(seed,key,kind,fold,
                         len(table),sha(raw),packed,json.dumps(stat,sort_keys=True),*duration))
            total.update(stat);total.update(cpu=duration[0],wall=duration[1])
            count+=1
            if seed%50==0:print(seed,total['programs'],round(total['cpu'],2),round(total['wall'],2),flush=True)
            if args.until and count>=args.until:return
        db.close()
        print('finished',dict(total),'peak',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'last_session',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stop',type=int,default=1200)
    p.add_argument('--until',type=int)
    examples(p.parse_args())
