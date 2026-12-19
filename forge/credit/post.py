"""Conserve physical cell area at proven signals of the pre-map graph.

Independent placement and CEC are mandatory even if graph alignment succeeds.
A scheduled range is disjoint from the coarse-label experiment in place.py.
"""
from place import *
from ledger import initial,emit,Correspondence
from collections import defaultdict

def physical_credit(net,pre,area):
    # In the pinned liberty CLKBUF has identity logic but keeps its own
    # physical area, independently of the ordinary BUFFER family.
    cells=areas()
    g=initial(pre)
    raw=g.binary()
    bound=len(g.gates)
    actual={row[-1]:row[0] for row in net[2]}
    rows=[['BUF_X1' if kind.startswith('CLKBUF_X') else kind,*pins] for kind,*pins in net[2]]
    outputs,order,context,defs=emit(g,[net[0],net[1],rows])
    fan=Counter(a for _,xs in defs.values() for a in xs)
    pending=defaultdict(float)
    corr=Correspondence(g,bound)
    prices=[0.]*bound
    try:
        sinks={}
        for a,b,k in zip(g.out,outputs,net[1],strict=True):
            if not corr.prove(a,b,16000):raise ArithmeticError('placed output unproved')
            sinks[k]=a
        for k in order:
            _,edges=defs[k]
            v=cells[actual[k]]+sum(pending[u] for u in edges)
            goal=sinks.get(k)
            if goal is None:goal=corr.match(context[k])
            if goal is None:
                if not fan[k]:raise ValueError('orphan')
                pending[k]=v/fan[k]
            else:
                prices[goal>>1]+=v
        if abs(sum(prices)-area)>1.e-4:raise ArithmeticError('nonconservation')
        return raw,prices,dict(corr.stats)
    finally:corr.close()

def charge(d,r,obs,key):
    pre=json.loads((d/'pre.json').read_text())['modules']['top']['ports']
    post=json.loads((d/'placed.json').read_text())['modules']['top']['ports']
    if pre.keys()!=post.keys():raise ValueError('port set')
    for k in pre:
        a,b=pre[k],post[k]
        if (len(a['bits'])!=len(b['bits']) or
            any(a.get(n,0)!=b.get(n,0) for n in ('direction','upto','offset'))):
            raise ValueError('port layout')
    # OpenROAD may export ports in a different order.
    def bits(direction):
        return [u for k in pre if pre[k]['direction']==direction for u in post[k]['bits']]
    net=[bits('input'),bits('output'),slim(d/'placed.json')[2]]
    raw,y,stats=physical_credit(net,r['pre'],obs['area'])
    if sha(raw)!=key:raise ValueError('changed graph')
    obs['alignment']=stats
    return zlib.compress(struct.pack(f'<{len(y)}f',*y),1)

def run_post(args):
    out=sqlite3.connect(args.out)
    out.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS setup(config text);
    CREATE TABLE IF NOT EXISTS placed(id text primary key, area real, delay real, data text, charge blob);
    CREATE TABLE IF NOT EXISTS cost(id text primary key,seed int,cpu real,wall real,success int,reason text);
    """)
    own=Path(__file__)
    stamp=sha(own.read_bytes()+own.with_name('place.py').read_bytes()+ledger_version().encode()+str(args.variants).encode())
    prior=out.execute('select config from setup').fetchone()
    if prior and prior!=(stamp,):raise ValueError('configuration changed')
    if not prior:out.execute('insert into setup values (?)',(stamp,))
    out.commit()
    done=set(x for x, in out.execute('select id from cost'))
    with sqlite3.connect(f'file:{args.ledger}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(ledger_version(),):raise ValueError('ledger mismatch')
        keys={k:(v,s) for k,v,s in db.execute('select file,id,seed from graphs where seed>=? and seed<?',(args.start,args.stop))}
        if db.execute('select max(seed) from roots').fetchone()[0]<args.stop-1:raise ValueError('snapshot')
    with sqlite3.connect(f'file:{args.labels}?mode=ro',uri=True) as db:
        roots=db.execute('select seed,record from cases where seed>=? and seed<? order by seed',(args.start,args.stop)).fetchall()
    t0=cpu();w0=time.monotonic();stats=Counter()
    for seed,blob in roots:
        data=json.loads(zlib.decompress(blob))
        pool=[v for v in data['scores'] if v['digest'] in keys and v['slack'] is not None]
        if not pool:continue
        side=max(64,8*math.ceil((math.sqrt(max(v['area'] for v in pool)/.26)+6)/8))
        for r in pool[:args.variants]:
            key,parent=keys[r['digest']]
            if parent!=seed or key in done:continue
            c=cpu();w=time.monotonic()
            success=False;failure=''
            with tempfile.TemporaryDirectory() as td:
                d=Path(td)/'trial'
                try:
                    obs=measure(d,args.platform,r,seed,side)
                    raw=charge(d,r,obs,key)
                    success=True
                except (ValueError,ArithmeticError,KeyError,IndexError,subprocess.SubprocessError) as exc:
                    if args.debug:raise
                    failure=(type(exc).__name__+' '+str(exc))[:80]
            with out:
                if success:
                    out.execute('insert into placed values(?,?,?,?,?)',(key,obs['area'],obs['delay'],json.dumps(obs),raw))
                out.execute('insert into cost values(?,?,?,?,?,?)',(key,seed,cpu()-c,time.monotonic()-w,int(success),failure))
            stats['placed' if success else failure]+=1;done.add(key)
            if sum(stats.values())%10==0 or sum(stats.values())<6:
                print(seed,dict(stats),'cpu',round(cpu()-t0,3),'wall',round(time.monotonic()-w0,3),flush=True)
    print('done',dict(stats),round(cpu()-t0,3),round(time.monotonic()-w0,3),flush=True)
    out.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('labels','ledger','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--variants',type=int,default=3)
    p.add_argument('--start',type=int,default=300)
    p.add_argument('--stop',type=int,default=600)
    p.add_argument('--debug',action='store_true')
    run_post(p.parse_args())
