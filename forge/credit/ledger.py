"""Assign measured implementation costs to the logic the mapper received.

AIG nodes may disappear in the map. Simulate for correspondence hypotheses,
then prove under free primary inputs. An unmatched cell conserves its area by
splitting its charge across fanouts until reaching proved correspondences.
At inference there is no circuit-specific cell map available to this model.
"""
import argparse,sys,json,time,zlib,random,sqlite3,math
from pathlib import Path
from collections import defaultdict,Counter
from pysat.solvers import Solver
ROOT=Path(__file__).resolve().parents[1]
sys.path.extend([str(ROOT),str(ROOT/'agent')])
from collect import sha,areas,LIB_HASH,fingerprint
from graph import Graph

def cell(g,name,x):
    k=name.split('_X')[0] if not name.startswith('$') else name[2:-1]
    if k in ('NOT','INV'):return x[0]^1
    if k=='BUF':return x[0]
    if k in ('MUX','MUX2'):return g.MUX(x[2],x[0],x[1])
    if k in ('XOR','XOR2','XNOR2'):return g.XOR(*x)^int(k=='XNOR2')
    if k.startswith(('AOI','OAI')):
        # Inputs are in lexicographic pin order in collect.slim.
        # Singletons precede pairs in the pinned open cell library.
        inner,outer=(g.ALL,g.ANY) if k[0]=='A' else (g.ANY,g.ALL)
        groups=[];i=0
        for count in sorted(map(int,k[3:])):
            groups.append(inner(x[i:i+count]))
            i+=count
        if i!=len(x):raise ValueError(name)
        return outer(groups)^1
    if k.startswith(('AND','NAND')):return g.ALL(x)^int(k[0]=='N')
    if k.startswith(('OR','NOR')):return g.ANY(x)^int(k[0]=='N')
    raise ValueError(name)

def emit(g,net):
    p,q,rows=net
    if g.n!=len(p) or len(set(p))!=len(p):raise ValueError('inputs')
    ctx={'0':0,'1':1,**{v:2*(i+1) for i,v in enumerate(p)}}
    defs={y:(kind,edges) for kind,*edges,y in rows}
    order=[]
    def assign(k):
        if k in ctx:return ctx[k]
        kind,edges=defs[k]
        ctx[k]=cell(g,kind,[assign(a) for a in edges])
        order.append(k)
        return ctx[k]
    outs=list(map(assign,q))
    if len(order)!=len(rows):raise ValueError('dead cell')
    return outs,order,ctx,defs

def initial(net):
    g=Graph(len(net[0]))
    g.out=emit(g,net)[0]
    g=g.prune()
    g.hash={tuple(sorted(z)):2*i for i,z in enumerate(g.gates) if z}
    return g

def var(x):return (1+(x>>1))*(-1 if x&1 else 1)

class Correspondence:
    def __init__(self,g,bound):
        self.stats=Counter()
        self.bound=bound
        self.solver=Solver(name='g4')
        self.solver.add_clause([-1])
        width=256
        mask=self.mask=(1<<width)-1
        rng=random.Random(98121)
        self.sim=[0]+[rng.getrandbits(width-2)<<2|1 for _ in range(g.n)]
        for k in range(min(4,g.n)):
            state=1<<(1<<k)
            self.sim[g.n-k]=mask//(1+state)*state
        for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
            self.sim.append(self.sig(a)&self.sig(b))
            x,y=var(a),var(b);z=i+1
            self.solver.add_clause([-x,-y,z])
            self.solver.add_clause([x,-z])
            self.solver.add_clause([y,-z])
        self.bins=defaultdict(list)
        for k in range(bound):
            self.bins[self.sim[k]].append(2*k)
            self.bins[self.sim[k]^mask].append(2*k+1)
        self.memo={}

    def close(self):self.solver.delete()
    def sig(self,x):return self.sim[x>>1]^(self.mask if x&1 else 0)
    def prove(self,x,y,budget):
        if x==y:return True
        if self.sig(x)!=self.sig(y):return False
        key=tuple(sorted((x,y)))
        if key in self.memo:return self.memo[key]
        a,b=var(x),var(y)
        for pair in ([a,-b],[-a,b]):
            self.stats['queries']+=1
            self.solver.conf_budget(budget)
            result=self.solver.solve_limited(assumptions=pair)
            if result is None:
                self.stats['unknown']+=1
                return False
            if result:
                self.memo[key]=False
                return False
        self.memo[key]=True
        return True

    def match(self,x):
        if x>>1<self.bound:
            self.stats['identical']+=1
            return x
        for y in self.bins[self.sig(x)][:5]:
            if self.prove(x,y,700):
                self.stats['proved']+=1
                return y
        self.stats['deferred']+=1
        return None

def ledger(r):
    g=initial(r['pre'])
    raw=g.binary()
    bound=len(g.gates)
    post=r['post']
    q,order,wires,defs=emit(g,post)
    fan=Counter(a for _,xs in defs.values() for a in xs)
    charges=[0.]*bound
    carried=defaultdict(float)
    corr=Correspondence(g,bound)
    try:
        sinks={}
        for a,b,k in zip(g.out,q,post[1],strict=True):
            if not corr.prove(a,b,16000):raise ArithmeticError('unproved implementation')
            sinks[k]=a
        for k in order:
            kind,edges=defs[k]
            base=areas()[kind]
            amount=base+sum(carried[a] for a in edges)
            goal=sinks.get(k)
            if goal is None:goal=corr.match(wires[k])
            if goal is not None:
                charges[goal>>1]+=amount
            else:
                if not fan[k]:raise ValueError('orphan')
                carried[k]=amount/fan[k]
        if abs(sum(charges)-r['area'])>1.e-4:raise ArithmeticError('nonconservation')
        return raw,charges,dict(corr.stats)
    finally:corr.close()

def setup():
    return sha(LIB_HASH.encode()+fingerprint().encode()+Path(__file__).read_bytes()+(ROOT/'agent/graph.py').read_bytes())

def connect(path):
    db=sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS info(code text);
    CREATE TABLE IF NOT EXISTS roots(seed integer primary key,digest text unique,kind text,split text,cpu real,stats text);
    CREATE TABLE IF NOT EXISTS graphs(id text primary key,seed int,n int,m int,a real,s real,bits blob,credit blob,file text);
    CREATE INDEX IF NOT EXISTS parent ON graphs(seed);
    """)
    code=setup()
    prev=db.execute('select code from info').fetchone()
    if prev and prev[0]!=code:raise ValueError('changed kernel')
    if not prev:db.execute('insert into info values (?)',(code,))
    db.commit()
    return db

def run(args):
    import struct
    areas()
    db=connect(args.out)
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as src:
        meta=dict(src.execute('select key,value from metadata'))
        if meta['library']!=LIB_HASH or meta['code']!=fingerprint():raise ValueError('source mismatch')
        rows=src.execute('select seed,record from cases where seed<? order by seed',(args.stop,)).fetchall()
        if not rows or rows[-1][0]<args.stop-1:raise ValueError('incomplete snapshot')
    done={s for s, in db.execute('select seed from roots')}
    seen={k:s for k,s in db.execute('select id,seed from graphs')}
    wall=time.monotonic();cpu=time.process_time()
    counts=Counter()
    for seed,x in rows:
        if seed in done:continue
        val=json.loads(zlib.decompress(x))
        c=Counter()
        data=[]
        t=time.process_time()
        for r in val['scores']:
            try:raw,y,obs=ledger(r)
            except ArithmeticError as exc:
                if str(exc)!='unproved implementation':raise
                c['rejected']+=1;continue
            key=sha(raw)
            if key in seen:
                c['duplicate' if seen[key]==seed else 'cross_root']+=1;continue
            seen[key]=seed
            c.update(obs)
            n,m=map(len,r['pre'][:2])
            data.append((key,seed,n,m,r['area'],r['slack'],zlib.compress(raw,1),
                         zlib.compress(struct.pack(f'<{len(y)}f',*y),1),r['digest']))
            c['aig']+=len(y)-n-1
            c['maps']+=1
            c['cells']+=len(r['post'][2])
        counts.update(c)
        with db:
            db.executemany('insert into graphs values(?,?,?,?,?,?,?,?,?)',data)
            db.execute('insert into roots values(?,?,?,?,?,?)',(seed,val['root'],val['kind'],val['split'],time.process_time()-t,json.dumps(dict(c))))
        if seed%50==0 or seed==rows[-1][0]:
            print(seed,dict(counts),round(time.process_time()-cpu,3),round(time.monotonic()-wall,3),flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stop',type=int,default=500)
    run(p.parse_args())
