"""Mine simultaneous substitutions from already split synthetic datapaths."""
from windows import Enumerate
from specification import ROOT,Graph,Problem,Solution,axes,corr
from ledger import sha,setup
from collections import Counter
from pathlib import Path
import time,json,sqlite3,zlib,argparse,resource

def witness(g,patch):
    # Recover the existing joint AIG as a witness. Contract XORs only
    # when the intermediate conjunctions would otherwise have no user.
    n=len(patch.divisors)
    ids={x>>1:2*i for i,x in enumerate(patch.divisors)}
    gates=[]
    for k in sorted(patch.inner):
        a,b=g.gates[k]
        x,y=ids[a>>1]^(a&1),ids[b>>1]^(b&1)
        op=(x&1)|((y&1)<<1)
        i,j=x>>1,y>>1
        phase=0
        if op==3 and i>=n and j>=n:
            u,v,t=gates[i-n];s,h,w=gates[j-n]
            if u==s and v==h and t<4 and w<4 and t^w==3:
                i,j,op=u,v,4
                phase=(t^(t>>1))&1
        if i>j:
            i,j=j,i
            if op in (1,2):op=3-op
        if i==j:raise ValueError('repeated AIG input')
        ids[k]=(n+len(gates))*2+phase
        gates.append((i,j,op))
    direct=Solution(tuple(gates),tuple(ids[k] for k in patch.roots))
    ans=direct.prune(n)
    if ans.run(patch.problem)!=patch.goal:raise ArithmeticError('witness readback')
    return ans.verify(patch.problem)

def identity(p):
    # Quotient by the dihedral group acting on the two replacements.
    # Independent leaf order is fixed by the source. We do not infer NPN
    # independence of unrecorded primary input permutations.
    m,x=axes(len(p.inputs))
    if m!=p.mask or p.inputs!=x:raise ValueError('noncanonical leaves')
    a,b,c,d=p.allowed
    code=min(tuple(row[i^flip] for i in range(4))
             for row in [(a,b,c,d),(a,c,b,d)] for flip in range(4))
    return sha(str((m,code)).encode())[:40]

def encode(p,ans):
    return json.dumps([len(p.inputs),p.allowed,ans.gates,ans.roots],separators=(',',':'))
def read(text):
    n,r,gates,roots=json.loads(text)
    m,x=axes(n)
    p=Problem(x,tuple(r),m)
    return p,Solution(tuple(map(tuple,gates)),tuple(roots)).verify(p)

def version():
    return sha(setup().encode()+b''.join(Path(__file__).with_name(k+'.py').read_bytes()
                                         for k in ('corpus','windows','specification')))
def open_db(path,amount):
    d=sqlite3.connect(path,timeout=45)
    d.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS meta(code text,budget int);
    CREATE TABLE IF NOT EXISTS seen(id text primary key,seed int,cpu real,count int);
    CREATE TABLE IF NOT EXISTS examples(id text primary key,seed int,kind text,fold text,source text,
         coupled integer,exact integer,cost int,gates int,body text);
    CREATE INDEX IF NOT EXISTS parents ON examples(seed);
    """)
    old=d.execute('select code,budget from meta').fetchone()
    key=version(),amount
    if old and old!=key:raise ValueError('version mismatch')
    if not old:
        with d:d.execute('insert into meta values(?,?)',key)
    return d

def extract(args):
    db=open_db(args.out,args.amount)
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as src:
        if src.execute('select code from info').fetchone()!=(setup(),):raise ValueError('ledger mismatch')
        if src.execute('select max(seed) from roots').fetchone()[0]<args.stop-1:raise ValueError('missing inputs')
        rows=src.execute("""select id,seed,n,m,bits,kind,split from graphs join roots using(seed)
              where seed<? order by seed,id""",(args.stop,)).fetchall()
    prior={row[0] for row in db.execute('select id from seen')}
    print('graphs',len(rows),'resume',len(prior),flush=True)
    t=time.process_time();w=time.monotonic()
    stats=Counter()
    for i,(key,seed,n,m,blob,kind,split) in enumerate(rows):
        if key in prior:continue
        start=time.process_time()
        raw=zlib.decompress(blob)
        if key!=sha(raw):raise ArithmeticError('stale graph')
        g=Graph.load(raw,n,m)
        fold='mixed' if split=='validation' else 'dev' if (seed//10)%7==0 else 'fit'
        ex=[]
        for p,cases in Enumerate(g).proposals(args.amount):
            item=cases[0]
            solution=witness(g,item)
            count=len(solution.gates)
            if count<2 or count>10:continue
            tag=identity(p)
            ex.append((tag,seed,kind,fold,key,int(bool(corr(p.allowed))),int(p.exact()),solution.charge(),
                       count,encode(p,solution)))
        with db:
            db.executemany('insert or ignore into examples values(?,?,?,?,?,?,?,?,?,?)',ex)
            db.execute('insert into seen values(?,?,?,?)',(key,seed,time.process_time()-start,len(ex)))
        stats[fold]+=len(ex)
        if i%100==0 or i+1==len(rows):
            print(i+1,'seed',seed,'unique',db.execute('select fold,count(*),sum(coupled),sum(exact) from examples group by fold').fetchall(),
                  'cpu',round(time.process_time()-t,3),'wall',round(time.monotonic()-w,3),
                  'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--amount',type=int,default=160)
    p.add_argument('--stop',type=int,default=600)
    extract(p.parse_args())
