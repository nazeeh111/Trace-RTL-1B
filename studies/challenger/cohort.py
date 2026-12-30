"""A common, deterministic budget of complete ALU implementations.

All methods face the same programs and trees. The historical patterns
are fixed controls. An adapter handles optional motion or hidden taps.
Local costs are real, isolated ABC mappings with CEC and STA. These
labels are distinct from a resynthesis of the emitted RTL.
"""
from dual_word import (HERE, ROOT, Site, Choice, Dual, sha, raw, require, read, cpu,
    time, resource, json, argparse, Counter, np, outcome, processor, rtl, measure,
    library, complete, methods, combine, Assembly, probes, torch, stamp, reference,
    all_codes, Bypass, forward_pack, published_pattern, Mosaic, normalize, rebuild,
    base, embedded, safe_verify, Path, random, math, product, code as semantics)
from members import code as baseline
from timing_net import decode
import sqlite3, os, zlib, gc


FIT = ('compare','arith','logic')
TRANSFER = ('borrow','bitclear','pass')
CAP = 60


def code():
    return sha(Path(__file__).read_bytes()+(semantics()+baseline()).encode())


def parents(book,part):
    rows=read(book)['parts']['train']
    require(len(rows)==4096 and set(FIT).isdisjoint(TRANSFER),'curriculum')
    if part=='transfer':return [(i,x) for i,x in enumerate(rows) if 3900<=i<4096 and x['family'] in TRANSFER]
    require(part in ('fit','dev'),'selection group')
    pool=[(i,x) for i,x in enumerate(rows[:3200]) if x['family'] in FIT]
    return [(i,x) for i,x in pool if (part=='dev')==(int(x['digest'][:10],16)%7==0)]


def recipes():
    """The first three choices reproduce the fixed implementation pattern."""
    fixed=[('flat1','linear'),('flat2','bk'),('mixed','published')]
    # Include the static, catalogue, select, generate and suppress programs
    # with a low-area, a timing and an intermediate topology each.
    yield from fixed
    for tree in ('linear','bk','early'):
        for name in ('flat0','flat1','flat2','static','catalogue'):
            if (name,tree) not in fixed:yield name,tree
    for name in ('flat0','flat1','flat2','static'):
        yield name,'published'
    # Use both operand orientations. Each ternary transition can be
    # executed in select, generate or suppress form. Add 40 new programs.
    for j,(axis,neg,k) in enumerate(product(range(2),range(2),(1,2,0))):
        for i,tree in enumerate(('linear','early','bk')):
            q=Choice(axis,neg,k,(i+j//2)%2,j%2,(j+i)%3,
                0 if not i else (j//3+i)%2,(j//2+i)%2,0 if i==0 else (j+2*i)%6)
            yield q,tree
    for axis,k in product(range(2),(1,2)):
        yield Choice(axis,0,k,0,0,1,0,0,0),'published'


def tree_of(n,name):
    if name=='early':return forward_pack(n,3)
    if name=='published':return published_pattern(n)
    return base(n-1,name)


def attach(site,block,tree,*,fold=True,move='forward'):
    if not site.rec and not site.d:return block.graph(site.w,tree)
    if not site.d:
        if fold and site.taps and isinstance(block,Dual):
            return embedded(site,block,tree)
        return complete(site.rec,site.taps,block,tree,site.motion)[0]
    core=block.graph(site.w,tree)
    cuts=probes(core,site.d)
    flow=Assembly(site.d,core,cuts,'coupled',sha(core.binary()),False)
    name='rotate1.'+str((site.d.k+1)//2)
    net=dict(methods(site.d.k))[name]
    which={'forward':min(1,len(cuts)-1),'last':len(cuts)-1,'input':0}[move]
    order=(which,)*net.depth()
    if site.rec:return combine(site.rec,flow,net,order)[0]
    return flow.graph(net,order)


class Field:
    def __init__(self,site,lib):
        self.site=site
        self.w=site.w
        self.ordinary=dict(all_codes(site.values,site.w,'free',lib))
        self.queries=0
        self.plan={}
        self.graph={}
        self.history=[]
        self.prior=[]

    def block(self,name):
        if name=='mixed':
            cut=max(1,min(self.w-1,round(self.w*14/32)))
            return Mosaic(self.site.values,(self.ordinary['flat2'],self.ordinary['flat1']),
                (0,)*cut+(1,)*(self.w-cut))
        if isinstance(name,Choice):
            return Dual.construct(self.site.values,name)
        return self.ordinary[name]

    def emit(self,recipe,**kw):
        if isinstance(recipe['cell'],str):
            name=recipe['cell']
        else:
            name=Choice(*recipe['cell'])
        block=self.block(name)
        tree=tree_of(self.w,recipe['tree'])
        return attach(self.site,block,tree,**kw)

    def explore(self):
        for name,tree in recipes():
            plan=dict(cell=name if isinstance(name,str) else name.key(),tree=tree)
            g=self.emit(plan)
            h=sha(g.binary())
            self.graph[h]=g
            self.plan.setdefault(h,plan)
            if self.queries<3:self.prior.append(h)
            self.history.append((plan,h))
            self.queries+=1
        require(self.queries==CAP and len(self.prior)==3,'submission budget')
        return self

    def seal(self):
        return sha(raw(self.history))

    def check(self,keys):
        if self.site.rec:
            for h in keys:
                g=self.emit(self.plan[h])
                require(sha(g.binary())==h,'program changed')
                yield h,safe_verify(self.site.rec.subject,g)
            return
        if self.site.d:
            proof=self.site.evaluate([(self.graph[h],dict(graph=h)) for h in keys])
            for h in keys:yield h,proof
            return
        u,ref=reference(self.site.values,self.site.w)
        for h in keys:
            g=self.graph[h]
            if len(u.nodes)>235000:u,ref=reference(self.site.values,self.site.w)
            require(sha(g.binary())==h and u.load(g)==ref,'candidate mismatch')
            yield h,len(u.nodes)


def sampled(field,row,limit):
    """Stratified exploration with a deliberate preference for small AIGs."""
    rng=random.Random('cofactor.4/'+row['digest'])
    main=list(field.graph)
    rng.shuffle(main)
    def rank(h):
        g=field.graph[h]
        n,k=g.score()
        return n*(1.+.005*max(k-60,0))
    picked=field.prior.copy()
    for traditional in (False,True):
        group=[h for h in main if isinstance(field.plan[h]['cell'],str)==traditional]
        picked.append(min(group,key=rank))
        if traditional:continue
        for k in (1,2,0):
            mode=[h for h in group if field.plan[h]['cell'][2]==k]
            if mode:picked.append(min(mode,key=rank))
    order=sorted(main,key=lambda h:rank(h)*(1+rng.random()*.45))
    picked=list(dict.fromkeys(picked+order+main))
    require(len(picked)>=limit,'not enough candidates')
    return picked[:limit]


def db_open(path,meta=None):
    if meta is None:
        d=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    else:
        d=sqlite3.connect(path,timeout=60)
        d.executescript("""
            pragma journal_mode=wal;
            create table if not exists job(i integer primary key,meta blob);
            create table if not exists records(idx integer primary key,parent text unique,item blob);
            create table if not exists graphs(h text primary key,g blob);
        """)
        with d:d.execute('insert or ignore into job values(0,?)',(raw(meta),))
        require(d.execute('select meta from job').fetchone()==(raw(meta),),'stale job')
    return d


def save(d,i,x,pool):
    with d:
        for h,g in pool.items():
            rawgraph=g.binary()
            require(sha(rawgraph)==h,'graph identity')
            d.execute('insert or ignore into graphs values(?,?)',(h,zlib.compress(rawgraph,5)))
        d.execute('insert into records values(?,?,?)',(i,x['parent'],zlib.compress(raw(x),6)))


def train_row(i,r,lib,limit):
    t=cpu()
    field=Field(Site.synthetic(r),lib).explore()
    picks=sampled(field,r,limit)
    pool={h:field.graph[h] for h in picks}
    proof=dict(field.check(picks))
    before=cpu()-t
    metrics=outcome(pool)
    record=dict(i=i,parent=r['digest'],family=r['family'],width=r['width'],plans=field.plan,
        panel=field.seal(),chosen=picks,proof=proof,metrics=metrics,generation=before,cpu=cpu()-t)
    return record,pool


def collect(a):
    rows=parents(a.book,a.part)
    require(len(rows)>=a.stop and a.stop>a.start>=0 and a.part!='transfer','fit bounds')
    setup=dict(code=code(),parents=sha(raw(rows)),tech=stamp(),limit=a.limit,part=a.part)
    db=db_open(a.out,setup)
    t=cpu()
    wall=time.monotonic()
    stats=Counter()
    lib=library()
    for i,r in rows[a.start:a.stop:a.stride]:
        done=db.execute('select parent,item from records where idx=?',(i,)).fetchone()
        if done:
            require(done[0]==r['digest'],'different source')
            x=json.loads(zlib.decompress(done[1]))
        else:
            x,pool=train_row(i,r,lib,a.limit)
            save(db,i,x,pool)
        before=[v['area'] for h,v in x['metrics'].items() if isinstance(x['plans'][h]['cell'],str) and v.get('slack',-1)>=0]
        after=[v['area'] for h,v in x['metrics'].items() if not isinstance(x['plans'][h]['cell'],str) and v.get('slack',-1)>=0]
        stats.update(parents=1,measured=len(x['metrics']),failed=sum('area' not in v for v in x['metrics'].values()))
        if before and after:
            stats.update(both=1,improved=min(after)<min(before),saving=100*(1-min(after)/min(before)))
        if stats['parents']<5 or stats['parents']%4==0:
            print(i,dict(stats),round(cpu()-t,3),round(time.monotonic()-wall,3),resource.getrusage(0).ru_maxrss,flush=True)
            gc.collect()
    db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--part',choices=('fit','dev'),default='fit')
    for k,v in dict(start=0,stop=128,stride=1,limit=12).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())

