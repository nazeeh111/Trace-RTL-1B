"""Checkpoint physical outcomes for complete substitution experiments.

A label always refers to a precomputed set of choices. Placement uses
one die per original. Every distinct implementation needs its own SAT,
AIG and mapped-netlist checks, routing and extracted post-route checks.
These are training observations. Deployment requires independent replay.
"""
from experiments import (ORDER,require,raw,sha,cpu,time,Path,Counter,json,load,zlib,argparse,
                    db_open,rebuild,equivalence,setup as protocol,code as proposals)
from routes import (verilog,side,validate,approved,environment,code as flow,source_sat,
                    aig,compare,implement,setup,write,route,tempfile,subprocess,re,result_db)


def code():return sha(Path(__file__).read_bytes()+(proposals()+flow()).encode())


def measure(original,graph,platform):
    start=cpu()
    wall=time.monotonic()
    spec,rtl=verilog(original),verilog(graph)
    r=dict(source=sha(original.binary()),spec=sha(spec),candidate=sha(rtl),graph=sha(graph.binary()),
           top='top',side=side(original),verified=False,proof='abc')
    with tempfile.TemporaryDirectory(prefix='joint-word-') as tmp:
        root=Path(tmp)
        src=root/'source'
        setup(src)
        (src/'spec.v').write_bytes(spec)
        (src/'candidate.v').write_bytes(rtl)
        try:
            source_sat(src,'top')
            for name in ('spec','candidate'):aig(src,name,'top')
            compare(src,'candidate')
            metrics=implement(src,'candidate','top')
            r.update(verified=True,result_impl=metrics,
                     evidence={s:sha((src/(s+'.log')).read_bytes()) for s in
                              ('binary','candidatecec','candidate_mappedcec')})
            write(src/'audit.json',r)
            path=root/'physical'
            q=route(src,path,platform,side=r['side'],repair=True,targeted=False)
            r['physical']=q
            if q.get('error'):q['error']=q['error'].replace(tmp,'<temporary>')[:120]
            log=path/'route.log'
            if log.exists():
                s=log.read_text(errors='replace')
                r['route_log']=sha(s.encode())
                if q.get('error'):
                    errors=re.findall(r'\[ERROR ([A-Z]+-\d+)\]',s)
                    r['codes']=errors[:5]
                for key,pat in [('wire_um',r'Total wire length\s*=\s*([\d.]+)'),
                              ('vias',r'Total number of vias\s*=\s*(\d+)'),
                              ('hpwl',r'HPWL\s*[:=]\s*([\d.]+)')]:
                    matches=re.findall(pat,s,re.I)
                    if matches:r[key]=float(matches[-1])
        except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as e:
            r.update(verified=False,reason=(type(e).__name__+' '+str(e).replace(tmp,'<temporary>'))[:130])
    return dict(r,cpu=cpu()-start,wall=time.monotonic()-wall)


def config(book,platform):
    return dict(engine=code(),inputs=sha(raw(book)),env=environment(platform),sizing='native')


def collect(a):
    book=load(a.book)
    db=db_open(a.actions)
    validate(db,protocol(book))
    target=result_db(a.out,config(book,a.platform))
    totals=Counter()
    for i,r in enumerate(book['parts'][a.fold][:a.end]):
        if i<a.start or i%a.lanes!=a.lane:continue
        token=r['digest']
        old=db.execute('select item from attempts where parent=? and fold=? and idx=?',
                       (token,a.fold,i)).fetchone()
        require(old,'synthesis record missing')
        record=json.loads(zlib.decompress(old[0]))
        pool=rebuild(r,record)
        require(record['nodes']==equivalence(r,pool),'proof mismatch')
        source=pool[record['arms']['base']['graph']]
        for j in range(a.repeats):
            for h,g in pool.items():
                k=token,h,j
                hit=target.execute('select payload from vertices where parent=? and graph=? and trial=?',k).fetchone()
                if hit:q=json.loads(zlib.decompress(hit[0]))
                else:
                    q=measure(source,g,a.platform)
                    with target:target.execute('insert into vertices values(?,?,?,?)',
                                        (*k,zlib.compress(raw(q),3)))
                require(q['source']==sha(source.binary()) and q['graph']==h,'layout identity')
                x=q.get('physical',{})
                print(a.fold,i,h[:10],j,approved(q),q.get('result_impl',{}).get('area'),
                      x.get('area'),x.get('slack'),round(q['cpu'],2),
                      q.get('reason') or x.get('error',''),q.get('codes',''),flush=True)
                totals.update(n=1,cpu=q['cpu'],verified=int(approved(q)))
    print('total',dict(totals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','actions','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['train','selection'],default='train')
    for k,v in dict(lanes=1,lane=0,start=0,end=40,repeats=1).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
