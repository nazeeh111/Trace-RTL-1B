"""Controlled three-output construction with the sparse policy.

Make all decisions before consulting the synthesis tools. Classical
programs see the same requests and use the same final interpolation.
Every gate sequence is retained for independent re-interpretation.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'readout'))
from challenge import Extended,all_codes,code as comparison
from complete_pair import (Bundle,Generator,raw,sha,torch,np,Path,read,restore,reference,
      cpu,time,resource,Counter,compile_queries,entries,library,require,code as projection)
from foldout import validate,arm,outcome,stamp,db_open,fetch,zlib,argparse,random,json,gc
from cpu_scan import processor,complete,verify,measure,rtl,sources,write,code as cores
LIVE=HERE.parent/'liveness'
sys.path.insert(0,str(LIVE))
import rapid
import deploy


def code():
    return sha(Path(__file__).read_bytes()+(projection()+comparison()+cores()).encode()+
              (LIVE/'rapid.py').read_bytes()+(LIVE/'exact.py').read_bytes())


def worker(a):
    if a.writer in ('off','parent','current','permuted'):return rapid.start(a)
    if a.writer=='sweep':return rapid.contest.client(a)
    return deploy.start(a)


def seeds(values,w,lib,brain,a):
    start=cpu()
    ctx=Extended.make(values,w,lib)
    actions=ctx.proposed(brain,a.seed,a.budget)
    sources,meta=ctx.finish(actions)
    q=list(compile_queries(ctx,actions,a.inputs,a.questions))
    batch={t.id:t.task for t in q}
    require(len(batch)<=a.questions,'excess solver requests')
    setup=dict(nominations=actions,orders=meta,requests=list(batch),instances=len(q),
               preparation=cpu()-start)
    return sources,q,batch,setup


def synthesize(w,commands,q,batch,solve,a):
    answer=solve(batch)
    require(set(answer['out'])==set(batch),'different request set')
    actions={}
    counts={}
    def nominate(name,items):
        if not items:return
        # Count the first complete circuit and the cheapest predicted
        # circuit separately. Preserve the raw first response too.
        actions[name+'_first']=items[0]
        actions[name]=min(items,key=lambda v:v[1].get('estimate',v[1].get('price')))
        actions[name+'_small']=min(items,key=lambda v:v[0].graph(w,a.tree).score())
    nominate('seed',commands)
    for k,reuse in [('shared',True),('isolated',False)]:
        designs,stats=entries(q,answer['out'],w,reuse)
        counts[k]=stats
        nominate(k,designs)
    return actions,counts,answer


def trial(row,lib,brain,solve,a):
    start=cpu()
    wall=time.monotonic()
    values=restore(row)
    w=row['width']
    controls=list(all_codes(values,w,arm(row),lib))
    commands,q,batch,setup=seeds(values,w,lib,brain,a)
    actions,stats,answer=synthesize(w,commands,q,batch,solve,a)
    pool={}
    def emit(b,note):
        g=b.graph(w,a.tree)
        h=sha(g.binary())
        pool[h]=g
        return dict(graph=h,score=g.score(),note=note)
    ref={k:emit(b,None) for k,b in controls}
    issued={k:emit(*v) for k,v in actions.items()}
    t=cpu()
    high=validate(values,w,pool)
    proof=cpu()-t
    metrics=outcome(pool) if a.map else {}
    return dict(parent=row['digest'],width=w,controls=ref,decisions=issued,
                 setup=setup,decoder=answer,stats=stats,metrics=metrics,
                 seal=sha(raw([ref,issued,answer['out']])),proof=proof,graphs=len(pool),nodes=high,
                 cpu=cpu()-start+answer['cpu'],wall=time.monotonic()-wall,
                 peak=resource.getrusage(0).ru_maxrss)


def tally(v,z,groups):
    y=v['decoder']
    require(v['seal']==sha(raw([v['controls'],v['decisions'],y['out']])),'trial changed')
    m=v['metrics']
    z.update(dict(n=1,queries=len(y['out']),cpu=v['cpu'],inference=y['cpu'],proof=v['proof'],
              solved=sum(bool(q['candidates']) for q in y['out'].values()),graphs=v['graphs'],mapped=len(m),
              late=sum(k.get('slack',0)<0 for k in m.values()),errors=sum('area' not in k for k in m.values())))
    z.update({k:v['stats']['shared'].get(k,0) for k in ('cells','linked','shared')})
    def area(v):
        if not v:return None
        if not m:return v['score'][0]
        x=m[v['graph']]
        return x['area'] if x.get('slack',-1)>=0 else None
    refs=list(map(area,v['controls'].values()))
    if not all(refs):return
    z['eligible']+=1
    baseline=min(refs)
    for name,q in v['decisions'].items():
        t=area(q)
        if not t:continue
        g=groups.setdefault(name,Counter())
        delta=100*(1-t/baseline)
        g.update(valid=1,wins=t<baseline,gain=max(0,delta),signed=delta)
        original=area(v['decisions'].get('seed'))
        if original is not None:
            g.update(paired=1,first=t<original,loss=t>original,extra=100*(1-t/original))
        if name.startswith('shared'):
            other=area(v['decisions'].get(name.replace('shared','isolated')))
            if other is not None:g.update(no_reuse=1,reuse=t<other,worse=t>other,saved=100*(1-t/other))


def display(z,groups):
    print({k:round(x,4) for k,x in z.items()},flush=True)
    for k,g in groups.items():
        print(k,g['valid'],g['wins'],round(g['gain']/z['n'],3),round(g['signed']/g['valid'],3),
               g['first'],g['loss'],round(g['extra']/max(1,g['paired']),3),
               g['reuse'],g['worse'],round(g['saved']/max(1,g['no_reuse']),3),flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lib=library()
    brain=Generator(a.model) if a.model else a.fixed
    with worker(a) as (header,solve):
        opts={k:v for k,v in vars(a).items() if k not in
              ('out','book','model','file','shards','only','part','start','end','stride','strict')}
        cfg=dict(engine=code(),model=brain.meta if a.model else None,settings=opts,policy=header['cfg'],
                 technology=stamp() if a.map else None)
        print('configuration',sha(raw(cfg)),'setup',round(header['setup'],4),flush=True)
        if a.only:
            a.inputs=a.book
            a.out.mkdir(exist_ok=True,parents=True)
            for name,src in sources(a):
                try:real(name,src,lib,brain,solve,a,cfg)
                except (ArithmeticError,ValueError,StopIteration) as e:
                    print(name,'refused',type(e).__name__,str(e)[:127],flush=True)
                    if a.strict:raise
            return
        bank=read(a.book)
        db=db_open(a.out,dict(cfg,data=sha(raw(bank))))
        z=Counter()
        groups={}
        for i in range(a.start,a.end,a.stride):
            row=bank['parts'][a.part][i]
            key=row['digest'],a.part,i
            v=fetch(db,key)
            if v is None:
                v=trial(row,lib,brain,solve,a)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
                gc.collect()
            require(v['parent']==key[0],'unmatched source')
            tally(v,z,groups)
            if z['n']<=2 or z['n']%8==0:display(z,groups)
        display(z,groups)


def real(name,src,lib,brain,solve,a,cfg):
    t=cpu()
    rec,flags,proof=processor(src,a.flags)
    s=rec.subject
    values=tuple(t.rule for t in s.modes)
    w=len(s.primary.word.c.result)
    commands,q,batch,note=seeds(values,w,lib,brain,a)
    actions,stats,answer=synthesize(w,commands,q,batch,solve,a)
    for key,b in all_codes(values,w,'free',lib):actions[key]=b,{}
    records={}
    pool={}
    for k,(b,extra) in actions.items():
        try:
            g,shared=complete(rec,flags,b,a.tree,a.motion)
            h=sha(g.binary())
            if h not in pool:
                check=verify(s,g)
                txt=rtl(s,g)
                pool[h]=txt,dict(graph=h,score=g.score(),proof=check,rtl=sha(txt))
            records[k]=dict(pool[h][1],details=extra,aliases=shared)
        except (ArithmeticError,ValueError) as exc:
            records[k]=dict(error=str(exc)[:127])
    path=a.out/(name+'.json')
    r=dict(config=dict(cfg,source=sha(src),top=s.top,semantics=proof,flags=bool(flags),
                plan=sha(raw([rec.material(),flags]))),decisions=records,setup=note,
                stats=stats,decoder=answer,metrics={},seal=sha(raw([records,answer['out']])))
    if path.exists():
        previous=json.loads(path.read_bytes())
        require(raw(previous['config'])==raw(r['config']) and previous['seal']==r['seal'],'changed run')
        r['metrics']=previous['metrics']
    write(path,r)
    for h,(text,record) in pool.items():
        if a.map and h not in r['metrics']:
            r['metrics'][h]=measure(text,s.top)
            write(path,r)
        x=r['metrics'].get(h,{})
        print(name,[k for k in records if records[k].get('graph')==h],record['score'],
            x.get('area'),x.get('slack'),flush=True)
    r.update(cpu=cpu()-t+answer['cpu'],peak=resource.getrusage(0).ru_maxrss)
    write(path,r)
    print(name,'finished',len(batch),stats.get('shared'),round(r['cpu'],4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('writer')
    for k in ('file','shards','model'):p.add_argument('--'+k,type=Path)
    p.add_argument('--fixed',default='common')
    p.add_argument('--precision',default='int8',choices=['int8'])
    p.add_argument('--only',nargs='+')
    p.add_argument('--flags',default='auto')
    p.add_argument('--motion',default='reverse')
    p.add_argument('--part',default='train',choices=['train','selection','transfer'])
    p.add_argument('--tree',default='bk')
    p.add_argument('--map',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--prior',default='quantized')
    for k,v in dict(start=1472,end=1504,stride=1,budget=6,seed=3159,mode=0,
                 questions=18,inputs=8,beam=3,limit=10,extra=0,cache=96).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

