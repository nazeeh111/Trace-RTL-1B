"""Blind end-to-end evaluation from an ordered synthetic bank.

Separate the first emitted command, best proxy construction and optional
neural completion under its joint readout. Expose every failed command
and do not replace a failed first submission. Charge expanded actions,
not just distinct circuits. Synthesis has no path back to a strategy.
"""
from choose import Bundle,Generator,torch,np,cpu,sha,raw,Path,Counter,code as chooser
from missing import program,write,code as synthesis
from deploy import (start,validate,baselines,arm,db_open,library,read,restore,fetch,stamp,
           time,require,resource,reference,outcome,zlib,gc,argparse,code as direct)
from cpu_scan import session
from contextlib import nullcontext


def code():return sha(Path(__file__).read_bytes()+(chooser()+synthesis()+direct()).encode())


def trial(r,actors,solve,a,lib):
    start=cpu()
    wall=time.monotonic()
    w=r['width']
    values=restore(r)
    bundle=Bundle.make(values,w,lib,a.codes)
    pool={}
    refs={}
    decisions={}
    history={}
    totals={}
    def emit(b,v):
        g=b.graph(w,a.tree)
        h=sha(g.binary())
        pool[h]=g
        return dict(note=v,graph=h,score=g.score())
    for key,b in baselines(values,w,arm(r),lib):refs[key]=emit(b,{})
    shared=cpu()-start
    decoder=0.
    for key,model in actors.items():
        t=cpu()
        if key==a.refine:
            offers,info,queries=program(bundle,model,a.budget,a.seed,a.inputs,a.maximum)
        else:
            offers,info=bundle.act(model,a.budget,a.seed)
            queries=[]
        report=dict(queries=info['requests'],log=info['proposals'])
        timings=dict(plan=info['prediction'],build=info['cpu'])
        proposals={k:emit(*point) for k,point in offers.items()}
        if queries:
            answer=solve({q.id:q.task for k,q in queries})
            finished,count=write(w,queries,answer['out'])
            report.update(completion=count,unique=len(answer['out']),
                          interventions=sum(v['expanded'] for v in answer['out'].values()))
            proposals.update({'cell_'+k:emit(*v) for k,v in finished.items()})
            decoder+=answer['cpu']
            timings['cell']=answer['cpu']
        timings['total']=cpu()-t+timings.get('cell',0)
        decisions[key]=proposals
        history[key]=report
        totals[key]=timings
    t=cpu()
    nodes=validate(values,w,pool)
    proof=cpu()-t
    measurements=outcome(pool) if a.map else {}
    data=dict(reference=refs,proposals=decisions,history=history)
    return dict(parent=r['digest'],data=data,seal=sha(raw(data)),timings=totals,cpu=cpu()-start+decoder,
                wall=time.monotonic()-wall,preparation=shared,proof=proof,nodes=nodes,metrics=measurements)


def statistics(v,total,models,focus):
    d=v['data']
    require(v['seal']==sha(raw(d)),'witness')
    m=v['metrics']
    def area(q):
        if not q:return
        if not m:return q['score'][0]
        x=m[q['graph']]
        if x.get('slack',-1)>=0:return x['area']
    refs=[area(x) for x in d['reference'].values()]
    valid=all(refs)
    total.update(n=1,eligible=valid,mt=len(m),failed=sum('area' not in x for x in m.values()),
               late=sum(x.get('slack',0)<0 for x in m.values()),proof=v['proof'],cpu=v['cpu'])
    for name,r in d['proposals'].items():
        order=d['history'][name]
        z=models.setdefault(name,Counter())
        z.update(charged=order['queries'],cpu=v['timings'][name]['total'],proposed=len(order['log']),
                 feasible=sum(x['fee']>=0 for x in order['log']))
        if name==focus:
            z.update(order.get('completion',{}))
            z['unique']+=order.get('unique',0)
        for k in ('first','best','ticks','cell_first','cell_best'):
            z[k+'.issued']+=int(k in r)
            x=area(r.get(k))
            if valid and x:
                ref=min(refs)
                z.update({k+'.win':x<ref,k+'.valid':1,k+'.pos':max(0.,100*(1-x/ref)),
                          k+'.signed':100*(1-x/ref)})
        if valid and name==focus:
            base=area(r.get('best'))
            alt=area(r.get('cell_best'))
            if base and alt:
                z.update(overlap=1,beat=alt<base,delta=100*(1-alt/base))


def show(total,models,a):
    print('total',{k:round(v,4) for k,v in total.items()},flush=True)
    for name,z in models.items():
        print(name,*[round(z[k],4) for k in ('cpu','charged','feasible','first.issued','first.win',
                 'best.valid','best.win','ticks.win')],*[round(z[k]/total['n'],4)
                 for k in ('first.pos','best.pos','best.signed','ticks.pos')],flush=True)
        if a.refine==name:
            print('completion',*[round(z[k],4) for k in ('unique','solved','programs','changed',
                  'better','cell_first.issued','cell_first.win','cell_best.win','overlap','beat','delta')],flush=True)


def run(a):
    actors,meta=session(a)
    bank=read(a.book)
    lib=library()
    require(set(actors) and (a.refine in actors if a.writer else not a.refine),'actors')
    with (start(a) if a.writer else nullcontext(({},None))) as (hello,solve):
        options={k:v for k,v in vars(a).items() if k not in
                    ('book','start','end','out','stride','model','file','shards')}
        cfg=dict(engine=code(),book=sha(raw(bank)),settings=options,models=meta,
               policy=hello.get('cfg'),technology=stamp() if a.map else None)
        d=db_open(a.out,cfg)
        print(sha(raw(cfg)),hello.get('setup'),flush=True)
        z=Counter()
        reports={}
        for i in range(a.start,a.end,a.stride):
            item=bank['parts'][a.part][i]
            key=item['digest'],a.part,i
            v=fetch(d,key)
            if not v:
                v=trial(item,actors,solve,a,lib)
                with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
            require(v['parent']==key[0],'input identity')
            statistics(v,z,reports,a.refine)
            if z['n']<=2 or z['n']%16==0:
                gc.collect()
                show(z,reports,a)
        show(z,reports,a)
        print('peak',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--model',nargs=3,action='append',default=[])
    p.add_argument('--fixed',nargs='*',default=['random','cheap','bound','wide'])
    p.add_argument('--codes',nargs='+',type=int,default=[0,2,1])
    p.add_argument('--tree',default='bk')
    p.add_argument('--map',action='store_true')
    p.add_argument('--part',choices=['train','selection','transfer'],default='train')
    p.add_argument('--writer')
    p.add_argument('--refine')
    p.add_argument('--file',type=Path)
    p.add_argument('--shards',type=Path)
    p.add_argument('--precision',default='int8')
    for k,v in dict(start=2040,end=2048,stride=1,budget=6,seed=7309,inputs=8,maximum=24,beam=2,
                     limit=9,extra=0,cache=64).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
