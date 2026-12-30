"""Turn predicted output correspondences into actual verified circuits.

One construction per pivot and a common dynamic-programming anchor.
Select before revealing any ABC measurements. The reported best-in-union
is a diagnostic and has no equal-budget interpretation.
"""
from transport_net import (torch,np,observe,load,assign,code,Path,check,Puzzle,Counter,sha,raw)
from fold import restore,read,realize,replay,risk
from affinity import solve
from collect_bus import measured,cpu,open_db,dump,load as unpack,fetch,stamp
from itertools import islice
import argparse,time,resource,copy,math,json


def protocol():return sha(Path(__file__).read_bytes()+code().encode())


CLASSIC=('identity','mirror','rotate','reweight','reuse','diagonal')


def classical(p,label):
    if label in CLASSIC[:4]:return solve(p.t,p.p,p.change,label)[2]
    if label in ('reuse','diagonal'):
        i,j,count,eligible,n=p.edges()
        emphasis=1/(1+eligible) if label=='reuse' else np.ones(len(i))
        bill=np.bincount(i,weights=emphasis,minlength=p.n*p.n)
        perm=assign(np.eye(p.n)-bill.reshape(p.n,p.n))
        return perm.tolist()
    raise ValueError('unknown policy')


@torch.no_grad()
def propose(p,model):
    if isinstance(model,str):return classical(p,model),0.
    policy,mode=model
    z,prio=policy(observe(p))
    mat=z[-1].numpy()
    if mode=='scramble':
        # Same network and inputs with score-to-lane correspondence broken.
        rng=np.random.default_rng(41179+100*p.p+p.n)
        order=rng.permutation(p.n)
        mat=mat[order][:,order]
    check(np.isfinite(mat).all(),'invalid output')
    return assign(mat).tolist(),float(prio)


def methods(args,arms):
    cfg={}
    for expr in args:
        name,text=expr.split('=',1)
        check(name not in arms and name.isidentifier(),'arm label')
        parts=text.split('@')
        path=Path(parts[0])
        variant=parts[1] if len(parts)>1 else 'network'
        check(len(parts)<=2 and variant in ('local','uniform','network','scramble'),'variant')
        net,meta=load(path)
        if variant in ('local','uniform'):net.mode=variant
        cfg[name]=dict(digest=sha(path.read_bytes()),variant=variant,metadata=meta)
        arms[name]=(net,variant)
    return cfg


def design(t,policies,slots):
    cache={}
    graphs={}
    arms={}
    charges={}
    def construct(actions):
        tag=sha(raw(actions))
        if tag not in cache:
            start=cpu()
            g,item=realize(t,actions)
            cost=cpu()-start
            graphs[item['graph']]=g
            cache[tag]=(item,cost)
        return cache[tag]
    first,base_cost=construct([])
    for name,policy in policies.items():
        start=cpu()
        order=[]
        for pivot in range(t.selectors):
            puzzle=Puzzle(t,pivot)
            perm,priority=propose(puzzle,policy)
            order.append((puzzle.action(perm),dict(priority=priority,price=puzzle.price(np.array(perm)),
                          plain=puzzle.price(np.arange(puzzle.n)))))
        decision=cpu()-start
        results=[dict(first,guess={})]
        work=base_cost
        for action,guess in order:
            record,spent=construct([action])
            results.append(dict(record,guess=guess))
            work+=spent
        # Use exactly the same ranking formula and tie breaking
        # independent of how a mapping was generated.
        seen=set()
        selected=[]
        for item in sorted(results,key=lambda x:x['price']):
            key=item['graph']
            if key in seen:continue
            seen.add(key)
            if len(selected)<slots:selected.append(item)
        arms[name]=selected
        charges[name]=dict(proposal=decision,construct=work,unique=len(seen),visits=len(results),
                           ups=sum(r['guess']['price']>r['guess']['plain'] for r in results[1:]),
                           lower=sum(r['price']<first['price'] for r in results[1:]))
    return first,arms,charges,graphs


def run(t,policies,slots,do_measure):
    start=cpu()
    first,arms,charges,graphs=design(t,policies,slots)
    planned=cpu()-start
    pool={first['graph']:first}
    for options in arms.values():
        for item in options:pool[item['graph']]=item
    costs={}
    tick=cpu()
    if do_measure:
        ids=iter(pool)
        while group:=list(islice(ids,min(10,max(1,600//t.width)))):
            values=measured([graphs[h] for h in group])
            for h,(area,slack,digest) in zip(group,values,strict=True):
                check(area>0 and -100.<slack<=2 and len(digest)==64,'technology result')
                costs[h]=[area,slack,digest]
    return dict(first=first,arms=arms,charges=charges,construct_cpu=planned,measure_cpu=cpu()-tick,
                physical=costs,pool=len(pool),generated=len(graphs))


def choice(item,key,slots):
    if key=='anchor':return [item['first']]
    return item['arms'][key][:slots]


def price(item,row,tech):
    if not tech:return row['price']
    v=item['physical'][row['graph']]
    return None if v[1]<0. else v[0]


def pick(item,keys,slots,tech):
    baseline=price(item,item['first'],tech)
    valid=[(v,row) for k in keys for row in choice(item,k,slots) if (v:=price(item,row,tech)) is not None]
    if baseline is None or not valid:return baseline,None
    best,row=min(valid,key=lambda x:x[0])
    return (best,row) if best<baseline else (baseline,None)


def compare(rows,names,slots,tech,classic):
    groups={}
    for item in rows:
        anchor=price(item,item['first'],tech)
        gate,_=pick(item,classic,slots,tech)
        for k in ['anchor',*names,'classical_union','all_union']:
            keys=classic if k=='classical_union' else names if k=='all_union' else [k]
            value,select=pick(item,keys,slots,tech)
            counts=groups.setdefault(k,Counter())
            counts.update(n=1)
            if anchor is None:continue
            counts.update(eligible=1,win=int(value<anchor),sum=value,
                          gain=(anchor-value)/anchor,over_classic=int(value<gate),
                          under_classic=int(value>gate),paired=(gate-value)/gate)
            if select and select['guess']['price']>select['guess']['plain']:
                counts.update(growth=1)
    return {k:dict(c,avg=c['gain']/len(rows),versus_classical_union=c['paired']/len(rows)) for k,c in groups.items()}



def verify_item(t,item,arms,slots,tech):
    check(set(item['arms'])==set(arms)==set(item['charges']),'arm coverage')
    checked=set()
    for k in ['anchor',*arms]:
        options=choice(item,k,slots+1)
        check(0<len(options)<=slots and len(set(x['graph'] for x in options))==len(options),'slots')
        for obj in options:
            k0=obj['graph']
            if k0 in checked:continue
            checked.add(k0)
            recipe={k:v for k,v in obj.items() if k!='guess'}
            replay(t,recipe)
            if tech:
                area,slack,digest=item['physical'][k0]
                check(0<area<1e6 and -100<slack<=2 and len(digest)==64,'bad measurement')
    check(set(item['physical'])==(checked if tech else set()) and item['pool']==len(checked),'bad pool')


def evaluate(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=read(a.data)
    chosen=book['parts'][a.part][:a.limit]
    check(len(chosen)>0 and 0<=a.lane<a.lanes and 1<=a.slots<=3,'parameters')
    arms={k:k for k in a.controls}
    info=methods(a.models,arms)
    settings=dict(manifest=sha(raw(book)),version=protocol(),part=a.part,slots=a.slots,
                  timing=stamp() if a.measure else None,models=info,controls=a.controls)
    db=open_db(a.out,settings)
    units=[]
    counts=Counter()
    print(sha(raw(settings)),len(chosen),len(arms),flush=True)
    for j,r in enumerate(chosen):
        if j%a.lanes!=a.lane:continue
        start=cpu()
        w=time.monotonic()
        item=fetch(db,r)
        if not item:
            check(not a.verify,'missing result')
            t=restore(r)
            body=run(t,arms,a.slots,a.measure)
            item=dict(record=r,cpu=cpu()-start,wall=time.monotonic()-w,**body)
            with db:db.execute("insert into trials values(?,?,?,?)",(r['hash'],a.part,j,dump(item)))
        if a.verify:verify_item(restore(r),item,arms,a.slots,a.measure)
        units.append(item)
        counts.update(n=1,cpu=item['cpu'],wall=item['wall'],mapping_cpu=item['measure_cpu'],
                       distinct=item['pool'],constructed=item['generated'])
        if counts['n']%20==0 or counts['n']==1:
            print(j,r['family'],len(units),round(counts['cpu'],3),counts['distinct'],flush=True)
    out={}
    for measured_ in range(1+int(a.measure)):
        for slot in sorted({1,a.slots}):
            tables=compare(units,list(arms),slot,measured_,a.controls)
            key=('mapped' if measured_ else 'proxy')+str(slot)
            out[key]=tables
            for k,v in tables.items():
                print(key,k,v.get('win',0),v.get('growth',0),round(100*v['avg'],4),v.get('over_classic',0),
                      v.get('under_classic',0),round(100*v['versus_classical_union'],5))
    print('actual',dict(counts),resource.getrusage(0).ru_maxrss)
    if a.report:
        check(a.lanes==1,'full sample for report')
        summary=dict(settings=settings,counts=counts,summary=out,record_hash=sha(raw(units)))
        if a.verify:check(raw(summary)==a.report.read_bytes(),'summary changed')
        else:a.report.write_bytes(raw(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--report',type=Path)
    p.add_argument('--models',nargs='*',default=[])
    p.add_argument('--controls',choices=CLASSIC,nargs='+',default=list(CLASSIC))
    p.add_argument('--part',choices=['train','selection'],default='selection')
    for k,d in dict(limit=140,slots=1,lanes=1,lane=0).items():p.add_argument('--'+k,type=int,default=d)
    for k in ('measure','verify'):p.add_argument('--'+k,action='store_true')
    evaluate(p.parse_args())
