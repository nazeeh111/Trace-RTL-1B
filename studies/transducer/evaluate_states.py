"""Independent remapping of circuits after all code choices are frozen.

For each design, only the exact residual transitions are given to the
generator. An independent backward Shannon graph supplies the proof
target. No reported proxy saving is a deployment decision.
"""
from programs import (generate,canonical,equivalent,code as builder,sha,raw,Path,np,
                      torch,Counter,time,require,Universe,construct)
from predictor import restore
from machines import load,reconstruct
from coordinates import STANDARD
from interventions import (db_open,validate,outcome,stamp,cpu,code as measurement)
from squares import mapped
import argparse,resource,json,zlib,re


def code():
    return sha(Path(__file__).read_bytes()+(builder()+measurement()).encode())


def candidates(a,table):
    methods={}
    if a.classic:
        for k in STANDARD:methods[k]=('standard',k,1)
        methods['response']=('response',None,1)
        methods['analytic']=('analytic',None,1)
    for name,net in table.items():
        require(name not in methods,'name collision')
        methods[name]=('actor',net,1)
    for k in a.widths:
        require(8<=k<=128,'search slots')
        if a.classic:
            methods['analytic.'+str(k)]=('analytic',None,k)
            methods['sample.'+str(k)]=('random',None,k)
        for name,net in table.items():methods[name+'.'+str(k)]=('actor',net,k)
    require(methods,'empty protocol')
    return methods


def resources(a,book):
    networks={}
    costs={}
    for name in a.model:
        k,filename=name.split('=',1)
        require(k.isidentifier() and k not in networks and k not in ('source','sample','analytic',*STANDARD),
                'role assignment')
        path=Path(filename)
        net,meta=restore(path)
        networks[k]=net
        costs[k]=dict(sha=sha(path.read_bytes()),info=meta)
    roles=candidates(a,networks)
    cfg=dict(version=code(),manifest=sha(raw(book)),nets=costs,
             library=stamp(),actors=list(roles),part=a.part,start=a.start,end=a.end,
             classic=a.classic,widths=a.widths,measured=a.measure,seed=a.seed)
    return roles,cfg


def remap(chain,pool):
    """Time every nonconstant sink. Full truth proof precedes projection.

    Exact reachability of every local row makes a constant local column
    a proof of constancy for that output. Keep the entire interface in
    each stored graph. Projection is only for the fast ABC cost labels,
    whose wrapper cannot represent a constant BLIF pseudo-cell.
    """
    from copy import copy
    constants={k:int(v!=0) for t in chain.stages for k,v in zip(t.ports,t.values,strict=True)
               if v in (0,(1<<t.rows)-1)}
    active=[i for i in range(chain.outputs) if i not in constants]
    if not active:return {h:dict(error='all constant') for h in pool},constants
    tasks={}
    for h,g in pool.items():
        if constants:
            sub=copy(g)
            sub.out=[g.out[j] for j in active]
            tasks[h]=sub.prune()
        else:tasks[h]=g
    try:result=outcome(tasks)
    except KeyError as exc:
        if exc.args not in (('_const0_',),('_const1_',)):raise
        return {h:dict(error='unresolved constant') for h in tasks},constants
    return result,constants


def trial(row,roles,a):
    start=time.monotonic()
    tick=cpu()
    chain=reconstruct(row)
    origin=canonical(chain)
    signature=sha(origin.binary())
    pool={signature:origin}
    prepare=cpu()-tick
    seed=a.seed+int(row['digest'][:16],16)
    stats={}
    for key,(k,net,slots) in roles.items():
        g,info=generate(chain,k,net=net,limit=slots,seed=seed)
        pool[info['result']['hash']]=g
        stats[key]=info
    sealed=sha(raw({k:v['result'] for k,v in stats.items()}))
    proposals=cpu()-tick
    result=dict(digest=row['digest'],origin=signature,decisions=stats,sealed=sealed,
                candidates=len(pool),prepare=prepare,construct=proposals)
    try:
        result['bdd']=equivalent(chain,pool.values())
    except ValueError as e:
        if str(e) not in ('operation cap','decision node cap'):raise
        result['failure']=str(e)
    else:
        t=cpu()
        if a.measure:result['metrics'],result['constant_outputs']=remap(chain,pool)
        result['measurement']=cpu()-t
    return dict(result,cpu=cpu()-tick,wall=time.monotonic()-start)


def recover(item,c):
    original=canonical(c)
    require(item['origin']==sha(original.binary()),'reference')
    require(item['sealed']==sha(raw({k:v['result'] for k,v in item['decisions'].items()})),'seal')
    graphs={item['origin']:original}
    for role,v in item['decisions'].items():
        graph,summary=construct(c,list(map(tuple,v['program'])))
        require(v['result']==summary,'different program')
        graphs[summary['hash']]=graph
    if 'failure' not in item:
        require(equivalent(c,graphs.values())==item['bdd'],'replay')
        if 'metrics' in item:require(set(item['metrics'])==set(graphs),'measurements')
    return graphs


def accumulate(item,totals):
    if 'failure' in item:return
    for name,z in item['decisions'].items():
        q=z['result']
        counter=totals.setdefault(name,Counter())
        counter.update(n=1,proxy=q['units'],aig=q['aig'],cpu=z['cpu'],
                     codes=q['coordinates'],calls=z['calls'],transitions=z['transitions'])
        if 'metrics' in item:
            r=item['metrics'][q['hash']]
            area=mapped(r)
            if area:counter.update(clean=1,area=area)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    book=load(a.book)
    roles,cfg=resources(a,book)
    if a.freeze:
        if a.write:
            with a.freeze.open('xb') as f:f.write(raw(cfg))
            print('frozen',sha(raw(cfg)))
            return
        require(raw(cfg)==a.freeze.read_bytes(),'unregistered change')
    require((a.part=='selection' or a.freeze) and not a.write,'register the transfer run')
    d=db_open(a.out,cfg)
    counters=Counter()
    actors={}
    print('cohort',sha(raw(cfg)),list(roles))
    for i,row in enumerate(book['parts'][a.part][a.start:a.end],a.start):
        if (i-a.start)%a.lanes!=a.lane:continue
        key=(row['digest'],a.part,i)
        q=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
        if q:
            r=json.loads(zlib.decompress(q[0]))
            require(r['digest']==row['digest'],'wrong parent')
            if a.audit:recover(r,reconstruct(row))
        else:
            require(not a.audit,'missing case')
            r=trial(row,roles,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(r),3)))
        counters.update(n=1,cpu=r['cpu'],wall=r['wall'],calls=r['candidates'],
                        mapping=r.get('measurement',0.),failed=int('failure' in r),
                        errors=sum('error' in x for x in r.get('metrics',{}).values()))
        accumulate(r,actors)
        if counters['n']<=2 or counters['n']%20==0:print(i,dict(counters),flush=True)
    for k,h in actors.items():print(k,dict(h))
    print('total',dict(counters),'rss',resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--model',nargs='*',default=[])
    p.add_argument('--widths',nargs='*',type=int,default=[])
    p.add_argument('--part',choices=['selection','transfer'],default='selection')
    p.add_argument('--classic',action='store_true')
    p.add_argument('--measure',action='store_true')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--freeze',type=Path)
    p.add_argument('--write',action='store_true')
    for k,v in dict(start=0,end=250,seed=439,lane=0,lanes=1).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    require(0<=a.start<a.end and a.end<=(250 if a.part=='selection' else 100)
           and 0<=a.lane<a.lanes,'invalid cohort')
    run(a)

