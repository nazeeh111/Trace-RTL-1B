"""From complete action sequences to independently mapped and timed results.

Cases are taken in identifier order, fixed before any hardware outcome.
For an ordering request the reference is ascending pin order. For a
product problem it is the balanced AND forest with structural hashing.
"""
from map_cost import measured,validate,stamp,Graph,ROOT,cpu,digest
import sys,time,json,resource,argparse,sqlite3,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from cofactors import axes,construct,records,solve,walk
from axis_model import torch,sha,search,Policy as Axis,signature
from problems import cases,start,version
from play_order import sift,save
sys.path.append(str(ROOT/'factor'))
from divide import moves,reduce_pair,bits,token,load
from incidence import Policy,score_moves,code

def factor(row,method):
    family,tag,initial,_,_=row
    n=len(initial)
    g=Graph(n)
    m,columns=axes(n)
    available=[(value,2*i+2) for i,value in enumerate(initial)]
    demands=defaultdict(list)
    for i,v in enumerate(initial):
        for bit in bits(v):demands[bit].append(i)
    unique=set();keys=[];expected=[]
    for k,inputs in sorted(demands.items()):
        if len(inputs)<2 or tuple(inputs) in unique:continue
        val=m
        for i in inputs:val&=columns[i]
        unique.add(tuple(inputs))
        keys.append(k);expected.append(val)
    references=defaultdict(list)
    def reuse(v,x):
        if v.bit_count()>=2:available.append((v,x))
        elif v:references[v.bit_length()-1].append(x)
    cost=0
    while method!='balanced':
        state=tuple(j for j,_ in available)
        choices=list(moves(state))
        if not choices:break
        scores=score_moves(state,choices,method)
        i,j,p=choices[max(range(len(scores)),key=scores.__getitem__)]
        (b,y),(a,x)=available.pop(j),available.pop(i)
        reuse(a^p,x);reuse(b^p,y);reuse(p,g.AND(x,y))
        available.sort()
        if tuple(v for v,_ in available)!=reduce_pair(state,i,j,p):raise ArithmeticError('pair trace')
        cost+=p.bit_count()-1
    for v,x in available:
        for k in bits(v):references[k].append(x)
    g.out=[g.ALL(references[k]) for k in keys]
    return validate(g.prune(),expected),cost

def order(row,method):
    family,tag,roots,n,goal=row
    table=None
    if isinstance(method,str) and method=='optimal':
        table=records(n,roots,True)
        value,q=solve(table)
        if int(value[0])!=goal:raise ArithmeticError('ordering bound')
        remain=list(range(n));plan=[];mask=0
        while remain:
            k=min(remain,key=lambda i:q[mask,i])
            remain.remove(k);plan.append(k);mask|=1<<k
        cost=goal
    else:
        if method=='sift':
            table=records(n,roots,True)
            plan,_=sift(table,list(range(n)))
            cost=walk(table,plan)
        else:plan,cost,_=search(n,roots,method)
    if cost<goal:raise ArithmeticError('order cost')
    g=Graph(n)
    g.out=construct(g,list(range(2,2*n+2,2)),roots,plan)
    return validate(g.prune(),roots),cost

def select(args):
    if args.task=='order':
        db=start(args.source)
        data=[(a,tag,rows,n,k) for a,_,tag,n,rows,k in cases(db,'unseen')]
        db.close()
        return data[:args.count]
    with sqlite3.connect(f'file:{args.source}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(token(),):raise ValueError('version')
        data=sorted(((k,tag,x,len(x),max(y)) for t,k,tag,x,y in load(db) if t=='mixed'),key=lambda z:z[1])
        return data[:args.count]

def model(args):
    if args.task=='order':
        controls=['natural','size','influence','swap','lookahead','sift','optimal']
        factory=Axis
    else:
        controls=['balanced','equal','greedy','lookahead']
        factory=Policy
    methods={v:v for v in controls}
    traces={}
    for name,path,mode in args.arm:
        if name in methods or not name.replace('-','').isalnum() or mode not in ('normal','mask','int8'):
            raise ValueError('arm')
        methods[name]=factory(path,int8=mode=='int8',mask=mode=='mask')
        traces[name]=dict(sha=sha(path),mode=mode)
    return methods,traces

def summarize(rows,base):
    result={}
    modes=sorted(rows[0][2])
    for name in modes:
        a=Counter()
        v=Counter()
        for family,tag,costs in rows:
            x,t,p,*_=costs[base]
            y,s,q,*_=costs[name]
            ok=min(t,s)>=0
            raw=min(x,y) if ok else x
            a.update(cases=1,before=x,proposed=y,kept=raw,smaller=int(y<x and ok),larger=int(y>x),
                     equal=int(y==x),late=int(not ok),logic_cost=q,reference_cost=p,
                     slack_before=t,slack_after=s)
            for m in modes:
                z,u,*_=costs[m]
                original=min(z,x) if min(t,u)>=0 else x
                metric=v.setdefault('vs-'+m,Counter())
                metric.update(benefit=original-raw,win=int(raw<original),loss=int(raw>original))
        result[name]=dict(a,gain=1.-a['kept']/a['before'],raw_gain=1.-a['proposed']/a['before'],comparisons=dict(v))
    return result

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    data=select(args)
    if len(data)!=args.count:raise ValueError('sample count')
    policies,config=model(args)
    base=next(iter(policies))
    make=order if args.task=='order' else factor
    cfg=dict(code=sha(Path(__file__)),mapper=stamp(),data=version() if args.task=='order' else token(),
             policy=signature() if args.task=='order' else code(),task=args.task,reference=base,
             count=args.count,batch=args.batch,methods=list(policies),weights=config,
             manifest=digest(repr(data).encode()))
    print('start',args.task,len(data),cfg['manifest'],flush=True)
    allrows=[];timers=Counter()
    for off in range(0,len(data),args.batch):
        path=args.out/('part-%05d.json'%off)
        if path.exists():
            part=json.loads(path.read_text())
            if part['config']!=cfg:raise ValueError('changed settings')
        else:
            tic=cpu();wall=time.monotonic();elapsed=Counter()
            rows=[];graphs={}
            for row in data[off:off+args.batch]:
                context={}
                for name,policy in policies.items():
                    t=cpu()
                    g,value=make(row,policy)
                    key=digest(g.binary())
                    graphs[key]=g
                    context[name]=[key,value]
                    elapsed[name]+=cpu()-t
                rows.append([row[0],row[1],context])
            keys=sorted(graphs)
            by={}
            t=cpu()
            for j in range(0,len(keys),24):
                selection=keys[j:j+24]
                metrics=measured([graphs[k] for k in selection])
                by.update(zip(selection,metrics,strict=True))
            elapsed.update(mapping=cpu()-t,cpu=cpu()-tic,wall=time.monotonic()-wall,unique=len(keys))
            for family,tag,items in rows:
                for name,(k,p) in items.items():
                    a,s,net=by[k]
                    items[name]=[a,s,p,k,net]
            part=dict(config=cfg,times=elapsed,rows=rows)
            save(path,part)
        allrows.extend(part['rows']);timers.update(part['times'])
        if off%(args.batch*4)==0:print('measured',len(allrows),timers['unique'],round(timers['cpu'],2),flush=True)
    summary=summarize(allrows,base)
    by_family={k:summarize([r for r in allrows if r[0]==k],base) for k in sorted({v[0] for v in allrows})}
    save(args.out/'report.json',dict(config=cfg,summary=summary,by_family=by_family,time=timers,gpu_seconds=0,
        rss_kib=max(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))))
    for name,v in summary.items():print(name,v['smaller'],v['larger'],v['gain'],v['raw_gain'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['order','factor'])
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('--arm',action='append',nargs=3,default=[])
    p.add_argument('--count',type=int,default=384)
    p.add_argument('--batch',type=int,default=16)
    run(p.parse_args())
