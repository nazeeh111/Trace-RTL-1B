"""Compare complete decision sequences with exact and sifting controls."""
from axis_model import rank,search,Policy,sha,torch,signature
from cofactors import np,records,solve,walk,trail,gather
from problems import cases,start,version
from collections import Counter,defaultdict
from pathlib import Path
import time,json,resource,hashlib,argparse

def save(path,record):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    temp.replace(path)

def sift(table,order):
    """One complete variable-sifting pass with both directions explored.

    The per-layer cost depends on the set above the layer. Two adjacent
    variables can therefore trade places by reevaluating only two arcs.
    """
    n=len(order)
    previous=walk(table,order)
    count=n
    for x in range(n):
        now=order.index(x)
        remaining=[j for j in order if j!=x]
        mask=0;prices=[]
        for j in remaining:
            prices.append(int(table[mask,x,14]))
            mask|=1<<j
        prices.append(int(table[mask,x,14]))
        without=[0];with_x=[]
        mask=0
        for j in remaining:
            without.append(without[-1]+int(table[mask,j,14]))
            with_x.append(int(table[mask|1<<x,j,14]))
            mask|=1<<j
        count+=n+2*(n-1)
        best=now;price=previous;suffix=sum(with_x)
        for k in range(n):
            cost=prices[k]+without[k]+suffix
            if k==now and cost!=previous:raise ArithmeticError('sifting divergence')
            if cost<price:price=cost;best=k
            if k<n-1:suffix-=with_x[k]
        order=remaining[:best]+[x]+remaining[best:]
        previous=price
    if previous!=walk(table,order):raise ArithmeticError('cost mismatch')
    return order,count

def plan(batch,method):
    """Use only two levels of observations at each decision.

    The lattice is cached to compare many methods on identical examples.
    Live replay computes each input afresh, with no access to the teacher.
    """
    n=batch[0].shape[1]
    b=len(batch)
    rest=[list(range(n)) for _ in batch]
    routes=[[] for _ in batch];masks=[0]*b
    data=np.stack(batch)
    for k in range(n,1,-1):
        ids=np.asarray(rest)
        mask=np.asarray(masks)[:,None]
        rows=np.concatenate([mask,mask|(1<<ids)],1)
        obs=data[np.arange(b)[:,None,None],rows[:,:,None],ids[:,None,:]]
        if method=='exact':
            pick=[int(solve(tbl)[1][m,idx].argmin()) for tbl,m,idx in zip(batch,masks,rest)]
        else:pick=rank(obs,method).argmin(1)
        for i,j in enumerate(pick):
            chosen=rest[i].pop(int(j))
            masks[i]|=1<<chosen
            routes[i].append(chosen)
    return [seq+left for seq,left in zip(routes,rest,strict=True)]

def result(rows):
    pools=defaultdict(Counter);costs={}
    for family,tag,oracle,arms in rows:
        costs[tag]={}
        for name,(score,path) in arms.items():
            pools[name].update(n=1,best=oracle,optimal=int(score==oracle),achieved=score,
                               excess=score-oracle,first_optimal=int(path[1]))
            costs[tag][name]=score
    for key,a in pools.items():
        a.update(gap=a['excess']/a['best'],rate=a['optimal']/a['n'])
    for name in pools:
        for base in ('natural','swap','lookahead','natural-sift','swap-sift'):
            if base not in pools or name==base:continue
            diff=[c[name]-c[base] for c in costs.values()]
            pools[name]['vs-'+base]=dict(delta=sum(diff),better=sum(d<0 for d in diff),worse=sum(d>0 for d in diff))
    return dict(pools)

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    db=start(args.source)
    requests=list(cases(db,args.split));db.close()
    if args.count:requests=requests[:args.count]
    methods={s:s for s in ['natural','influence','size','support','swap','lookahead']}
    meta=dict(dataset=version(),code=sha(Path(__file__)),model=signature(),fold=args.split,arms={},
              count=len(requests),batch=args.batch,manifest=hashlib.sha256(repr(requests).encode()).hexdigest())
    for name,path,mode in args.arm:
        if mode not in ('normal','int8','mask') or name in methods or not name.replace('-','').isalnum():
            raise ValueError('method')
        methods[name]=Policy(path,int8=mode=='int8',mask=mode=='mask')
        meta['arms'][name]=dict(mode=mode,sha=sha(path))
    groups=defaultdict(list)
    for entry in requests:groups[entry[3]].append(entry)
    allrows=[];elapsed=Counter();live=Counter();starts=time.monotonic()
    print('test',len(requests),meta['manifest'],flush=True)
    for n,entries in sorted(groups.items()):
        for start_at in range(0,len(entries),args.batch):
            target=args.out/f'part-{n}-{start_at:05}.json'
            current=entries[start_at:start_at+args.batch]
            if target.exists():
                part=json.loads(target.read_text())
                if part['meta']!=meta:raise ValueError('configuration')
            else:
                times=Counter();checks=Counter()
                p0=time.process_time();tic=time.monotonic()
                tables=[records(n,r,True) for _,_,_,_,r,_ in current]
                truths=[solve(table) for table in tables]
                first=[q[0] for v,q in truths]
                times['teacher']=time.process_time()-p0
                results=[[k,tag,best,{}] for k,seed,tag,_,r,best in current]
                for name,policy in methods.items():
                    tick=time.process_time()
                    orders=plan(tables,policy)
                    times[name]=time.process_time()-tick
                    for i,(row,tbl,order) in enumerate(zip(results,tables,orders,strict=True)):
                        goal=row[2]
                        if truths[i][0][0]!=goal:raise ArithmeticError('oracle')
                        if start_at==0 and i<2:
                            t=time.process_time()
                            fresh,price,_=search(n,current[i][4],policy)
                            checks[name]+=time.process_time()-t
                            if price!=walk(tbl,fresh) or price!=trail(n,current[i][4],fresh):
                                raise ArithmeticError('fresh replay')
                            if name!='natural' and price!=walk(tbl,order):checks['batch-differences']+=1
                            checks['checks']+=1
                        for suffix in ('','-sift'):
                            if suffix:
                                t=time.process_time()
                                order,_=sift(tbl,order)
                                times['sift']+=time.process_time()-t
                            paid=walk(tbl,order)
                            if paid<goal:raise ArithmeticError('oracle violation')
                            row[3][name+suffix]=[paid,[order,int(first[i][order[0]]==goal)]]
                times.update(total=time.process_time()-p0,wall=time.monotonic()-tic)
                part=dict(meta=meta,rows=results,times=times,online=checks)
                save(target,part)
            allrows.extend(part['rows'])
            elapsed.update(part['times'])
            live.update(part['online'])
            if start_at%(args.batch*4)==0:print(n,start_at,len(allrows),elapsed['total'],flush=True)
    report=dict(input=meta,summary=result(allrows),times=elapsed,live=live,
        by_family={k:result([r for r in allrows if r[0]==k]) for k in sorted({r[0] for r in allrows})},
        gpu_seconds=0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        current_wall=time.monotonic()-starts)
    save(args.out/'report.json',report)
    for name,v in report['summary'].items():
        print(name,v['optimal'],v['excess'],round(v['gap'],6),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument(k,type=Path)
    p.add_argument('--split',choices=['dev','unseen'],default='unseen')
    p.add_argument('--count',type=int)
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--arm',action='append',nargs=3,default=[])
    run(p.parse_args())
