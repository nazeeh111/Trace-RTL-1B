"""Measure complete, equivalent programs from a diverse bounded search."""
from rect_data import read,json,Path,hashlib,argparse,Counter,random
from rectangles import (fingerprint,catalog,prune,proxies,realize,original,check_graph,math)
import sys,shutil,time,resource
sys.path.append(str(Path(__file__).resolve().parents[1]/'order'))
from map_cost import measured,cpu,stamp

def sha(data):return hashlib.sha256(data).hexdigest()
def dump(obj):return json.dumps(obj,allow_nan=False,sort_keys=True,separators=(',',':')).encode()

def code():return sha(Path(__file__).read_bytes()+fingerprint().encode()+stamp().encode())

def greedy(t,inv,rng,i):
    options=catalog(t,inv)
    if not options:return
    rest=t.residual(inv)
    fixed=(0.,1.,2.,1.,.3)[i%5]
    bias=(.7,1.,1.5,2.)[i%4]
    noise=(0 if i<5 else rng.choice([.25,.45,.8]))
    seq=[];paid=set()
    while rest:
        best=-1;pick=None
        for j,term in enumerate(options):
            count=(rest&term.cells).bit_count()
            if not count:continue
            cost=term.cost+(fixed*term.fixed/t.lanes if term.b not in paid else 0.)
            value=count**bias/cost
            if noise:value*=math.exp(rng.uniform(-noise,noise))
            if value>best:best=value;pick=j
        if pick is None:raise ArithmeticError('cover')
        seq.append(pick);paid.add(options[pick].b)
        rest&=~options[pick].cells
    return prune((inv,seq),t)

def proposals(t,seed,k):
    teacher=original(t)
    if not teacher:return []
    keep=[teacher];seen={teacher}
    rng=random.Random(seed)
    for i in range(44):
        for inv in [teacher[0],1-teacher[0]]:
            v=greedy(t,inv,rng,i)
            if v and v not in seen:
                seen.add(v);keep.append(v)
        if len(keep)>=3*k:break
    # Retain the symbolic witness, near-optimal proxy and diverse covers.
    def cost(q):return proxies(t,q)[0]
    order=sorted(keep[1:],key=cost)
    top=[teacher,*order[:k//2]]
    if len(top)<k and len(top)<len(keep):
        tail=order[k//2:]
        top+=rng.sample(tail,min(len(tail),k-len(top)))
    return top

def block(data,count):
    before=cpu();tic=time.monotonic()
    graphs={};rows=[];summary=Counter()
    for name,seed,t in data:
        programs=[]
        for q in proposals(t,seed,count):
            g=realize(t,q)
            check_graph(t,g)
            sig=sha(g.binary())
            graphs.setdefault(sig,g)
            programs.append(dict(program=q,digest=sig,graph=g.score(),estimate=proxies(t,q)))
        rows.append(dict(key=name,candidates=programs))
        summary.update(tasks=1,represented=int(bool(programs)),multiple=int(len(programs)>1),programs=len(programs))
    begin=cpu();keys=sorted(graphs)
    metrics={}
    for j in range(0,len(keys),48):
        batch=keys[j:j+48]
        costs=measured([graphs[q] for q in batch])
        metrics.update(zip(batch,costs,strict=True))
    summary.update(distinct=len(graphs),mapping_cpu=cpu()-begin)
    for row in rows:
        candidates=row['candidates']
        for r in candidates:
            a,s,h=metrics[r['digest']]
            if not a>0 or s is None:raise ArithmeticError('incomplete measurement')
            r.update(area=a,slack=s,netlist=h)
        if candidates:
            base=candidates[0]
            valid=[r for r in candidates if r['slack']>=0]
            best=min([v['area'] for v in valid]+[base['area']])
            summary.update(initial=base['area'],best=best,win=int(best<base['area'] and base['slack']>=0))
    return dict(rows=rows,stats=summary,cpu=cpu()-before,wall=time.monotonic()-tic)

def config(path,count,step):
    identity,sets=read(path)
    return dict(data=identity,count=count,step=step,version=code()),sets

def run(args):
    cfg,groups=config(args.data,args.count,args.step)
    if args.step<1 or not 0<=args.id<args.jobs:raise ValueError('partition')
    args.out.mkdir(parents=True,exist_ok=True)
    print(cfg,args.id,args.jobs,flush=True)
    n=0
    for fold in args.folds:
        total=Counter();cases=groups[fold]
        for lo in range(0,len(cases),args.step):
            if lo//args.step%args.jobs!=args.id:continue
            f=args.out/f'{fold}-{lo:05d}.json'
            if f.exists():
                row=json.loads(f.read_text())
                if row['meta']!=cfg:raise ValueError('stale observation')
            else:
                if shutil.disk_usage(args.out).free<2<<30:raise OSError('disk reserve')
                row=block(cases[lo:lo+args.step],args.count)
                row.update(meta=cfg,offset=lo,fold=fold)
                tmp=f.with_suffix('.writing')
                tmp.write_bytes(dump(row)+b'\n')
                tmp.replace(f)
                n+=1
            total.update(Counter(row['stats']))
            total.update(cpu=row['cpu'],wall=row['wall'])
            if n%4==1 or (lo//args.step+args.jobs)*args.step>=len(cases):
                print(fold,lo,total['multiple'],total['distinct'],total['win'],round(total['cpu'],2),
                    round(total['wall'],2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            if args.until and n>=args.until:return
        print(fold,dict(total),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--step',type=int,default=12)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--id',type=int,default=0)
    p.add_argument('--until',type=int,default=0)
    p.add_argument('--folds',nargs='+',default=['dev','fit'])
    run(p.parse_args())

