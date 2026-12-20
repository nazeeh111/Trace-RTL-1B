"""Deterministic arithmetic problems and paired implementation labels.

Partition the original generator families and widths before producing
a single prefix schedule. No external repositories or file names enter
training. Development widths interpolate within the training families.
The transfer set reserves both new functions and entirely new widths.
"""
from scan import ROOT,Path,Graph,realize,mutate,schedule,stamp,digest,TREES,RAILS,sys,random
import json,itertools,os,time,resource,argparse,shutil
sys.path.append(str(ROOT/'order'))
from map_cost import measured,stamp as engine,LIB_HASH,cpu

FIT=(8,10,12,13,15,16,17,19,20,21,24,26,27,28,30,31,32,35,36,38,40,42)
DEV=(11,18,25,34,39)
TEST=(23,29,33,37,44,48,56,64)
KNOWN=('adder','decremented','pluscin','addsub','masked','inverted')
UNSEEN=('absolute','saturate','enable','average','condition')
BASES=('ripple','brent','kogge','sklansky','han','block2')

def families():
    groups={}
    for split,widths,modes in [('fit',FIT,KNOWN),('dev',DEV,KNOWN),('unseen',TEST,UNSEEN)]:
        groups[split]=list(itertools.product(widths,modes))
    if len(set(FIT+DEV+TEST))!=len(FIT+DEV+TEST) or set(KNOWN)&set(UNSEEN):
        raise ArithmeticError('partitions overlap')
    return groups

def shape(task):
    n,op=task
    if op not in KNOWN+UNSEEN or not 4<=n<=128:raise ValueError('task')
    extra=dict(pluscin=1,addsub=1,masked=2,inverted=2,enable=2,condition=2).get(op,0)
    g=Graph(2*n+extra)
    a=list(range(2,2*n+2,2));b=list(range(2*n+2,4*n+2,2))
    ctrl=list(range(4*n+2,2*g.n+2,2))
    ci=0;sub=None
    if op=='decremented':
        # a + ~b is a - b - 1, including the borrow-in.
        b=[x^1 for x in b]
    elif op=='pluscin':ci=ctrl[0]
    elif op=='addsub':sub=ctrl[0]
    elif op=='masked':
        a=[g.AND(x,ctrl[0]) for x in a]
        b=[g.AND(x,ctrl[1]) for x in b]
    elif op=='inverted':
        a=[g.XOR(x,ctrl[0]) for x in a]
        b=[g.XOR(x,ctrl[1]) for x in b]
        ci=ctrl[1]
    elif op=='absolute':
        # a + |b|, with a conditional negation fused into the carry-in
        ci=b[-1]
        b=[g.XOR(x,ci) for x in b]
    elif op=='enable':
        sub=ctrl[0]
        b=[g.AND(x,ctrl[1]) for x in b]
    elif op=='condition':
        sub=ctrl[1]
        a=[g.XOR(x,ctrl[0]) if k%3!=2 else g.AND(x,ctrl[0]) for k,x in enumerate(a)]
    return g,a,b,ci,sub

def circuit(task,plan):
    g,a,b,ci,sub=shape(task)
    z,co=realize(g,a,b,ci,plan,sub)
    op=task[1]
    if op=='saturate':g.out=[g.OR(x,co) for x in z]
    elif op=='average':g.out=z[1:]+[co]
    elif op=='absolute':g.out=z
    else:g.out=z+[co]
    return g.prune()

def initial(task,total,seed):
    n=task[0]
    r=random.Random(seed*1877+int(digest(str(task).encode())[:10],16))
    used=set();choices=[]
    for i in range(20*total):
        if i<len(BASES):
            name=BASES[i]
            plan=schedule(n,name,0)
        elif i<len(BASES)+RAILS-1:
            name='rail'+str(i-len(BASES)+1)
            plan=schedule(n,'brent',i-len(BASES)+1)
        else:
            name='draw'+str(i)
            plan=schedule(n,r.choice(TREES),r.randrange(RAILS))
            for _ in range(r.randint(1,5)):plan=mutate(plan,r)
        g=circuit(task,plan)
        key=digest(g.binary())
        if key in used:continue
        used.add(key)
        choices.append((name,plan,g,key))
        if len(choices)>=total:return choices
    raise ArithmeticError('insufficient diversity')

def recipe():
    return digest(Path(__file__).read_bytes()+stamp().encode()+engine().encode())

def write(path,obj):
    dest=path.with_suffix('.writing')
    dest.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    dest.replace(path)

def load(path):
    return json.loads(path.read_text())

def collect(args):
    root=args.out
    root.mkdir(exist_ok=True,parents=True)
    groups=families()
    if digest(Path(os.environ['LIB']).read_bytes())!=LIB_HASH:raise ValueError('library')
    data=dict(partitions=groups,recipe=recipe(),library=LIB_HASH,seed=args.seed,count=args.count)
    header=root/'groups.json'
    if header.exists():
        if load(header)!=json.loads(json.dumps(data)):raise ValueError('protocol')
    else:write(header,data)
    tasks=[(s,i,t) for s in ('dev','fit') for i,t in enumerate(groups[s])]
    # Fixed shuffle. Stripes only distribute this list, without changing
    # examples or assigning different folds to siblings.
    random.Random(56135).shuffle(tasks)
    count=0
    totals=[0.,0.]
    for idx,(part,i,task) in enumerate(tasks):
        if idx%args.stripes!=args.stripe:continue
        path=root/f'{part}-{i:04d}.json'
        if path.exists():
            prior=load(path)
            if prior['task']!=list(task) or len(prior['cases'])!=args.count:raise ValueError('inconsistent problem')
            for j,x in enumerate(prior['cpu_wall']):totals[j]+=x
            continue
        if shutil.disk_usage(root).free<2<<30:raise OSError('storage')
        t=cpu();w=time.monotonic()
        choices=initial(task,args.count,args.seed)
        scores=measured([x[2] for x in choices])
        rows=[dict(name=name,plan=plan,source=key,structure=g.score(),area=a,slack=s,mapped=m)
               for (name,plan,g,key),(a,s,m) in zip(choices,scores,strict=True)]
        used=[cpu()-t,time.monotonic()-w]
        item=dict(task=task,cases=rows,cpu_wall=used,
                  peak_kib=max(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
        write(path,item)
        for j,x in enumerate(used):totals[j]+=x
        print(idx,part,task,'area',min(x['area'] for x in rows),max(x['area'] for x in rows),
               'slack',round(min(x['slack'] for x in rows),3),'time',*[round(x,2) for x in totals],flush=True)
        count+=1
        if args.until and count>=args.until:return
    print('complete',args.stripe,totals,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for k,v in dict(seed=734,count=28,until=0,stripes=1,stripe=0).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if not 0<=a.stripe<a.stripes:raise ValueError('worker')
    collect(a)
