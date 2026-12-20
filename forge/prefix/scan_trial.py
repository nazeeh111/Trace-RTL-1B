"""Measure first designs and final carry programs with isolated ABC mapping.

Scores in this experiment belong to arithmetic graphs, not the CPU
holdout. Timing is the stipulated two-nanosecond virtual-clock contract.
Every distinct proposal is checked against a common ripple graph and its
own mapped output. Any failure to verify aborts the block.
"""
from tasks import (families,recipe,circuit,load,write,digest,random,resource,
                   shutil,LIB_HASH,measured,cpu,time,Path,sys,ROOT,json,argparse)
from scan import schedule
from scan_model import Policy,signature,torch,sha,np
from evolve_scan import explore
import tempfile,subprocess
from collections import defaultdict

FIXED=('ripple','brent','kogge','sklansky','han','block2','block3','block4')
def check(graphs,gold):
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/'reference.aig').write_bytes(graphs[gold].binary())
        script=[]
        for i,(key,g) in enumerate(sorted(graphs.items())):
            if key==gold:continue
            path=root/f'candidate{i}.aig'
            path.write_bytes(g.binary())
            script.append(f'cec -n reference.aig {path.name}')
        if not script:return
        p=subprocess.run(['yosys-abc','-c','; '.join(script)],cwd=root,timeout=300,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if p.returncode or p.stdout.count(b'Networks are equivalent')!=len(script) or b'NOT EQUIVALENT' in p.stdout.upper():
            raise ArithmeticError('cross-check '+str(p.stdout[-500:]))

def registry(args):
    roles=defaultdict(dict)
    for name in args.names:
        if not name.replace('-','').isalnum():raise ValueError('name')
        for tag in (['best','initial','unguided','mask','int8'] if name=='joint-127' else ['best']):
            key=name+('-'+tag if tag!='best' else '')
            f=args.models/name/('initial.safetensors' if tag=='initial' else 'best.safetensors')
            if not (f.parent/'report.json').exists():raise ValueError('unfinished training')
            roles[key]=dict(model=Policy(f,q8=tag=='int8',mask=tag=='mask'),hash=sha(f),guide=tag!='unguided')
    roles.update({key:dict(model=key,hash=None,guide=True) for key in ['size','cover']})
    return roles

def evaluate(task,arms,settings):
    n=task[0]
    def make(plan):return circuit(task,plan)
    graphs={};policies={}
    for name in FIXED:
        root=make(schedule(n,name,0))
        key=digest(root.binary())
        graphs[key]=root
        policies[name]=dict(steps=[dict(graph=key)],cpu=0.,wall=0.)
    for label,role in arms.items():
        t=cpu();w=time.monotonic()
        seq=explore(make,n,role['model'],guide=role['guide'],**settings)
        for r in seq:
            g=make(r['plan'])
            if digest(g.binary())!=r['graph']:raise ArithmeticError('nonreproducible proposal')
            graphs[r['graph']]=g
        policies[label]=dict(steps=seq,cpu=cpu()-t,wall=time.monotonic()-w)
    t=cpu();w=time.monotonic()
    gold=policies['ripple']['steps'][0]['graph']
    check(graphs,gold)
    keys=sorted(graphs)
    results={}
    for start in range(0,len(keys),16):
        part=keys[start:start+16]
        scores=measured([graphs[k] for k in part])
        for k,(a,s,b) in zip(part,scores,strict=True):
            results[k]=dict(area=a,slack=s,mapped=b,structure=graphs[k].score())
    return dict(task=task,methods=policies,measured=results,verification=[cpu()-t,time.monotonic()-w],
                peak_kib=max(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))

def summarize(rows):
    ref='ripple'
    labels=list(rows[0]['methods'])
    cells=defaultdict(list);clock=defaultdict(float)
    for row in rows:
        measurements=row['measured']
        for tag,info in row['methods'].items():
            for j in (0,-1):
                cells[tag,j].append(measurements[info['steps'][j]['graph']])
            clock[tag]+=info['cpu']
    result={}
    def merge(tag,x):
        area=[z['area'] for z in x]
        slack=[z['slack'] for z in x]
        first=cells[ref,0]
        best=sum(a['area'] for a in first)
        gains=[max(0.,a['area']-b['area']) if min(a['slack'],b['slack'])>=0 else 0.
               for a,b in zip(first,x,strict=True)]
        return dict(area=sum(area),mean_slack=sum(slack)/len(x),worst=min(slack),late=sum(v<0. for v in slack),
                    verified_gain=sum(gains)/best,improved=sum(v>1.e-7 for v in gains),n=len(x),cpu=clock[tag])
    for tag in labels:
        result[tag]=dict(first=merge(tag,cells[tag,0]),last=merge(tag,cells[tag,-1]))
    # Upper reference has all fixed implementations measured. Its larger
    # budget is never represented as a single proposal.
    portfolio=[min([cells[tag,0][i] for tag in FIXED],key=lambda x:(x['slack']<0,x['area'])) for i in range(len(rows))]
    result['oracle-fixed']=dict(first=merge('oracle-fixed',portfolio),last=merge('oracle-fixed',portfolio))
    cells['oracle-fixed',-1]=portfolio
    widths=sorted({r['task'][0] for r in rows})
    rng=np.random.Generator(np.random.PCG64(219))
    weights=rng.multinomial(len(widths),np.full(len(widths),1./len(widths)),size=10000)
    for key,d in result.items():
        contrasts={}
        for control in ['ripple','brent','oracle-fixed','size','cover','joint-127-initial','joint-127-unguided']:
            if control not in result:continue
            matched=win=loss=fail=0
            sums=np.zeros((len(widths),2))
            for row,r,t in zip(rows,cells[control,-1],cells[key,-1],strict=True):
                if min(r['slack'],t['slack'])>=0:
                    matched+=1
                    win+=int(t['area']<r['area']-1e-7)
                    loss+=int(t['area']>r['area']+1e-7)
                    sums[widths.index(row['task'][0])]+=[r['area'],t['area']]
                else:fail+=1
            total=sums.sum(0)
            gain=lo=hi=None
            if matched:
                gain=1.-total[1]/total[0]
                samples=weights@sums
                eligible=samples[samples[:,0]>0]
                lo,hi=np.quantile(1.-eligible[:,1]/eligible[:,0],[.025,.975]).tolist()
            contrasts[control]=dict(timed=matched,wins=win,losses=loss,untimed=fail,raw_gain=gain,interval=[lo,hi])
        d['paired']=contrasts
    return result

def run(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    t=cpu();w=time.monotonic()
    cases=families()[args.fold][:args.count or None]
    arms=registry(args)
    settings=dict(amount=args.amount,rounds=args.rounds,limit=args.limit,seed=args.seed)
    code=digest(Path(__file__).read_bytes()+Path(__file__).with_name('evolve_scan.py').read_bytes())
    spec=dict(search=settings,protocol=recipe(),library=LIB_HASH,features=signature(),
              methods={k:v['hash'] for k,v in arms.items()},code=code,partition=args.fold,count=len(cases))
    rows=[];timers=[0.,0.]
    for i,task in enumerate(cases):
        dest=args.out/f'group-{i:03d}.json'
        if dest.exists():
            item=load(dest)
            if item['spec']!=spec or item['data']['task']!=list(task):raise ValueError('different test')
        else:
            item=dict(spec=spec,data=evaluate(task,arms,settings))
            write(dest,item)
        d=item['data']
        rows.append(d)
        timers=[a+b for a,b in zip(timers,d['verification'],strict=True)]
        print(i,task,len(d['measured']),[round(v,1) for v in timers],flush=True)
    summary=summarize(rows)
    for key,stats in summary.items():
        x=stats['last']
        print(key,round(x['area'],3),x['late'],x['improved'],round(x['verified_gain'],6),round(x['cpu'],3),flush=True)
    write(args.out/'report.json',dict(spec=spec,summary=summary,measurements=sum(len(x['measured']) for x in rows),
        groups=digest(json.dumps(rows,sort_keys=True).encode()),cpu_wall_last_invocation=[cpu()-t,time.monotonic()-w],
        verification=timers,gpu_seconds=0,peak_kib=max(x['peak_kib'] for x in rows)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('models','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',choices=['dev','unseen'],default='unseen')
    p.add_argument('--count',type=int,default=0)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--amount',type=int,default=32)
    p.add_argument('--limit',type=float,default=1.72)
    p.add_argument('--seed',type=int,default=938)
    p.add_argument('--names',nargs='+',default=[f'{k}-{s}' for s in [127,623,905]
                       for k in ('joint','shape','local','aig','shuffle','area')])
    run(p.parse_args())
