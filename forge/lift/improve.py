"""Recover latent witnesses, and compare to self-generated, verified solutions.

This experiment consumes the exact fixed train partition in corpus.py. The
teacher cost and construction program are never supplied to the student. The
construction also covers hard examples the analytic searches never solved.
"""
from corpus import *
from decoder import choices,expand,apply,backtrack,finish
from learn import Scorer,torch

def replay(seed,split="train"):
    """Replay the pinned generator but retain its otherwise discarded witness."""
    rng=random.Random(170241893+seed*3331)
    d={'train':4,'validate':5,'small':3,'binary':2}[split]
    x=basis(d)
    full=(1<<(1<<d))-1
    ops=instructions()
    for _ in range(160):
        alphabet=list(x)
        for j in range(rng.randrange(5)):
            a,b=rng.sample(x,2)
            f=a^b if rng.randrange(2) else a&b
            if f not in alphabet:alphabet.append(f)
        # Construct a latent datapath. Collect any distinct reachable
        # functions, discarding the original control encodings.
        count=rng.choices([2,3,4,5,6],weights=[1,4,4,3,1])[0]
        if rng.randrange(5):values={rng.choice(alphabet)}
        else:values={0,full}
        path=[]
        for k in range(count):
            atom=rng.choice(alphabet)
            trials=[]
            for attempt in range(5):
                op=rng.choice(ops)
                terms=set(op.table)
                made=set()
                for h in terms:
                    lo=cofactor(h,atom,full);hi=cofactor(h>>2,atom,full)
                    made.update((lo&~v)|(hi&v) for v in values)
                if len(made)>=len(values) and made-values:
                    trials.append((len(made),made,op))
                    if rng.randrange(2):break
            if not trials:break
            _,values,op=max(trials,key=lambda a:a[0])
            path.append((ops.index(op),alphabet.index(atom) if op.consumes else 0))
            if len(values)>128:break
        if len(values)<3:continue
        target=tuple(sorted(rng.sample(sorted(values),rng.randint(3,min(11,len(values))))))
        # Every free variable must actually influence some desired function.
        if any(not any((v^(v>>(1<<j)))&(full^x[j]) for v in target) for j in range(d)):continue
        # Alphabet and functions are sets. Neither ordering is informative.
        return Task(tuple(alphabet),full,target),list(reversed(path))
    return None,None

def realize(task,path):
    state=task.spec()
    tokens,code=choices(len(task.divisors))
    seq=[]
    for token in path:
        if finish(task,state) is not None:break
        k=tokens.index(token)
        successor=apply(task,state,k)
        if successor is None or max(map(len,successor))>32:return None
        if successor==state:continue
        # A cheaper canonical instruction may have exactly the same residual.
        _,ids,_,_,_=expand(task,state,500)
        if k not in ids:
            k=next((int(a) for a in ids if apply(task,state,int(a))==successor),None)
            if k is None:return None
        state=successor
        seq.append(tokens[k])
    terminal=finish(task,state)
    if terminal is None:return None
    plan=backtrack(task,instructions(),seq,terminal)
    verify(task,plan)
    return dict(origin='latent',path=seq,plan=plan,cost=sum(instructions()[k].cost for k,_ in seq))

def run(args):
    torch.set_num_threads(1)
    model=Scorer(args.policy) if args.policy else None
    with sqlite3.connect(f'file:{args.raw}?mode=ro',uri=True) as db:
        params=json.loads(db.execute('select id from params').fetchone()[0])
        if params['split']!='train' or params['code']!=source_hash():raise ValueError('source mismatch')
        part=db.execute('select seed,signature,data from problems where seed<? order by seed',(args.stop,)).fetchall()
    if part[-1][0]<args.stop-1:raise ValueError('missing data')
    meta=dict(corpus=params,policy=digest(args.policy.read_bytes()) if model else None,
              code=digest(Path(__file__).read_bytes()),limit=args.limit,latent=args.latent)
    dst=open_db(args.out,json.dumps(meta,sort_keys=True))
    dst.execute('pragma journal_mode=WAL')
    seen={seed for seed, in dst.execute('select seed from problems')}
    stats=Counter()
    t0=time.process_time();start=time.monotonic()
    print(meta,'resume',len(seen),flush=True)
    for seed,tag,data in part:
        if seed in seen:continue
        t=time.process_time();w=time.monotonic()
        orig=json.loads(zlib.decompress(data))
        x,m,y=orig['task']
        task=Task(tuple(x),m,tuple(y))
        prices=[r['cost'] for r in orig['trials'] if r['cost'] is not None]
        stats['tasks']+=1
        stats['previous']+=bool(prices)
        ref=min(prices,default=1000)
        if args.latent:
            inp,path=replay(seed)
            if inp!=task or tag!=signature(task) or sum(instructions()[a].cost for a,_ in path)!=orig['latent']:
                raise ValueError('generator mismatch')
            candidate=realize(task,path)
            if candidate:
                orig['trials'].append(candidate)
                stats['latent']+=1
                stats['recovered']+=not prices
                stats['shorter']+=bool(prices) and candidate['cost']<ref
                prices.append(candidate['cost'])
            else:stats['truncated']+=1
        if model:
            # Only an offline teacher sees these extra proof trajectories.
            # Identical upper bound and solve budget on every training case.
            ans=search(task,model,limit=args.limit,ceiling=137,weight=1.55,seed=seed)
            ans['origin']='learned'
            if ans['plan'] is not None:
                verify(task,ans['plan'])
                stats['solver']+=1
                stats['new']+=ref==1000
                stats['beat_old']+=ref!=1000 and ans['cost']<ref
                stats['beat_all']+=ans['cost']<min(prices,default=1000)
                prices.append(ans['cost'])
            orig['trials'].append(ans)
        stats['any']+=bool(prices)
        blob=zlib.compress(json.dumps(orig,separators=(',',':')).encode(),3)
        dst.execute('insert into problems values(?,?,?,?,?,?)',(seed,tag,len(prices),time.process_time()-t,time.monotonic()-w,blob))
        if stats['tasks']%32==0:dst.commit()
        if stats['tasks'] in (1,32) or stats['tasks']%400==0 or seed==part[-1][0]:
            print('seed',seed,dict(stats),'cpu',round(time.process_time()-t0,2),'wall',round(time.monotonic()-start,2),
                  'maxrss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    dst.commit()
    print('snapshot',dst.execute('select count(*),sum(solved>0),sum(cpu),sum(wall) from problems').fetchone(),flush=True)
    dst.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stop',type=int,default=3000)
    p.add_argument('--policy',type=Path)
    p.add_argument('--limit',type=int,default=24)
    p.add_argument('--latent',action='store_true')
    run(p.parse_args())
