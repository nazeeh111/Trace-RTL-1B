"""Self-supervised synthesis trajectories for mode-invariant program search."""
from pathlib import Path
import argparse, random, hashlib, json, sqlite3, time, zlib, resource
from collections import Counter
from decoder import Task,search,instructions,basis,verify
from algebra import cofactor

def digest(s):return hashlib.sha256(s).hexdigest()

def family(seed,split):
    """Train only at four inputs. Two-, three- and five-input spaces are disjoint."""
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
            path.append(op.cost)
            if len(values)>128:break
        if len(values)<3:continue
        target=tuple(sorted(rng.sample(sorted(values),rng.randint(3,min(11,len(values))))))
        # Every free variable must actually influence some desired function.
        if any(not any((v^(v>>(1<<j)))&(full^x[j]) for v in target) for j in range(d)):continue
        # Alphabet and functions are sets. Neither ordering is informative.
        return Task(tuple(alphabet),full,target),sum(path)
    return None,None

def signature(task):
    canonical=(task.mask,sorted(min(v,task.mask^v) for v in task.divisors),
               min(tuple(task.targets),tuple(sorted(task.mask^z for z in task.targets))))
    return digest(repr(canonical).encode())

def gather(task,seed,price,args):
    ceiling=min(args.maxcost,max(price+5,95))
    records=[]
    for k in range(args.variants):
        w=(1.55,2.35,1.12,3.0)[k%4]
        ans=search(task,limit=args.limit,weight=w,seed=seed*1009+k,ceiling=ceiling,perturb=0 if k==0 else 5+k)
        if ans['plan'] is not None:verify(task,ans['plan'])
        records.append(ans)
    return dict(task=[task.divisors,task.mask,task.targets],latent=price,trials=records)

def source_hash():
    return digest(b''.join(Path(__file__).with_name(name).read_bytes() for name in ('algebra.py','front.cpp','decoder.py','corpus.py')))

def open_db(path,params):
    db=sqlite3.connect(path)
    db.execute('CREATE TABLE IF NOT EXISTS params(id text)')
    old=db.execute('select id from params').fetchone()
    if old is None:db.execute('INSERT INTO params values (?)',(params,))
    elif old[0]!=params:raise ValueError('corpus checkpoint mismatch')
    db.execute('CREATE TABLE IF NOT EXISTS problems(seed int primary key,signature text unique,solved int,cpu real,wall real,data blob)')
    db.commit()
    return db

def read(path,stop):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    for seed,key,row in db.execute('SELECT seed,signature,data FROM problems WHERE solved>0 and seed<? ORDER BY seed',(stop,)):
        r=json.loads(zlib.decompress(row))
        d,m,f=r['task']
        yield seed,key,Task(tuple(d),m,tuple(f)),r['trials']
    db.close()

def run(args):
    params=json.dumps(dict(split=args.split,variants=args.variants,limit=args.limit,maxcost=args.maxcost,code=source_hash()),sort_keys=True)
    db=open_db(args.out,params)
    seen={s for s, in db.execute('select signature from problems')}
    last=db.execute('select max(seed) from problems').fetchone()[0]
    start=0 if last is None else last+1
    print('config',params,'start',start,flush=True)
    cpu=time.process_time();wall=time.monotonic()
    total=0;solved=0;counter=Counter()
    for seed in range(start,args.stop):
        t=time.process_time();w=time.monotonic()
        task,price=family(seed,args.split)
        if task is None:continue
        tag=signature(task)
        if tag in seen:continue
        seen.add(tag)
        rec=gather(task,seed,price,args)
        counts=[r['cost'] for r in rec['trials'] if r['cost'] is not None]
        counter['first']+=int(rec['trials'][0]['cost'] is not None)
        counter['any']+=bool(counts)
        counter['better']+=int(bool(counts) and min(counts)<price)
        total+=1;solved+=int(bool(counts))
        blob=zlib.compress(json.dumps(rec,separators=(',',':')).encode(),3)
        db.execute('INSERT INTO problems VALUES(?,?,?,?,?,?)',(seed,tag,len(counts),time.process_time()-t,time.monotonic()-w,blob))
        if total%25==0:db.commit()
        if total%200==0 or total in (1,20):
            print('seed',seed,'unique',total,dict(counter),'cpu',round(time.process_time()-cpu,2),'wall',round(time.monotonic()-wall,2),
                  'rss_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    db.commit()
    print('total rows/solved/cpu/wall',db.execute('select count(*),sum(solved>0),sum(cpu),sum(wall) from problems').fetchone(),flush=True)
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--split',choices=['train','validate','small','binary'],default='train')
    for k,v in [('limit',30),('variants',2),('stop',20000),('maxcost',137)]:p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())
