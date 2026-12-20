"""Independent synthetic matrix families. Split and deduplicate before building covers."""
from rectangles import Matrix,axes,dictionary,Path,fingerprint,hashlib
from collections import Counter
import random,json,argparse,os

def identity(task):
    """Absolute Fourier spectrum, conservative under pin permutation and complement.

    Two different functions with this invariant can also collide. Drop
    later occurrences rather than relying on a syntactic deduplication.
    """
    value=task.residual(0)
    n=task.p+task.c
    z=[1-2*((value>>i)&1) for i in range(1<<n)]
    step=1
    while step<len(z):
        for j in range(0,len(z),step*2):
            for k in range(j,j+step):
                a,b=z[k],z[k+step]
                z[k],z[k+step]=a+b,a-b
        step*=2
    return hashlib.sha256(repr(sorted(map(abs,z))).encode()).hexdigest()

def generate(fold,seed):
    rng=random.Random(112283+seed*373)
    if fold=='fit':
        family=rng.choice(('gated-union','switch-cascade'))
        c=rng.choice([2,3,3,4,4]);p=rng.choice([1,2,2,3])
        lanes=rng.choice([2,4,8])
    elif fold=='dev':
        family='tree-blend'
        c=rng.choice([3,4]);p=rng.choice([2,3])
        lanes=rng.choice([3,5])
    elif fold=='wide':
        family='rotated-select'
        c=5;p=rng.choice([2,3]);lanes=rng.choice([3,6,10])
    elif fold=='payload':
        family='two-banks'
        c=rng.choice([3,4]);p=4;lanes=rng.choice([3,6,10])
    else:raise ValueError('fold')
    mask,x=axes(c);whole,y=axes(p)
    def control():
        k=rng.randint(1,4)
        v=rng.choice(x)^(rng.randrange(2)*mask)
        for _ in range(k-1):
            u=rng.choice(x)^(rng.randrange(2)*mask)
            v=rng.choice([v|u,v&u,v^u])
        return v
    def data():
        return rng.choice((0,whole,*y,*(v^whole for v in y))) if rng.random()<.58 else rng.choice(tuple(dictionary(p)))
    def union(n):
        out=[0]*(1<<c)
        for _ in range(n):
            d,cols=data(),control()
            for i in range(len(out)):
                if cols>>i&1:out[i]|=d
        return out
    if family=='gated-union':
        target=union(rng.randint(3,7))
    elif family=='switch-cascade':
        target=[data()]*(1<<c)
        for _ in range(rng.randint(2,7)):
            d,cols=data(),control()
            target=[d if cols>>j&1 else old for j,old in enumerate(target)]
    elif family=='tree-blend':
        s,t,u=control(),control(),control()
        d=[data() for _ in range(4)]
        target=[d[2*((s>>j)&1)+(((t if (s>>j)&1 else u)>>j)&1)] for j in range(1<<c)]
        cols=control()
        other=data()
        target=[v|other if cols>>j&1 else v for j,v in enumerate(target)]
    elif family=='rotated-select':
        # XOR a rotation of the address into another address slice, then
        # apply a mixed table of private functions with repeated entries.
        k=rng.randrange(1,c);offset=rng.randrange(1<<c)
        arr=[data() for _ in range(rng.randint(4,10))]
        target=[arr[(((j<<k)|(j>>(c-k)))^offset^j)%len(arr)] for j in range(1<<c)]
    else:
        a,b=union(4),union(4)
        flag=control()
        target=[x if flag>>j&1 else y for j,(x,y) in enumerate(zip(a,b))]
    # Require an actual dependence on every pin, including all private pins.
    if rng.randrange(2):target=[whole^t for t in target]
    t=Matrix(c,p,tuple(target),lanes)
    v=t.residual(0)
    if any((v&col)==((v&~col)<<(1<<i)) for i,col in enumerate(axes(c+p)[1])):return
    if v.bit_count() in (1,(1<<(c+p))-1):return
    return family,t

def create(out,counts):
    booked=set()
    rows=[];report={}
    # Reserve the hard families first. No factorization variants, circuit
    # costs, model predictions or test labels enter assignment.
    for k,name in enumerate(('wide','payload','dev','fit')):
        stats=Counter()
        start=1_000_000*(k+1)
        for s in range(start,start+500000):
            sample=generate(name,s)
            stats['attempts']+=1
            if sample is None:continue
            family,t=sample
            key=identity(t)
            if key in booked:
                stats['duplicates']+=1
                continue
            booked.add(key)
            rows.append(dict(fold=name,seed=s,key=key,family=family,task=vars(t)))
            stats[family]+=1
            stats['kept']+=1
            if stats['kept']==counts[name]:break
        if stats['kept']!=counts[name]:raise ValueError('too few independent cases')
        print(name,stats,flush=True)
        report[name]=dict(stats)
    blob={'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'counts':counts,'report':report,'rows':rows}
    text=json.dumps(blob,sort_keys=True,separators=(',',':'))+'\n'
    if out.is_file() and text!=out.read_text():raise ValueError('changed manifest')
    if not out.exists():
        with out.open('x') as f:f.write(text)
    print('manifest',hashlib.sha256(text.encode()).hexdigest(),flush=True)

def read(path):
    text=path.read_bytes()
    contents=json.loads(text)
    if contents['source']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('generator')
    seen=set();groups={}
    for q in contents['rows']:
        t=Matrix(**dict(q['task'],target=tuple(q['task']['target'])))
        if q['key'] in seen or q['key']!=identity(t):raise ValueError('deduplication')
        seen.add(q['key'])
        groups.setdefault(q['fold'],[]).append((q['key'],q['seed'],t))
    if {k:len(v) for k,v in groups.items()}!=contents['counts']:raise ValueError('counts')
    return hashlib.sha256(text).hexdigest(),groups

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    for k,n in dict(fit=2048,dev=192,wide=256,payload=256).items():parser.add_argument('--'+k,type=int,default=n)
    a=vars(parser.parse_args())
    create(a.pop('path'),a)

