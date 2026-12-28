"""Original, fully defined controlled scans, split before generating codes.

Each mode may remember one bit, or none. One program has many mutually
exclusive modes and one visible result bus. Neither mode identity nor
the semantics of the modes are supplied to the solver. The constructor
sees only minimized residuals. There is no input exclusivity assumption.
"""
from relational import (random,Counter,Path,raw,sha,digest,require,code as engine,time)
from machines import (raw_chain,direct,truth_digest,load as earlier,code as generator)
import gzip,json,argparse

SPLIT=dict(train=('sustain','delta','edge','latchless','shiftout','stripe','combiner','custom'),
           selection=('mix','feedback','streak'),transfer=('arithmetic','priority','conditional'))


def code():return sha(Path(__file__).read_bytes()+(generator()+engine()).encode())


def specifications(family,index):
    """A synchronous-looking recurrence defines a pure combinational function."""
    r=random.Random('cubes/0/%s/%d'%(family,index))
    test=family in SPLIT['transfer']
    k=(8,16,24,32)[index%4] if test else r.randint(4,12)
    selector=r.randrange(2,4)
    n=r.randint(2,min(4,1<<selector))
    sel=list(range(n))+[r.randrange(n) for _ in range((1<<selector)-n)]
    r.shuffle(sel)
    s0=[r.randrange(2) for _ in range(n)]
    # A small logic table for each mode. Independent permutations of the
    # external pins alter the cheapest circuit without altering the family.
    logic=[r.randrange(1,15) for _ in range(n)]
    funcs=[(r.randrange(1,15),r.randrange(1,15),r.randrange(1,15),
            r.randrange(1,15)) for _ in range(n)]
    alive=r.randint(1,n-1)
    params=[(r.randrange(2),r.randrange(2),r.randrange(2)) for _ in range(n)]
    depth=r.randrange(2,5)
    flags=r.randrange(4)
    terminal=r.randrange(2)
    stride=r.randrange(2,5)
    walk=[r.randrange(4) for _ in range(k)]
    def step(op,c,token,i):
        x,y,inv=params[op]
        a=(token&1)^x
        b=(token>>1)^y
        v=a+2*b
        base=logic[op]>>token&1
        p,q,t,z=[m>>v&1 for m in funcs[op]]
        if op>=alive:
            if family=='stripe' and (i+op)%depth==0:base^=1
            return 0,base
        if family=='sustain':u,w=(c if a else b),(p^(c&b))
        elif family=='delta':u,w=c^p,q^(c&inv)
        elif family=='edge':u,w=(p|(c&q)),(c^a)&b
        elif family=='latchless':u,w=(a|b) if not c else a&b,(q if c else p)
        elif family=='shiftout':u,w=(p if i%stride==0 else q),(c if b else a)
        elif family=='stripe':u,w=(c^a if i%depth else b),q if c else t
        elif family=='combiner':u,w=(c if p else a),t^(c&z)
        elif family=='custom':u,w=q if c else p,z if c else t
        elif family=='mix':u,w=(a if b else c),a^b^c
        elif family=='feedback':u,w=(c^(a|b)) if i%depth else a,(p if c else q)
        elif family=='streak':u,w=(a&b)|(a&c),(c|p)^b
        elif family=='arithmetic':u,w=int(a+b+c>=2),a^b^c
        elif family=='priority':u,w=(b if a else c),a&int(not c)
        elif family=='conditional':u,w=((c&b)|p) if i%stride else q,(t^c if i%2 else c^a)
        else:raise ValueError('family')
        return u,w^inv
    width=n*2
    dest=tuple(2*j+s0[j] for j in sel)
    stages=[(selector,dest*width,())]
    for i in range(k):
        inputs=[]
        outputs=[]
        effect=[]
        for state in range(width):
            for token in range(4):
                op,c=divmod(state,2)
                if flags==1:token^=walk[i]
                if flags==2 and i%stride==0:token=(token>>1)+2*(token&1)
                u,w=step(op,c,token,i)
                inputs.append(2*op+u)
                outputs.append(w)
                effect.append(u)
        labels=[tuple(outputs)]
        if terminal and i==k-1:labels.append(tuple(effect))
        stages.append((2,tuple(inputs),tuple(labels)))
    return width,0,stages


def reconstruct(row):
    x=raw_chain(*specifications(row['family'],row['index']))
    require(digest(x)==row['signature'],'parent changed')
    return x


def generate(sizes,exclude):
    seen={r['digest'] for a in exclude['parts'].values() for r in a}
    data={}
    stats=Counter()
    for part in reversed(SPLIT):
        rows=[]
        for i in range(sizes[part]):
            for name in SPLIT[part]:
                c=raw_chain(*specifications(name,i))
                h,n=truth_digest(c)
                if n<6 or c.width<3:
                    stats[part+'_simple']+=1;continue
                if h in seen:
                    stats[part+'_duplicate']+=1;continue
                seen.add(h)
                rows.append(dict(family=name,index=i,digest=h,signature=digest(c),
                           inputs=c.pins,active=n,width=c.width,outputs=c.outputs))
                stats[name]+=1
        data[part]=rows
        print(part,len(rows),dict(Counter(x['width'] for x in rows)),flush=True)
    return dict(parts=data,stats=stats,sizes=sizes,families=SPLIT,
                excluded=sha(raw(exclude)),version=code())


def load(path):
    t=json.loads(gzip.decompress(path.read_bytes()))
    require(t['version']==code() and raw(t['families'])==raw(SPLIT) and
            set(t['parts'])==set(SPLIT),'changed parent manifest')
    keys=set()
    for part,rows in t['parts'].items():
        for x in rows:
            require(x['family'] in SPLIT[part] and x['digest'] not in keys,'overlap')
            keys.add(x['digest'])
    return t


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('out',type=Path)
    for part,n in zip(SPLIT,[272,64,40],strict=True):p.add_argument('--'+part,type=int,default=n)
    a=p.parse_args()
    tic=time.process_time()
    t=generate({k:getattr(a,k) for k in SPLIT},earlier(a.prior))
    a.out.write_bytes(gzip.compress(raw(t),mtime=0))
    require(raw(t)==raw(load(a.out)),'reconstruction')
    print('parents',sha(raw(t)),t['stats'],time.process_time()-tic)
