"""Synthetic combinational programs with finite residual information.

Assignments of whole generators precede circuit construction. No change
to the external interface or assumptions. A parent never contributes
variants to two partitions. The synthetic validation families are not
processor benchmarks.
"""
from partition import Graph,Universe,require,raw,sha,Counter,Path
from chart import Chart,code as profile
import random,json,gzip,time,argparse,itertools
from functools import lru_cache

PARTS=dict(train=('channel','sticky','packet','token','duel','threshold','tag','refresh'),
           selection=('mask','edit','decide'),
           transfer=('carry','borrow','compare','highest','round','mismatch'))


def code():return sha(Path(__file__).read_bytes()+profile().encode())


def circuit(family,seed):
    require(family in sum(PARTS.values(),()),'unknown topology')
    rnd=random.Random('cascade-0/'+family+'/'+str(seed))
    final=family in PARTS['transfer']
    n=([4,6,8,12,16,24,32][seed%7] if final else rnd.choice((4,5,6,6,7,8,9,10,12)))
    unary=family in ('highest','refresh','threshold','packet','mask')
    g=Graph(n if unary else 2*n)
    aa=[2*(i+1) for i in range(n)]
    bb=[2*(i+n+1) for i in range(n)] if not unary else []
    order=aa if unary else [z for pair in zip(aa,bb) for z in pair]
    order=[x>>1 for x in order]
    # Assignment scrambling of physical pin numbers does not introduce
    # new examples. Only the circuit family and program seed define one.
    taps=rnd.randint(2,4)
    def op():return rnd.choice((g.AND,g.OR,g.XOR))
    def flip(x):return x^rnd.getrandbits(1)
    def two(a,b):
        return flip(op()(flip(a),flip(b)))
    c=0
    h=1
    if family=='highest':
        k=n.bit_length()
        bits=[0]*k
    if family in ('packet','threshold','mask'):
        states=[1,0,0]
    if family=='token':
        # Up to four nonidentical actions act on the same state.
        transitions=[rnd.sample(range(3),3) for _ in range(3)]
        transitions.append([rnd.randrange(3) for _ in range(3)])
        states=[1,0,0]
    if family=='tag':tags=[0,0]
    for i,a in enumerate(aa):
        b=bb[i] if bb else 0
        tap=(i+1)%taps==0 and i!=n-1
        if family in ('carry','borrow','round'):
            x=a^int(family=='borrow')
            p=g.XOR(x,b)
            g.out.append(g.XOR(p,c)^int(family=='borrow'))
            c=g.OR(g.AND(x,b),g.AND(c,p))
            if family=='round':h=g.AND(h,g.out[-1]^1)
        elif family in ('compare','mismatch'):
            d=g.XOR(a,b)
            if family=='compare':
                c=g.MUX(d,c,a)
                h=g.AND(h,d^1)
            else:
                h=g.MUX(d,h,a)
                c=g.OR(c,d)
        elif family=='highest':
            bits=[g.MUX(a,v,((i+1)>>j)&1) for j,v in enumerate(bits)]
            c=g.OR(c,a)
        elif family=='channel':
            u=two(a,b)
            v=rnd.choice((a,b,two(a,b)))
            if tap:g.out.append(two(u,c))
            c=g.MUX(u,c,flip(v))
        elif family=='sticky':
            c=g.OR(g.AND(c,flip(a)),g.AND(flip(b),flip(a)))
            if tap:g.out.append(two(a,c))
        elif family=='token':
            f=flip(a)
            z=flip(b)
            terms=[g.AND(f^(1^j),z^(1^k)) for j in range(2) for k in range(2)]
            states=[g.ANY(g.AND(cond,q) for cond,permutation in zip(terms,transitions)
                          for q,y in zip(states,permutation) if y==goal) for goal in range(3)]
            c,h=states[:2]
            if tap:g.out.append(rnd.choice(states))
        elif family in ('packet','threshold','mask'):
            if family=='packet':
                on=list(range(3))
                rnd.shuffle(on)
                off=[1,1,1] if rnd.getrandbits(1) else list(range(3))
            elif family=='threshold':
                on=[1,2,2]
                off=[0,1,2] if not rnd.randrange(5)==0 else [0,0,1]
            else:
                d=rnd.randrange(3)
                off=[0,1,2]
                on=[d,(d+1)%3,d]
            s=flip(a)
            states=[g.MUX(s,g.ANY(q for q,v in zip(states,off) if v==d),
                           g.ANY(q for q,v in zip(states,on) if v==d)) for d in range(3)]
            c,h=states[1:]
            if tap:g.out.append(rnd.choice(states))
        elif family=='duel':
            u,v=two(a,b),two(a,b)
            c,h=op()(c,u),g.MUX(v,flip(h),flip(c))
            if tap:g.out.append(two(c,h))
        elif family=='tag':
            f=two(a,b)
            tags=[g.MUX(f,p,rnd.getrandbits(1)) for p in tags]
            c,h=tags
            if tap:g.out.append(flip(two(c,h)))
        elif family=='refresh':
            c=g.MUX(flip(a),c,flip(h))
            h=g.XOR(a,h)
            if tap:g.out.append(c)
        elif family=='edit':
            f=two(a,b)
            c=g.MUX(f,flip(c),b)
            h=g.MUX(f,h,g.XOR(a,c))
            if tap:g.out.append(g.XOR(a,c))
        elif family=='decide':
            f=two(a,b)
            h=g.AND(h,f)
            if tap:g.out.append(two(c,h))
            c=g.MUX(f,flip(c),a)
        else:raise ValueError('unsupported program')
    if family=='highest':g.out.extend(bits)
    if family in ('round','compare','mismatch','threshold','mask','packet','tag','token','duel','edit','decide'):
        g.out.append(h)
    g.out.append(c)
    u=Universe(order)
    roots=u.load(g)
    valid=[]
    seen=set()
    for q,r in zip(g.out,roots):
        if r>>1 in seen or u.dep[r>>1].bit_count()<2:continue
        valid.append(q)
        seen.add(r>>1)
    g.out=valid
    return g.prune(),order,tuple(range(1 if unary else 2,len(order),1 if unary else 2))


def stamp(g,order):
    """Canonical function digest for the fixed pin order, insensitive to
    output order, output phase, redundant inputs and unused intermediates.
    """
    u=Universe(order)
    out=u.load(g)
    d=0
    for q in out:d|=u.dep[q>>1]
    ranks={v:i for i,v in enumerate(k for k in range(u.n) if d>>k&1)}
    cache={0:'0',1:'1'}
    def identity(x):
        if x in cache:return cache[x]
        v,a,b=u.split(x)
        cache[x]=sha(raw([ranks[v],identity(a),identity(b)]))
        return cache[x]
    return sha(raw(sorted(min(identity(x),identity(x^1)) for x in out))),len(ranks)


def manifest(train=192,selection=48):
    groups=dict(train=train,selection=selection,transfer=7)
    chosen={}
    seen=set()
    stats=Counter()
    # Transfer examples have priority over every other partition.
    for part in reversed(PARTS):
        roster=chosen[part]=[]
        for i in range(groups[part]):
            for family in PARTS[part]:
                g,order,bound=circuit(family,i)
                mark,n=stamp(g,order)
                if n<4:
                    stats[part+'_trivial']+=1
                    continue
                if mark in seen:
                    stats[part+'_duplicate']+=1
                    continue
                seen.add(mark)
                roster.append(dict(family=family,seed=i,hash=sha(g.binary()),digest=mark,n=n,outputs=len(g.out)))
                stats[family]+=1
    return dict(parts=chosen,stats=stats,version=code(),partition=PARTS,groups=groups)


def restore(row,exact=False):
    g,order,bound=circuit(row['family'],row['seed'])
    require(sha(g.binary())==row['hash'],'changed parent')
    if exact:require(stamp(g,order)==(row['digest'],row['n']),'changed functions')
    return g,order,bound


def config(row,style='stream',profile='compact',limit=4,**kwargs):
    g,o,v=restore(row)
    return Chart(g,o,style=style,profile=profile,limit=limit,boundaries=v,**kwargs)


def load(path):
    book=json.loads(gzip.decompress(path.read_bytes()))
    require(book['version']==code() and raw(book['partition'])==raw(PARTS),'protocol drift')
    all_rows=sum(book['parts'].values(),[])
    require(len({x['digest'] for x in all_rows})==len(all_rows),'repeated relation')
    for k,items in book['parts'].items():
        require(all(x['family'] in PARTS[k] for x in items),'family overlap')
    return book


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=int,default=192)
    p.add_argument('--selection',type=int,default=48)
    args=p.parse_args()
    tic=time.process_time()
    data=manifest(args.train,args.selection)
    args.out.write_bytes(gzip.compress(raw(data),mtime=0))
    book=load(args.out)
    print({k:len(items) for k,items in book['parts'].items()},book['stats'],sha(raw(book)),time.process_time()-tic)

