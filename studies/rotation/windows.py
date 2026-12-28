"""Original signal-alignment, offset and field-extraction specifications.

A control word selects a circular displacement and a set of positions
that must instead return a common fill signal. This includes unaligned
loads with byte enables and clipped bit fields, as well as ordinary
shifts. All controls and the fill wire are universally quantified.
Training never uses the plain bidirectional full- or half-word problem.
"""
from circuit import (Motion,shifts,dataclass,replace,Path,np,sha,raw,json,
        random,Counter,require,resource,time,cpu,argparse,code as operator)
import gzip

FAMILIES=dict(train=['header','align','drop','stride','signed','bank','packed','striped'],
              selection=['span','swap','discard'],
              transfer=['offset','cutoff','residue'])


def code():return sha(Path(__file__).read_bytes()+operator().encode())


def identity(s):
    """Exclude relabeled controls and reversals of the physical word."""
    def signature(reverse):
        a=s.image()
        if reverse:
            a=a[:,::-1]
            a=np.where(a>=0,s.width-1-a,a)
        return sorted(set(row.tobytes().hex() for row in a.astype('<i2')))
    return sha(raw(min(signature(True),signature(False))))


def make(name,i):
    r=random.Random('slice.3/%s/%d'%(name,i))
    k=r.choice([3,4,4,5,5,5])
    m=1<<k
    c=r.choice([k-1,k,k,k+1])
    start=r.randrange(m)
    span=r.randint(m//2,m-1)
    extra=r.randint(1,m//2)
    factor=r.choice([1,1,1,2,2,4])
    perm=list(range(c))
    r.shuffle(perm)
    phase=r.getrandbits(c) if r.randrange(2) else 0
    neg=r.choice([-1,1])
    step=r.randrange(1,m,2)
    v=r.randrange(k)
    # A visible lane window with a power-of-two bank boundary,
    # independent of the spelling of the control word.
    trim=r.randrange(m//4+1)
    origin=r.randrange(-m//4,m//4+1)
    edge_size=r.randrange(1,m//2+1)
    fill=[]
    offsets=[]
    for j in range(1<<c):
        z=phase^sum(((j>>a)&1)<<t for t,a in enumerate(perm))
        x=z%m
        width=m
        begin=0
        edge=False
        if name=='header':
            d=x-start
            width=span
        elif name=='align':
            d=(x//factor)*factor
            if z>=m:d-=m
            width=span if z&1 else m
        elif name=='drop':
            d=x if z<m else -x
            begin=extra if z&(1<<v) else 0
            width=min(m,begin+span)
        elif name=='stride':
            d=(x*step)%m-start
        elif name=='signed':
            d=z if z<1<<(c-1) else z-(1<<c)
            width=span
        elif name=='bank':
            d=((x//factor)*factor+start)%m
            if z&(1<<v):d-=m
            edge=True
        elif name=='packed':
            d=x if z<m else -x
            width=span if x&(1<<v) else m
        elif name=='striped':
            d=(x^start)-m//2
            edge=True
        elif name=='span':
            d=step*(x//factor)%m
            begin=max(0,extra-x)
            width=span
        elif name=='swap':
            d=x if x&(1<<v) else -x
            width=m if z<m else span
        elif name=='discard':
            d=(x+start)%m
            width=m if z<m else m//2
            d=d%width
            if z>=m:d=-d
        elif name=='offset':
            d=x-start if z<m else start-x
            begin=extra
        elif name=='cutoff':
            d=min(x,span)*(1 if z<m else -1)
        elif name=='residue':
            d=(x*step+extra)%m
            d=d-m if z>=m else d
            width=m if z<m else span
        else:raise ValueError('family')
        if name in ('signed','align','drop','packed','bank','striped'):
            d=max(-m+1,min(m-1,d+origin))
            if z&(1<<v):begin=max(begin,trim)
            if name=='packed' and z>=m:width=min(width,m-edge_size)
        if name in ('swap','discard','cutoff'):begin=max(begin,trim)
        d*=neg
        bad=sum(1<<l for l in range(m) if l<begin or l>=width or
               not 0<=l+d<m or (edge and ((l+d-start)%span>=span-extra//2-1)))
        offsets.append(d)
        fill.append(bad)
    return Motion(m,tuple(offsets),tuple(fill),(0,)*len(fill))


def entry(f,i,s):
    return dict(family=f,index=i,width=s.width,controls=s.ctrl,identity=identity(s),
                digest=sha(raw([s.width,s.offsets,s.invalid])))


def restore(row):
    s=make(row['family'],row['index'])
    require(entry(row['family'],row['index'],s)==row,'parent')
    return s


def generate(sizes):
    seen=set()
    for w in [8,16,32,64]:
        for n in (True,False):
            for d in ('left','right','mixed'):seen.add(identity(shifts(w,n,d)))
    excluded=Counter()
    book={}
    for fold,names in FAMILIES.items():
        out=[]
        idx=Counter()
        for i in range(sizes[fold]):
            f=names[i%len(names)]
            for j in range(10000):
                t=idx[f]
                idx[f]+=1
                s=make(f,t)
                if len(set(v%s.width for v in s.offsets))<4:
                    excluded['few']+=1
                    continue
                row=entry(f,t,s)
                if row['identity'] in seen:
                    excluded['duplicate']+=1
                    continue
                seen.add(row['identity'])
                out.append(row)
                break
            else:raise ValueError('quota '+f)
        book[fold]=out
    return dict(engine=code(),families=FAMILIES,parts=book,excluded=dict(excluded))


def load(path):
    b=json.loads(gzip.decompress(path.read_bytes()))
    require(b['engine']==code() and b['families']==FAMILIES,'version')
    rows=[v for fold in FAMILIES for v in b['parts'][fold]]
    require(len(rows)==len({v['identity'] for v in rows}),'duplicate')
    return b


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    for k,v in dict(train=4096,selection=256,transfer=192).items():p.add_argument('--'+k,default=v,type=int)
    a=p.parse_args()
    t=cpu()
    b=generate({k:getattr(a,k) for k in FAMILIES})
    if not a.out.exists():a.out.write_bytes(gzip.compress(raw(b),mtime=0))
    require(load(a.out)==b,'manifest')
    print('PASS',sha(raw(b)),b['excluded'],cpu()-t,resource.getrusage(0).ru_maxrss)
