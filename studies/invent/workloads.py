"""Original conditional combinational processors, split before any variants.

The parent is a function specified by repeated one-bit truth tables.
The generated training code does not read processor files or tests. Each
mode is canonicalized on a small exhaustive word, and collisions of the
resulting sets, including swapped operands and arbitrary opcode relabeling,
are rejected before synthesis. This comparison may overexclude functions.
"""
from infer import (Rule,Mode,vars_,raw,sha,Path,json,itertools,time,require,Counter,
                   lru_cache,dataclass,argparse)
import random,gzip


FOLDS=dict(train=('capture','transmit','swap','toggle','parity','select','fill','dominate'),
           selection=('station','weight','alternate'),
           transfer=('count','restrict','edge'))


def code():return sha(Path(__file__).read_bytes())


def invert(t):
    if not t.transition:return t
    def exchange(k):return ((k&15)<<4)|(k>>4)
    return Rule(1-t.origin,exchange(t.emit),255^exchange(t.transition),t.flag,exchange(t.end))


def local(t):return Rule(0,t*17,0,0,0)


def state(p,v,z,c,flag=False,terminal=0):
    # Propagate when p, otherwise force v. The optional final readout
    # replaces the regular bus on scalar-output modes.
    settle=v&~p
    x=settle|((settle|p)<<4)
    if flag:
        d=x^terminal
        return Rule(c,0,x,1,d)
    return Rule(c,z|((15^z)<<4),x,0,0)


def choices(name,r,slot):
    a,b=r.sample((10,12),2)
    if r.randrange(2):a^=15
    if r.randrange(2):b^=15
    bit=r.randrange(2)
    x=a^b
    if name=='capture':return state(x,a,x,bit)
    if name=='transmit':return state(a,b,b,bit)
    if name=='swap':return state(x,b,a,bit)
    if name=='toggle':return state(b,a,a^b,bit)
    if name=='parity':return state(x,b,x^15,bit)
    if name=='select':return state(a|b,a^b,b,bit)
    if name=='fill':return state(a&b,a,a,bit)
    if name=='dominate':return state(x,b,a&b,bit)
    if name=='station':return state(x,a,a|b,bit)
    if name=='weight':return state(a,b,a|b,bit)
    if name=='alternate':return state(a|b,b,a^b,bit)
    if name=='count':return state(a&b,b,a^b,bit)
    if name=='restrict':return state(b,a,a&b,bit)
    if name=='edge':return state(x,b,b&~a,bit)
    raise ValueError('generator')


def make(name,i):
    r=random.Random('conditional-word.1/%s.%d'%(name,i))
    width=r.choice([8,12,16,16,20,24,28,32])
    m=r.choice([3,3,4,4,4,5])
    width_m=1<<m
    na=r.randint(1,min(4,width_m-3))
    nf=r.choice([0,0,1,2])
    nl=r.randint(2,min(width_m-na-nf,9))
    values=[choices(name,r,j) for j in range(na)]
    for j in range(nf):
        p=r.choice([6,9,10,12])
        v=r.choice([10,12,5,3])
        values.append(state(p,v,0,r.randrange(2),True,r.choice([0,0,255,102,153])))
    palette=r.choice([(0,2,4,6,8,10,12,14),(1,3,5,7,9,11,13,15),tuple(range(16))])
    values.extend(local(k) for k in r.sample(palette,min(nl,len(palette))))
    values.extend(r.choices(values,k=width_m-len(values)))
    r.shuffle(values)
    return width,m,tuple(values)


def operating(t,w,exchange):
    # Packed truth on every pair of four-bit arguments. The state has
    # only two possible values and may be complemented without changing
    # this signature. Distinct longer words can coincide on this test.
    def lut(z,a,b,c):return z>>(a+2*b+4*c)&1
    bits=[]
    for a,b in itertools.product(range(1<<w),repeat=2):
        if exchange:a,b=b,a
        x=t.origin
        v=0
        for j in range(w):
            row=((a>>j)&1,(b>>j)&1,x)
            v|=lut(t.emit,*row)<<j
            x=lut(t.transition,*row)
        bits.append(lut(t.end,*row) if t.flag else v)
    return sha(bytes(bits))


@lru_cache(16384)
def profile(t,exchange):
    return operating(t,4,exchange)


def identity(values):
    def key(f):return sorted({profile(v,f) for v in values})
    return sha(raw(min(key(True),key(False))))


def entry(name,i):
    width,m,values=make(name,i)
    require(len(values)==1<<m and all(t==invert(invert(t)) for t in values),'orientation')
    tag=identity(values)
    return dict(family=name,idx=i,width=width,m=m,functions=len(set(values)),tag=tag,
                digest=sha(raw([width,m,list(map(vars_,values))])))


def restore(row):
    require(raw(row)==raw(entry(row['family'],row['idx'])),'parent mismatch')
    return make(row['family'],row['idx'])[2]


def split(ns):
    parts={}
    seen=set()
    for (part,families),n in zip(FOLDS.items(),ns,strict=True):
        pool=[]
        for i in itertools.count():
            r=entry(families[i%len(families)],i//len(families))
            if r['tag'] in seen:continue
            seen.add(r['tag'])
            pool.append(r)
            if len(pool)==n:break
        random.Random('independent.'+part).shuffle(pool)
        parts[part]=pool
    return dict(version=code(),families=FOLDS,parts=parts)


def load(path):
    data=json.loads(gzip.decompress(path.read_bytes()))
    require(data['version']==code() and raw(data['families'])==raw(FOLDS),'version')
    used=set()
    for part,rows in data['parts'].items():
        for row in rows:
            require(row['tag'] not in used and row['family'] in FOLDS[part],'split')
            used.add(row['tag'])
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--sizes',nargs=3,type=int,default=[8192,384,192])
    a=p.parse_args()
    start=time.process_time()
    require(min(a.sizes)>0,'empty partition')
    book=split(a.sizes)
    data=raw(book)
    if a.output.exists():require(gzip.decompress(a.output.read_bytes())==data,'different study')
    else:a.output.write_bytes(gzip.compress(data,mtime=0))
    require(raw(load(a.output))==data,'load')
    print(sha(data),{k:len(v) for k,v in book['parts'].items()},round(time.process_time()-start,2))
