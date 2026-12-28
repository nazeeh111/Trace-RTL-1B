"""Scaling study on a separate set of *development* families.

The signed response bank in a wide problem can exceed every bank seen
in training. This panel is exploratory. It must never get combined with
the frozen transfer panel. Its inputs are specified independently of any
neural proposal or mapped result.
"""
from fabricbook import (identity,load,sha,raw,gzip,apply,require,random,json,Path,time,basis,
                        support,Counter,argparse,code as source)
from seams import Instance


FAMILIES=('thresholds','treepaths','compand','saturation')


def code():return sha(Path(__file__).read_bytes()+source().encode())


def parent(name,i):
    rng=random.Random('spill.%s.%d'%(name,i))
    d=rng.choice((5,6,6))
    r=(8,12,16,20,24,32)[i%6]
    m=max(3,(r-1).bit_length())
    full,xs=basis(d)
    work=[[x]*r for x in xs]
    rng.shuffle(work)
    at=0
    while len(work)>1:
        if name=='thresholds':a,b=0,1
        elif name=='treepaths':a,b=0,len(work)-1
        elif name=='saturation':a,b=len(work)-1,len(work)-2
        elif name=='compand':a,b=rng.sample(range(len(work)),2)
        else:raise ValueError('family')
        x,y=work[a],work[b]
        work=[g for j,g in enumerate(work) if j not in (a,b)]
        v=[]
        for j,(p,q) in enumerate(zip(x,y,strict=True)):
            if name=='thresholds':
                t=rng.choice([8,14,6,9,1,7,2,13])
                if j+at<r//3:t=8 if j%2 else 14
            elif name=='treepaths':t=rng.choice([8,14,6,7,1,4,11,9,2,13])
            elif name=='saturation':
                t=rng.choice([1,2,4,6,7,8,9,11,13,14] if j%3 else [3,5,10,12])
            else:t=rng.randrange(1,15)
            v.append(apply(full,p,q,t))
        work.append(v)
        at+=1
    used=work[0]
    controls=[*used,*rng.choices(used,k=(1<<m)-r)]
    rng.shuffle(controls)
    width=rng.choice([8,12,16,24,32,48,64])
    return d,m,width,tuple(controls)


def generate(prior,count):
    seen={r['tag'] for rows in prior['parts'].values() for r in rows}
    items=[]
    for family in FAMILIES:
        for slot in range(6):
            done=0
            for i in range(slot,6000,6):
                d,m,w,t=parent(family,i)
                v=0
                for y in set(t):v|=support(d,y)
                if v!=(1<<d)-1:continue
                tag=identity(d,t)
                if tag in seen:continue
                if len(set(t))<round(.65*(8,12,16,20,24,32)[slot]):continue
                seen.add(tag)
                items.append(dict(kind=family,i=i,tag=tag,digest=sha(raw([d,m,t])),width=w,d=d,m=m,
                                  count=len(set(t)),tier=slot))
                done+=1
                if done==count:break
            require(done==count,'insufficient wide parents')
    random.Random(481).shuffle(items)
    return dict(version=code(),excluded=sha(raw(prior)),size=count,rows=items)


def read(path):
    data=json.loads(gzip.decompress(path.read_bytes()))
    require(data['version']==code(),'benchmark changed')
    return data


def make(r):
    d,m,w,t=parent(r['kind'],r['i'])
    require(sha(raw([d,m,t]))==r['digest'] and identity(d,t)==r['tag'] and r['width']==w,
            'different parent')
    q=basis(d)[0]
    return Instance(d,m,tuple((q^x,x) for x in t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--size',type=int,default=16)
    a=p.parse_args()
    obj=generate(load(a.prior),a.size)
    contents=raw(obj)
    if a.out.exists():require(gzip.decompress(a.out.read_bytes())==contents,'stale file')
    else:a.out.write_bytes(gzip.compress(contents,mtime=0))
    print(sha(contents),len(obj['rows']),Counter(r['count'] for r in obj['rows']))
