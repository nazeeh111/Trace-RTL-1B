"""A curriculum of heterogeneous programmable processor slices.

Each instruction map is a total function. No opcode is assumed unreachable.
A canonical key drops widths, control aliases and operand names and tests
all pairs of four-bit words. Earlier synthetic parents and all other folds
are excluded by key before any selection of actions, mappings or routes.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rotation'))
from circuit import (cpu,sha,raw,time,random,require,resource,Counter,json,argparse,product,np)
from workloads import Rule,invert,identity,vars_,state,local,load,code as earlier
from itertools import count
import gzip


def code():return sha(Path(__file__).read_bytes()+earlier().encode())


def flag(op,negative=False,equal=False):
    return Rule(0,0,op,1,op^(102 if negative else 0)^(255 if equal else 0))


ADD=Rule(0,150,232,0,0)
SUB=Rule(0,150,212,0,0)
US=flag(212)
SS=flag(212,True)
EQ=flag(246,False,True)
NE=flag(246)
LOGIC=[8,14,6]
PARTS=dict(train=['compare','arith','logic','borrow','bitclear','pass'],
           selection=['threshold','adjust'],transfer=['merge','reverse'])


def instruction(family,r):
    # Every bank contains arithmetic and combinational logic. Different
    # sources of carry, polarity and flag readout change sharing patterns.
    base=[ADD,SUB]
    if family=='compare':base.extend([US,SS,EQ,r.choice([NE,flag(212,False,True)])])
    elif family=='arith':base.extend([Rule(1,150,232,0,0),r.choice([US,SS,EQ])])
    elif family=='logic':base.extend([r.choice([US,SS]),local(9),local(7)])
    elif family=='borrow':base.extend([Rule(1,150,212,0,0),US,r.choice([SS,EQ,NE])])
    elif family=='bitclear':base.extend([US,SS,local(2),local(4)])
    elif family=='pass':base.extend([r.choice([US,SS]),local(10),local(12),local(15)])
    elif family=='threshold':base.extend([flag(212,True,True),flag(212,False,True)])
    elif family=='adjust':base.extend([Rule(0,105,232,0,0),r.choice([SS,EQ,NE])])
    elif family=='merge':base.extend([r.choice([SS,US]),state(10,12,12,0)])
    elif family=='reverse':base.extend([Rule(0,150,178,0,0),flag(178),r.choice([EQ,NE])])
    else:raise ValueError(family)
    base.extend(local(k) for k in r.sample(LOGIC,r.randrange(1,4)))
    return list(dict.fromkeys(base))


def generate(family,i):
    r=random.Random('microcode.1/%s.%d'%(family,i))
    width=r.choice([12,16,16,24,32,32,32,32])
    base=instruction(family,r)
    m=r.choice(([3,3] if len(base)<8 else [])+[4,4,4,5])
    used=list(dict.fromkeys(base+[local(0)]))
    extra=[local(k) for k in range(1,16) if local(k) not in used]
    used.extend(r.sample(extra,r.randint(0,min(len(extra),5,(1<<m)-len(used)))))
    r.shuffle(used)
    encoding=r.choice(['cluster','aliases','zero','scatter'])
    if encoding=='aliases':
        v=used.copy()
        while len(v)&(len(v)-1):v.append(r.choice(used))
        v=(v*((1<<m)//len(v)))[:1<<m]
        for j in r.sample(range(len(used),1<<m),r.randrange(1+((1<<m)-len(used))//3)):
            v[j]=r.choice(used)
    else:
        v=used.copy()
        while len(v)<1<<m:v.append(local(0) if encoding=='zero' else r.choice(used))
        if encoding in ('zero','scatter'):r.shuffle(v)
        if encoding=='cluster':
            # Correlate related functions with adjacent opcodes.
            v.sort(key=lambda x:(x.flag,x.transition,x.emit))
    order=r.sample(range(m),m)
    phase=r.randrange(1<<m)
    val=tuple(v[phase^sum(((j>>i)&1)<<k for i,k in enumerate(order))] for j in range(1<<m))
    return width,m,encoding,val


def entry(family,i):
    w,m,encoding,v=generate(family,i)
    require(ADD in v and SUB in v and len(v)==1<<m,'mode table')
    return dict(family=family,idx=i,width=w,m=m,encoding=encoding,functions=len(set(v)),
                tag=identity(v),digest=sha(raw([w,m,list(map(vars_,v))])))


def restore(row):
    require(raw(row)==raw(entry(row['family'],row['idx'])),'input fingerprint')
    return generate(row['family'],row['idx'])[3]


def split(previous,sizes):
    seen={v['tag'] for rows in previous['parts'].values() for v in rows}
    parts={}
    for (part,families),n in zip(PARTS.items(),sizes,strict=True):
        pool=[]
        collisions=Counter()
        # Round robin among distinct families. No fold is filled by
        # modifying an existing specification or seeing its scores.
        for i in count():
            row=entry(families[i%len(families)],i//len(families))
            if row['tag'] in seen:
                collisions[row['family']]+=1
                continue
            seen.add(row['tag'])
            pool.append(row)
            if len(pool)==n:break
            require(i<100000,'exhausted')
        random.Random('banks.1/'+part).shuffle(pool)
        parts[part]=pool
        print(part,len(pool),dict(Counter(r['family'] for r in pool)),sum(collisions.values()),flush=True)
    return dict(generator=code(),excluded=sha(raw(previous)),parts=parts,families=PARTS)


def read(path):
    q=json.loads(gzip.decompress(path.read_bytes()))
    require(q['generator']==code() and q['families']==PARTS,'curriculum')
    seen=set()
    for part,rows in q['parts'].items():
        for v in rows:
            require(v['tag'] not in seen and v['family'] in PARTS[part],'fold collision')
            seen.add(v['tag'])
    return q


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('previous',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sizes',nargs=3,type=int,default=[4096,256,256])
    a=p.parse_args()
    t=cpu()
    q=split(load(a.previous),a.sizes)
    a.out.write_bytes(gzip.compress(raw(q),mtime=0))
    print(sha(raw(read(a.out))),cpu()-t,resource.getrusage(0).ru_maxrss)
