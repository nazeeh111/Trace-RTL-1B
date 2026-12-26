"""Generate alternate control encodings of training parents only.

The latent data routing is identical up to a bijection of control rows.
Search has access to the original assignment as one feasible witness.
The learner sees only the altered table. The inverse transformation is
never used at inference. No new family is counted for an augmentation.
"""
from address import (Domain,Table,sha,raw,check,score,finish,hypotheses,perturb,
                     read,restore,cpu,open_db,dump,fetch,Path,np,random,version,time)
from collections import Counter
import argparse


def variable_order(t,variant):
    n=len(t.data)
    indexes=np.arange(n)
    rng=random.Random('address-augmentation/'+str(variant)+'/'+t.digest())
    mode=variant%5
    k=t.selectors
    ids=rng.sample(range(k),k)
    if mode==0:
        # Invertible sparse changes of basis.
        for j in range(rng.randint(1,k)):
            a,b=rng.sample(range(k),2)
            indexes^=((indexes>>a)&1)<<b
    elif mode==1:
        # Conditional coordinate permutations.
        for j in range(1,k):
            pivot=ids[0]
            swap=ids[j]
            if rng.randrange(2) or j==k-1:indexes^=((indexes>>pivot)&1)<<swap
    elif mode==2:
        # An invertible odd multiplication and modular addition.
        indexes=(indexes*rng.randrange(1,n,2)+rng.randrange(1,n))&(n-1)
    elif mode==3:
        # Exchange two bins keeping all other rows in place.
        for _ in range(rng.randint(1,max(1,n//6))):
            a,b=rng.sample(range(n),2)
            indexes[a],indexes[b]=indexes[b],indexes[a]
    else:
        for j in range(k-1,0,-1):
            mask=1<<ids[j]
            condition=1<<ids[j-1]
            if j>1:condition|=1<<ids[j-2]
            indexes^=((indexes&condition)==condition).astype(np.int64)*mask
    check(np.array_equal(np.sort(indexes),np.arange(n)),'not a permutation')
    return indexes


def transform(t,order):
    return Table(t.selectors,t.inputs,t.data[order].copy())


def lesson(d,original,order,variant,steps):
    candidates=[]
    seen={}
    def try_code(codes,tag):
        code=tuple(map(int,codes))
        if code in seen:return seen[code]
        cost,plan,decoder,depth=score(d,code)
        index=seen[code]=len(candidates)
        candidates.append(dict(codes=code,score=cost,plan=plan,origin=tag,decode=decoder))
        return index
    def choose():return min(range(len(candidates)),key=lambda i:candidates[i]['score'])
    for label,codes in hypotheses(d):try_code(codes,label)
    base=choose()
    # Map each new class to its complete set of original occurrences.
    # Identical words must never be assigned incompatible control codes.
    source=Domain(original)
    inverse=source.link[order[d.first]]
    check(np.array_equal(source.active[inverse],d.active),'inverse assignment')
    witness=try_code(inverse,'parent')
    for label,c in hypotheses(source):
        if label not in ('projection','spatial'):continue
        try_code(np.asarray(c)[inverse],'parent-'+label)
    teacher=choose()
    rng=random.Random(d.t.digest()+'-synthesis-'+str(variant))
    for j in range(steps):
        i=choose() if j%4 else witness
        try_code(perturb(d,candidates[i]['codes'],rng),'local')
    best=choose()
    q=candidates[best]
    g=d.build(q['codes'],q['plan'])
    # Replay every original control assignment in the altered basis.
    check(np.array_equal(d.t.data[np.argsort(order)],original.data),'replay')
    return dict(anchor=base,best=best,parent=witness,warm=teacher,
                default=finish(d.t.data),graph=sha(g.binary()),events=candidates)


def cfg(book,steps):
    return dict(code=sha(Path(__file__).read_bytes()+version().encode()),
                parents=sha(raw(book)),steps=steps)


def entries(book,limit,copies):
    for i,row in enumerate(book['parts']['train'][:limit]):
        t=restore(row)
        seen={t.digest()}
        for j in range(copies):
            order=variable_order(t,j)
            q=transform(t,order)
            key=q.digest()
            if key in seen:continue
            seen.add(key)
            yield i,j,dict(hash=key,parent=t.digest(),index=i,variant=j),t,q,order


def collect(a):
    check(a.copies>0 and a.steps>=0 and a.limit>0,'bounds')
    book=read(a.book)
    db=open_db(a.db,cfg(book,a.steps))
    counts=Counter()
    start=cpu()
    wall=time.monotonic()
    lift=0.
    for i,j,record,t,q,order in entries(book,a.limit,a.copies):
        if fetch(db,record):continue
        tick=cpu()
        data=lesson(Domain(q),t,order,j,a.steps)
        data.update(record=record,seconds=cpu()-tick)
        with db:db.execute('insert into trials values (?,?,?,?)',(record['hash'],'train',i,dump(data)))
        price=lambda k:data['events'][data[k]]['score']
        standard=data['events'][0]['score']
        lift+=1-price('best')/standard
        counts.update(lessons=1,choices=len(data['events']),improvements=int(price('best')<standard),
                      latent=int(price('warm')<price('anchor')),mutations=int(price('best')<price('warm')))
        if counts['lessons']<=3 or not counts['lessons']%100:
            print(i,dict(counts),round(lift/counts['lessons'],5),round(cpu()-start,3),
                  round(time.monotonic()-wall,2),flush=True)
    print('total',dict(counts),lift,round(cpu()-start,4),round(time.monotonic()-wall,2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('db',type=Path)
    for k,v in dict(limit=1392,copies=5,steps=8).items():
        p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())
