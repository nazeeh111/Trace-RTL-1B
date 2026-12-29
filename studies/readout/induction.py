"""Check the local compiler against direct Boolean interpretation."""
from reverse import Program,cpu,space,read,restore,random,argparse,Path,library,require,action,CODES,np
from algebra import Bits,laws
import itertools


def accepted(program,index):
    sign=space()[index]
    ring=Bits()
    code=CODES[program.encoding]
    out=[]
    for r in program.rel.rules:
        answers=[]
        for s in range(2):
            for k in range(3):
                if k==2 and r.transition:
                    answers.append(0)
                    continue
                rows=[]
                for j in range(4):
                    mask=0
                    for t in range(8):
                        p,v,z=t&1,t>>1&1,t>>2
                        ok=True
                        states=(0,1) if r.transition or k==2 else (k,)
                        for c in states:
                            before=k^c if r.transition else r.origin
                            y=sign.lower(ring,(j&1,j>>1,c,p,v,z,s))
                            if y!=(r.emit>>(j+4*before)&1):ok=False
                            next_=action(code[p+2*v],c)
                            if r.transition:
                                if k^next_!=(r.transition>>(j+4*before)&1):ok=False
                            elif k<2 and next_!=k:ok=False
                            if not ok:break
                        if ok:mask|=1<<t
                    rows.append(mask)
                    if not mask:break
                answers.append(sum(x<<(8*i) for i,x in enumerate(rows)) if all(rows) else 0)
        if not any(answers):return None
        out.append(answers)
    return np.asarray(out,np.uint32)


def run(book,n,seed):
    data=read(book)
    lib=library()
    rng=random.Random(seed)
    t=cpu()
    total=legal=0
    require(laws()==36,'prefix algebra')
    for k in range(len(CODES)):
        instances=0
        while instances<3:
            r=rng.choice(data['parts']['train'])
            task=Program(restore(r),k,lib)
            pool=set(map(int,task.eligible()))
            for index in rng.sample(range(len(space())),n)+rng.sample(sorted(pool),min(n,len(pool))):
                ans=accepted(task,index)
                require((index in pool)==(ans is not None),'mask membership')
                if ans is not None:
                    rows,_,spec=task.run([index])
                    require(np.array_equal(spec[0],ans),'wrong inverse image')
                    task.lower(index,(),rows[0])
                    legal+=1
                total+=1
            instances+=1
        print(k,instances,total,legal,round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--size',type=int,default=40)
    p.add_argument('--seed',type=int,default=12512)
    a=p.parse_args()
    run(a.book,a.size,a.seed)
