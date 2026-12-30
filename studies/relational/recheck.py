"""Rebuild two-live-wire programs and independently recover every capability.

Compare to a stronger control that also unguards all previously stored
emissions. The symbolic experiment reports both charge and tie breakers.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'duplex'),str(HERE.parent/'foundry')]
from census import combine,boot,digest,Index,transform,require,need,improvement,cpu,sha,np,argparse,resource
from bifurcate import MODES,Rule,Program,pack,truth
from lattice import unpack,fee


def remove(key):
    r=unpack(key)
    d,n=r.roots
    i=(d>>1)-4-r.pins
    if i<0:return
    op,a,b,_=r.gates[i]
    if op!=0:return
    # Remove one literal pin from an output AND. Sweep newly dead logic,
    # including the guard pin itself if this was its only use.
    for x,y in ((a,b),(b,a)):
        if 4<=(x>>1)<4+r.pins:
            found=set()
            def visit(q):
                u=q>>1
                if u in found:return
                found.add(u)
                if u>=4+r.pins:
                    for w in r.gates[u-4-r.pins][1:]:visit(w)
            visit(y)
            visit(n)
            numbering={j:j for j in range(4)}
            for j in sorted(found):
                if j>=4:numbering[j]=len(numbering)
            remap=lambda w:2*numbering[w>>1]+(w&1)
            gates=[(k,remap(h),remap(j),remap(l)) for z,(k,h,j,l) in enumerate(r.gates)
                    if 4+r.pins+z in numbering]
            pins=sum(4<=z<4+r.pins for z in found)
            yield pack(Program(pins,tuple(gates),(remap(y)^(d&1),remap(n))))


def expand(idx):
    unconditional=idx.fork()
    values=sorted(set(v for k,j in idx.books.values() for v in remove(k)))
    for i in range(0,len(values),1024):
        unconditional.add(idx.rules.evaluate(values[i:i+1024]))
    return unconditional,len(values)


def check(line,rules):
    expected,price,pins,y,next_state,*b=map(int,line.split())
    require(len(b)%4==0 and 1<=pins<=11 and len(b)<=80,'dimensions')
    r=Program(pins,tuple(zip(*[iter(b)]*4,strict=True)),(y,next_state))
    key=pack(r)
    require(unpack(key)==r,'round trip')
    f=[Rule(0,*m,0,0) for m in MODES]
    allowed=r.solve(f)
    goal=sum(1<<j for j,t in enumerate(f) if allowed[t])
    require(expected==goal,f'wrong capability {expected} vs {goal} on {line}')
    want=rules.demand([m for j,m in enumerate(MODES) if goal>>j&1])
    require(want&need(rules)==need(rules),'not arithmetic')
    decoded=np.array([a+256*b for a,b in (r.table(w) for w in range(1<<pins))])
    require(np.array_equal(decoded,truth(key)),'incorrect pin relation')
    return key,price,want


def main(a):
    boot()
    t=cpu()
    root=Index.restore(a.rival[0])[0]
    idx=combine(root.rules,a.rival)
    strengthened,unguarded=expand(idx)
    current=strengthened.fork()
    before=idx.labels()
    plain=strengthened.labels()
    domain=idx.universe()
    print('unguarded',unguarded,improvement(before,plain,domain),round(cpu()-t,4),flush=True)
    entries=a.programs.read_bytes().decode().splitlines()
    checked=0
    for i in range(0,len(entries),1024):
        keys,bills,requests=zip(*(check(row,idx.rules) for row in entries[i:i+1024]),strict=True)
        batch=idx.rules.evaluate(keys)
        require(np.array_equal(fee(batch.meta),bills),'wrong price')
        require(np.array_equal(batch.masks[:,0],requests),'wrong domain')
        current.add(batch)
        checked+=len(keys)
        print('records',checked,len(current.books),round(cpu()-t,4),flush=True)
    require(checked==len(entries)>0 and current.audit()==len(current.books),'incomplete')
    after=current.labels()
    report=dict(checked=checked,initial=improvement(before,plain,domain),
         raw=improvement(before,after,domain),gain=improvement(plain,after,domain),
         competing=list(map(digest,a.rival)),programs=digest(a.programs),
         guard=unguarded,engine=sha(Path(__file__).read_bytes()+(HERE/'relation.cpp').read_bytes()))
    h=current.snapshot(a.out,report)
    replay,metadata=Index.restore(a.out)
    require(metadata==report and np.array_equal(replay.cost,current.cost),'recovery')
    print('final',h,report,round(cpu()-t,5),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('programs','out'):p.add_argument(k,type=Path)
    p.add_argument('rival',nargs='+',type=Path)
    main(p.parse_args())
