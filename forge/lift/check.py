"""Differential checks for native quotient enumeration and lane reconstruction."""
from algebra import preimage,finish,verify,word,cofactor
from decoder import choices,instructions,expand,search,apply
from corpus import family
import random

def test():
    rng=random.Random(5163)
    rows=0;checked=0
    ops=instructions()
    for k in range(18):
        task,_=family(77000000+k,['small','train','validate'][k%3])
        n=len(task.divisors)
        tokens,_=choices(n)
        modes=task.spec()
        for step in range(3):
            _,ids,_,hits,_=expand(task,modes)
            native={apply(task,modes,j) for j in ids}
            expected=set()
            for i,j in tokens:
                sol=preimage(modes,ops[i].table,task.divisors[j],task.mask)
                if sol and sol!=modes and max(map(len,sol))<=32:expected.add(sol)
                rows+=1
            if native!=expected:raise ArithmeticError('inverse set discrepancy')
            if not all((finish(task,apply(task,modes,j)) is not None)==ok for j,ok in zip(ids,hits)):
                raise ArithmeticError('terminal discrepancy')
            if not len(ids):break
            modes=apply(task,modes,rng.choice(ids))
            if task.mask==255:
                # Independently check an entire preimage against every
                # remaining 3-input Boolean function, including unions.
                i=rng.choice(ops);v=rng.choice(task.divisors)
                out=preimage(modes,i.table,v,255)
                def matches(row,f):return any(p&f==p and not n&f for p,n in row)
                for j,row in enumerate(modes):
                    true=set()
                    for y in range(256):
                        if any(matches(row,word(i.code,v,y,c,d,255)) for c in [0,255] for d in [0,255]):true.add(y)
                    if out is None:
                        if not true:break
                    elif true!={f for f in range(256) if matches(out[j],f)}:
                        raise ArithmeticError('unquantified truth discrepancy')
                else:
                    if out is None:raise ArithmeticError('unnecessary rejection')
        data=search(task,limit=26,ceiling=120)
        if data['plan'] is not None:
            verify(task,data['plan'])
            checked+=1
    if checked==0:raise ArithmeticError('empty test')
    print('checked transitions',rows,'verified complete plans',checked)
if __name__=='__main__':test()
