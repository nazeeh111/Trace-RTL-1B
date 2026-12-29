"""Try to explain away a readout-policy advantage before a processor trial.

One control replays the six common constructions elicited from the model
on separate synthetic *training* parents 3712 through 3731. Another
tries every inexpensive carry code under both frequent XOR decoders.
Charge infeasible decisions. Include the missing generate-form control
under the original fixed readout and a wider per-code expansion.
"""
import duel
from duel import (Bundle,sha,raw,Path,Generator,cpu,require,Counter,np,stamp,
                   read,db_open,fetch,gc,zlib,resource,torch,library,argparse)
from foldout import gate_seeds,contract,PATHS,baselines,arm
from choose import tables
from unittest.mock import patch

FREQUENT=((1,7768,26),(2,7768,28),(2,91086,5),(2,89470,5),(1,91086,3),(1,91078,3))
PLAIN=tuple((k,j,0) for k in (1,2,0) for j in (7768,7766))


def code():return sha(Path(__file__).read_bytes()+duel.code().encode())


class Extended(Bundle):
    def proposed(self,method,seed,cap):
        if method in ('common','plain','swap'):
            require(cap==6,'six submissions')
            rows=FREQUENT if method=='common' else PLAIN if method=='plain' else (
                   FREQUENT[1],FREQUENT[0],*FREQUENT[2:])
            return [(*t,float(i)) for i,t in enumerate(rows)]
        if method in ('generate','suppress','select'):
            d=self.q
            k={'generate':1,'suppress':2,'select':0}[method]
            prior,when=tables()
            hits=d.ids[d.enc==k]
            choices=np.lexsort((hits,when[hits,2],prior[hits]))[:cap]
            return [(k,int(hits[i]),0,float(prior[hits[i]])) for i in choices]
        return super().proposed(method,seed,cap)


def all_codes(values,w,style,lib):
    yield from baselines(values,w,style,lib)
    options=gate_seeds(contract(values,style,1,lib),list(PATHS),w,5)
    require(options,'missing third carry')
    yield 'flat1',min(options,key=lambda t:t[1]['proxy'])[0]


def run(a):
    actors,models=duel.session(a)
    bank=read(a.book)
    lib=library()
    info=dict(code=code(),data=sha(raw(bank)),models=models,parameters=dict(budget=a.budget,
             seed=a.seed,tree=a.tree,fixed=a.fixed,codes=a.codes),technology=stamp() if a.map else None)
    d=db_open(a.out,info)
    print(sha(raw(info)),flush=True)
    total=Counter()
    report={}
    a.refine=None
    with patch.object(duel,'Bundle',Extended),patch.object(duel,'baselines',all_codes):
        for i in range(a.start,a.end,a.stride):
            row=bank['parts'][a.part][i]
            key=row['digest'],a.part,i
            v=fetch(d,key)
            if v is None:
                v=duel.trial(row,actors,None,a,lib)
                with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
            require(v['parent']==key[0],'changed parent')
            duel.statistics(v,total,report,None)
            if total['n'] in (1,2) or total['n']%16==0:
                duel.show(total,report,a)
                gc.collect()
    duel.show(total,report,a)
    print('peak',resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--part',default='selection',choices=('selection','train','transfer'))
    p.add_argument('--model',nargs=3,action='append',default=[])
    p.add_argument('--fixed',nargs='+',default=['cheap','bound','wide','common','plain','generate','suppress'])
    p.add_argument('--codes',nargs='+',type=int,default=[0,2,1])
    p.add_argument('--map',action='store_true')
    p.add_argument('--tree',default='bk')
    for k,v in dict(start=0,end=256,stride=1,budget=6,seed=7309).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

