"""Bounded conditional generation with optional complete-graph feedback.

A sparse model can supply the first-action prior. Typed completions are
then proposed by a legal-move engine. Out-of-domain depths and supports
always use the same underlying signed circuit decoder. Every emitted
program must pass a fresh truth-table check before the parent sees it.
"""
from nominate import (Path,sys,check,sha,raw,torch,json,cpu,file_sha,order,
    definition,Counter,code as selector,RULES,freeze,read,open_source)
from terminals import (Problem,Settings,empty,search,task,solution,expanded,argparse)
from continued import attach,model,accelerated,search as beam_search,code as extension
from proposals import BASE
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+(selector()+extension()).encode())


@dataclass(frozen=True)
class Config:
    method:str='network'
    width:int=64
    slots:int=128
    root:int=0
    top:int=0

    def validate(self):
        check(self.method in ('network',*RULES) and all(type(x)==int for x in
            (self.width,self.slots,self.root,self.top)) and 1<=self.width<=64 and
            1<=self.slots<=512 and -96<=self.root<=96 and 0<=self.top<=3 and
            (self.method!='default' or self.top==0),'circuit policy')
        return Settings(self.width,0,0,0,self.root,(0,1))


def compact(problem):
    """Order-preserving bijection of the original care positions.

    A cut may have holes where independent graph derivations conflict.
    The native solver requires dense coordinates. Relabel *every*
    original live row, then check every returned answer in the original
    coordinates too. No don't-care is inferred by this operation.
    """
    m=problem.mask
    if not m&(m+1):return problem
    rows=[1<<i for i in range(m.bit_length()) if m>>i&1]
    check(sum(rows)==m and len(rows)==m.bit_count(),'care rows')
    def packed(v):
        u=sum(1<<j for j,b in enumerate(rows) if b&v)
        check(sum(b for j,b in enumerate(rows) if u>>j&1)==v,'row identity')
        return u
    return Problem(tuple(map(packed,problem.inputs)),tuple(map(packed,problem.allowed)),
                   (1<<len(rows))-1)


def solve(requests,actor,beam,extra,config,critic,copies):
    settings=config.validate()
    check(1<=len(requests)<=512 and extra==0 and 1<=beam<=3 and copies in (1,4) and
            (critic is not None)==(config.method=='network') and
            all(2<=len(p.inputs)<=12 and 0<=l<=10 and 1<=p.mask.bit_length()<=256
                for p,l in requests),'solver domain')
    covered=[]
    rest=[]
    for i,(p,l) in enumerate(requests):
        if l and len(p.inputs)<=10:covered.append(i)
        else:rest.append(i)
    out=[None]*len(requests)
    work=[0]*len(out)
    stats=Counter(queries=len(out),outside=len(rest))
    if rest:
        with accelerated():
            groups,count,summary=beam_search([requests[i] for i in rest],actor,beam,extra)
        for j,idx in enumerate(rest):
            out[idx]=groups[j]
            work[idx]=count[j]
    # Bound RAM regardless of the number of proposals in a portfolio.
    for at in range(0,len(covered),32):
        block=covered[at:at+32]
        part=[(compact(requests[i][0]),requests[i][1]) for i in block]
        stats.update(compacted=sum(p.mask!=requests[i][0].mask for i,(p,l) in zip(block,part,strict=True)))
        pool,base,visits,s=search(part,settings,actor if config.root else None,empty(),config.slots)
        stats.update({k:int(v) for k,v in s.items() if k not in ('queries','solved','search_s')})
        choices=order(part,pool,base,config.method,critic,copies,config.top)
        for j,idx in enumerate(block):
            out[idx]=choices[j]
            work[idx]=visits[j]
            stats.update(redirected=int(choices[j]!=base[j]),
                      new_first=int(bool(choices[j]) and choices[j][0]!=base[j][0]))
    for (p,l),rows in zip(requests,out,strict=True):
        check(all(len(z.gates)<=l and z.verify(p).prune(len(p.inputs))==z for z in rows),'bad output')
    stats.update(plans=sum(map(len,out)),solved=sum(map(bool,out)))
    stats['expanded']=sum(work)
    return out,work,dict(stats)


def run(a):
    t=cpu()
    freeze()
    config=Config(a.method,a.width,a.slots,a.root,a.top)
    config.validate()
    actor=model(a.parts,a.mode)
    if a.delta:
        attach(actor,a.delta,scale=a.scale,shift=a.shift)
    context=definition(a.estimator)
    meta=dict(policy=vars(config),actor=actor.model.metadata,estimator=context.refs if context else None)
    print('prepared',meta,round(cpu()-t,5),flush=True)
    def impl(req):
        answers,count,stats=solve(req,actor,3,0,config,context,4)
        return answers,stats
    expanded.run(a,code(),meta,impl)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    for key in ('source','parts','out'):q.add_argument(key,type=Path)
    for key,v in dict(width=64,slots=128,root=0,top=0,take=16,seed=6703,scale=1.).items():
        q.add_argument('--'+key,type=type(v),default=v)
    q.add_argument('--estimator',type=Path,nargs='+',default=[])
    q.add_argument('--delta',type=Path)
    q.add_argument('--shift',action='store_true')
    q.add_argument('--mode',choices=['current','permuted','off'],default='current')
    q.add_argument('--method',choices=(*RULES,'network'),default='network')
    q=sub.add_parser('compare')
    q.add_argument('paths',type=Path,nargs='+')
    q.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.command=='compare':expanded.report(a.paths,a.output,(code(),extension()))
    else:run(a)
