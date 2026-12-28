"""Local proposal worker. The parent process owns the acceptance check."""
from banks import sys,require,Path,sha,raw,json,random,cpu,resource
from processor_shift import (combine,verify,library,Task,Relation,base,cells,
                movement_cases,rtl,residual,code as lower)
from surfaces import (Compiler,groups,Subject,Word,Task as Analyze,lift,invert)
from lookahead import (generate,recover,torch,static,GATES,code as learned)
from workloads import identity
import base64


def code():return sha(Path(__file__).read_bytes()+(lower()+learned()).encode())


def liftable(task,modes,second):
    side=lift(task,second)
    for row,q,s in zip(task.rows,modes,side,strict=True):
        if row.move:continue
        require(q.shift==0 and row.data in ((),(0,1)),'different orientation')
        v=q.rule
        if v.transition:
            x=v if v.origin==s.origin else invert(v)
            require(x.transition==s.transition and (x.flag or x.emit==s.emit),'state mismatch')
    return side


def inspect(mod,top):
    g=Compiler(mod).run()
    choices=list(groups(mod,g))
    tasks={}
    for j,c in enumerate(choices):
        # Conservative bounds on whole-word relational analysis.
        if len(c.ctrl)>9 or len(c.result)>64:continue
        try:tasks[j]=Analyze.recover(Word(g,c,cap=650000))
        except (ValueError,ArithmeticError):continue
    ranked=sorted(tasks,key=lambda j:-len(choices[j].result))
    for j in ranked:
        task=tasks[j]
        try:modes=task.reference('empty')
        except (ValueError,ArithmeticError):continue
        if not any(q.rule.transition for q in modes):continue
        for i in ranked:
            if i==j:continue
            try:side=liftable(task,modes,tasks[i])
            except (ArithmeticError,ValueError):continue
            yield Subject(top,mod,g,task,tasks[i],modes,side),j,i
        yield Subject(top,mod,g,task,None,modes,()),j,-1


def propose(mod,top,index,a):
    start=cpu()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(index in range(3),'pass')
    method=a['method']
    net=None
    controls=('static','catalogue','scalars','floor')
    if method not in controls:
        f=Path(a['checkpoint'])
        require(a['sha']==sha(f.read_bytes()),'weight hash')
        net,meta=recover(f)
        require(a['sha']==sha(f.read_bytes()),'changed checkpoint')
        if method in ('mapping','mapping-future','mixed','trust'):
            require(meta['meta']['measured']>0 and meta['meta']['method']=='joint','missing supervision')
        else:require(method in ('proxy','future'),'readout')
    lib=library()
    errors=[]
    for s,main,other in inspect(mod,top):
        w=len(s.primary.word.c.result)
        values=s.side or tuple(t.rule for t in s.modes)
        tree_name=('bk','bk','sk')[index]
        style=('steady','free','blank')[index]
        try:
            task=Task(Relation(values,style),lib)
            if method=='static':
                price,b=static(task.rel,lib)
                path=None
                stats=dict(completed=1,trees=648)
            else:
                sel,stats=generate(task,w,method,net,method)
                path,b,price,_=sel[0]
            logic=None
            pair=None
            if s.side:pair,logic=next(residual(s,b,lib))
            tree=base(w-1,tree_name)
            schedule=cells(tree,'mux',random.Random(270))
            shift=None
            if any(row.move for row in s.primary.rows):
                k=w.bit_length()-1
                if index==0:shift=dict(movement_cases(k)).get('high'+str((k+1)//2))
            g=combine(s,b,tree,schedule,logic,shift)
            proof=verify(s,g)
            data=rtl(s,g)
        except (ArithmeticError,ValueError,StopIteration) as e:
            errors.append(type(e).__name__)
            continue
        result=dict(method='relation-'+method,graph=g.score(),candidate=sha(g.binary()),
                seed_graphs=[s.g.score()],program=path,
                choices=dict(style=style,price=price,tree=tree_name,
                    instruction=[GATES[v].identifier() for v in path or ()],shared=pair,
                    construction=sha(raw([b.cols,b.witness])),
                    shift=shift.encode() if shift else None),
                stats=dict(steps=stats,proof=proof,width=w,main=main,other=other,
                       modes=len(values),functions=len(set(values)),tag=identity(values),
                       cpu=cpu()-start,peak=resource.getrusage(0).ru_maxrss))
        return data,result
    return None,dict(method='relation-'+method,error='unsupported recurrence',stats=dict(failures=errors))


if __name__=='__main__':
    r=json.load(sys.stdin)
    data,item=propose(r['module'],r['top'],r['index'],r['policy'])
    json.dump(dict(engine=code(),trace=item,rtl=base64.b64encode(data).decode() if data else None),
                sys.stdout,allow_nan=False)
