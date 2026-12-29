"""Make a variable shifter into an operand of an inferred recurrence.

When the operation does not move data, the network must implement the
identity. For movement operations the slice is required to return one
operand. Feed moved data to the *late* cone only when that cone suffices.
No carry from a movement instruction is exposed by this transformation.
All scalar outputs stay on their original cone unless independently lifted.
"""
from mesh import (Mesh,SHAPES,ORDERS,SIZE,sha,raw,require,cpu,time,random,restore,Relation,
                 Counter,reference,read,np,stamp,Task,generate,outcome,fetch,db_open,zlib,json,
                 argparse,Path,static,library,resource,composition,code as grammar)
from processor_shift import (Graph,Control,realize,variable,ports,clone,alias,roles,measure,base,
        cells,movement_cases,verify,sources,recover,rtl,write,code as compiler)
from lab import recover as weights
from workloads import local
from itertools import product


def code():return sha(Path(__file__).read_bytes()+(grammar()+compiler()).encode())


def identify(task):
    moves=[r.move for r in task.rows]
    roles={(x.source,x.count) for x in moves if x}
    require(len(roles)==1 and all(not x or x.method in ('zero','sign') for x in moves),'unsupported movement')
    a,b=next(iter(roles))
    require({a,b}=={0,1},'source order')
    w=len(task.word.c.result)
    k=w.bit_length()-1
    require(w==1<<k,'nonbinary width')
    return a,b,k,moves


def scope(s):
    task=s.primary
    src,_,_,moves=identify(task)
    require(not s.companion and len(task.word.c.operands)==2,'multiple consumers')
    require(all(not r.data or r.data==(0,1) for r in task.rows if not r.move),'orientation')
    require(all(x.shift==0 for x in s.modes),'prechosen alignments')
    values=tuple(local((10,12)[src]) if move else t.rule for move,t in zip(moves,s.modes,strict=True))
    return values


class Feed(Control):
    def column(self,signals,words):
        primary=super().column(signals,words)
        moved=super().column(signals,self.replacement)
        return tuple(moved[k] if use else primary[k] for k,use in enumerate(self.select))


def transfer(g,ctrl,task,words,network):
    src,count,k,moves=identify(task)
    a,b=words[src],words[count]
    left=ctrl.signal(x and not x.direction for x in moves)
    sign=ctrl.signal(x and x.method=='sign' for x in moves)
    small=ctrl.signal(x and limit for x,limit in zip(moves,task.narrow,strict=True))
    fill=g.AND(sign,g.MUX(small,a[-1],a[len(a)//2-1]))
    # Nonmoving operations have zero distance, full width and no fill.
    enable=ctrl.signal(moves)
    amount=[g.AND(enable,u) for u in b[:k]]
    shifted=variable(g,list(a),amount,left,small,fill,network,bool(small))
    return tuple(shifted if i==src else v for i,v in enumerate(words))


def fuse(s,block,tree,network,select=(False,False,True),policy=None):
    task=s.primary
    c=task.word.c
    scope(s)
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(s.g.n+1))
    ctrl=Feed(g,[pins[i] for i in c.ctrl])
    raw_words=tuple(tuple(pins[i] for i in key) for key in c.operands)
    ctrl.replacement=transfer(g,ctrl,task,raw_words,network)
    ctrl.select=select
    memo={}
    extra=tuple(1 if row.move else realize(task.word.u,g,t.gate,pins,memo)
                for row,t in zip(task.rows,s.modes,strict=True))
    ys=block.render(ctrl,raw_words,tree,policy,extra)
    if any(task.high):
        high=ctrl.signal(task.high)
        ys[1:]=[g.OR(high,x) for x in ys[1:]]
    if any(task.narrow):
        h=len(ys)//2
        z=ctrl.signal(task.narrow)
        ys[h:]=[g.MUX(z,x,ys[h-1]) for x in ys[h:]]
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    for group in ports(s.mod,'output'):
        if len(group)==1:g.out[group[0]]=alias(task,g,group[0])
    keep=[j for j,x in enumerate(g.out) if x is None]
    for j,y in zip(keep,clone(s.g,g,[s.g.out[j] for j in keep]),strict=True):g.out[j]=y
    return g.prune()


def block(values,arm,style,n,lib,net):
    rel=Relation(values,style)
    if arm=='static':return static(rel,lib)[1],None
    task=Task(rel,lib)
    sel,_=generate(task,n,arm,net if arm!='catalogue' else None,arm if arm!='catalogue' else None)
    path,b,price,r=sel[0]
    return b,path


def assess(a):
    lib=library()
    net=weights(a.model)[0] if a.model else None
    for name,src in sources(a):
        s=recover(src)
        task=s.primary
        print(name,task.profile(),set((t.shift,t.reverse,r.data) for r,t in zip(task.rows,s.modes)),flush=True)
        values=scope(s)
        w=len(task.word.c.result)
        setup=dict(source=sha(src),model=sha(a.model.read_bytes()) if net else None,engine=code(),
                   technology=stamp(),choices=[a.styles,a.arms,a.trees,a.programs,a.feed],mapped=a.map)
        dest=a.out/(name+'.json')
        dest.parent.mkdir(parents=True,exist_ok=True)
        report=dict(cfg=setup,actions={},metrics={})
        if dest.exists():
            report=json.loads(dest.read_bytes())
            require(raw(report['cfg'])==raw(setup),'plan')
        plants=dict(movement_cases(w.bit_length()-1))
        for style,arm in product(a.styles,a.arms):
            t=cpu()
            b,path=block(values,arm,style,w,lib,net)
            seal=sha(raw([b.cols,b.witness]))
            for case,where,tree in product(a.programs,a.feed,a.trees):
                label='.'.join([style,arm,case,where,tree])
                if label in report['actions']:continue
                seq=base(w-1,tree)
                forms=cells(seq,'mux',random.Random(270))
                g=fuse(s,b,seq,plants[case],tuple(v=='1' for v in where),forms)
                h=sha(g.binary())
                data=rtl(s,g)
                certificate=verify(s,g)
                if a.map and h not in report['metrics']:report['metrics'][h]=measure(data,s.top)
                v=report['metrics'].get(h,{})
                report['actions'][label]=dict(sha=h,score=g.score(),proof=certificate,rtl=sha(data),
                                         seal=seal,path=path,cpu=cpu()-t)
                write(dest,report)
                print(label,path,h[:9],g.score(),v.get('area'),v.get('slack'),v.get('error',''),
                      round(cpu()-t,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--styles',nargs='+',default=['steady','free','blank'])
    p.add_argument('--arms',nargs='+',default=['static','catalogue'])
    p.add_argument('--feed',nargs='+',default=['001','111'])
    p.add_argument('--trees',nargs='+',default=['bk'])
    p.add_argument('--programs',nargs='+',default=['reverse','high3'])
    p.add_argument('--map',action='store_true')
    assess(p.parse_args())

