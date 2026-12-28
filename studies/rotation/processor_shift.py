"""Compose the arithmetic program and movement program before lowering.

Remeasure through the generated Verilog. This panel is for design
development. A positive preliminary area or timing screen never
waives a source proof, mapped CEC, physical checks or re-verification.
"""
from barrel import (variable,Plan,ladder,Counter,sha,require,cpu,time,json,raw,
              Path,Graph,write,code as movement)
from processor import (sources,recover,verify,Task,Relation,static,direct,
              library,random,resource,argparse,code as evaluator)
from surfaces import (Control,roles,extended,realize,alias,ports,clone,residual,
                 base,cells,shifted,compile_graph)
from assign import plan
from audit import implement,setup,MAPS
from interventions import stamp
from itertools import product
import tempfile,subprocess,re


def code():return sha(Path(__file__).read_bytes()+(movement()+evaluator()+stamp()).encode())


def modify(task,ctrl,words,ys,network):
    g=ctrl.g
    if any(task.high):
        bit=ctrl.signal(task.high)
        ys[1:]=[g.OR(bit,t) for t in ys[1:]]
    moves=[x.move for x in task.rows]
    if any(moves):
        if network is None:move=shifted(g,ctrl,words,task)
        else:
            active={(x.source,x.count) for x in moves if x}
            require(len(active)==1 and all(not x or x.method in ('zero','sign') for x in moves),
                    'unsupported shift')
            a,amount=map(words.__getitem__,next(iter(active)))
            w=len(a)
            k=w.bit_length()-1
            require(w==1<<k,'shift width')
            left=ctrl.signal(x and not x.direction for x in moves)
            sign=ctrl.signal(x and x.method=='sign' for x in moves)
            small=ctrl.signal(x and b for x,b in zip(moves,task.narrow,strict=True))
            fill=g.AND(sign,g.MUX(small,a[-1],a[w//2-1]))
            move=variable(g,a,amount[:k],left,small,fill,network,bool(small))
        on=ctrl.signal(moves)
        ys=[g.OR(v,g.AND(on,t)) for v,t in zip(ys,move,strict=True)]
    if any(task.narrow):
        select=ctrl.signal(task.narrow)
        h=len(ys)//2
        ys[h:]=[g.MUX(select,v,ys[h-1]) for v in ys[h:]]
    return ys


def combine(s,block,tree,policy,logic,program):
    if program is None:return compile_graph(s,block,tree,policy,logic,verify_all=False)[0]
    task=s.primary
    w=task.word
    c=w.c
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(s.g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    vals=tuple(tuple(pins[i] for i in k) for k in c.operands)
    memo={}
    extra=tuple(0 if row.move else realize(w.u,g,t.gate,pins,memo)
                for row,t in zip(task.rows,s.modes,strict=True))
    if s.companion:
        require(logic is not None and len(vals)==2 and all(block.enable),'secondary outputs')
        ys,secondary=extended(s,g,ctrl,vals,block,logic,tree,policy,extra)
        for i,t in zip(s.companion.word.c.result,secondary,strict=True):g.out[i]=t
    else:
        ops=roles(ctrl,vals,task,s.modes)
        ys=block.render(ctrl,ops,tree,policy,extra)
    ys=modify(task,ctrl,vals,ys,program)
    for j,y in zip(c.result,ys,strict=True):g.out[j]=y
    for group in ports(s.mod,'output'):
        if len(group)==1:g.out[group[0]]=alias(task,g,group[0])
    old=[i for i,t in enumerate(g.out) if t is None]
    for j,t in zip(old,clone(s.g,g,[s.g.out[i] for i in old]),strict=True):g.out[j]=t
    return g.prune()


def movement_cases(k):
    yield 'reverse',None
    for j in range(1,k):
        yield 'low'+str(j),Plan(tuple(range(k)),(1,)*k,j)
        yield 'high'+str(j),Plan(tuple(reversed(range(k))),(1,)*k,j)


def reconstruct(s,entry,lib):
    w=len(s.primary.word.c.result)
    task=Task(Relation(s.side or tuple(t.rule for t in s.modes),entry['style']),lib)
    path=entry['path']
    if path is None:
        require(entry['arm']=='classic','missing source')
        b=static(task.rel,lib)[1]
    else:b=next(direct(task,[tuple(path)],w))[1]
    require(sha(raw([b.cols,b.witness]))==entry['seal'],'program')
    logic=None
    if s.side:
        logic=next(block for cols,block in residual(s,b,lib) if tuple(cols)==tuple(entry['residual']))
    tree=base(w-1,entry['tree'])
    policy=cells(tree,entry['method'],random.Random(270))
    program=Plan.read(entry['program']) if entry['program'] else None
    return combine(s,b,tree,policy,logic,program)


def rtl(s,g):return g.verilog(s.top,s.mod['ports'],recover=False).encode()


def measure(text,top,method='abc'):
    with tempfile.TemporaryDirectory(prefix='processor-word-') as d:
        folder=Path(d)/'run'
        setup(folder)
        (folder/'candidate.v').write_bytes(text)
        try:return implement(folder,'candidate',top,style=method,prove=False)
        except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as e:
            return dict(error=type(e).__name__,met=False)


def run(a):
    t=cpu()
    w=time.monotonic()
    lib=library()
    seen=set()
    for name,src in sources(a):
        seen.add(name)
        q=json.loads((a.screens/(name+'.json')).read_bytes())
        cfg=q['cfg']
        require(cfg['source']==sha(src) and cfg.get('processor',cfg['code'])==evaluator(),'identity')
        s=recover(src,cfg['main'],cfg['other'])
        k=len(s.primary.word.c.result).bit_length()-1
        programs=dict(movement_cases(k))
        setup=dict(engine=code(),inputs=cfg,style=a.style,trees=a.trees,programs=a.programs,
                arms=a.arms,rule=a.method,residual=a.residual,map=a.map)
        rec=dict(cfg=setup,actions={},metrics={})
        target=a.out/(name+'.json')
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            old=json.loads(target.read_bytes())
            require(raw(old['cfg'])==raw(setup),'different plan')
            rec['metrics']=old['metrics']
        proved={}
        for tree,motion,arm in product(a.trees,a.programs,a.arms):
            origin='.'.join((a.style,arm,'0','bk','mux',a.residual))
            item=q['actions'][origin]
            p=programs[motion]
            entry=dict(arm=arm,path=item['path'],style=a.style,seal=item['seal'],residual=item['residual'],
                      tree=tree,program=p.encode() if p else None,method=a.method,origin=origin)
            g=reconstruct(s,entry,lib)
            h=sha(g.binary())
            if p is None and tree=='bk' and a.method=='mux':
                require(h==item['graph'],'base mismatch')
            label='.'.join([arm,motion,tree])
            if h not in proved:
                text=rtl(s,g)
                proof=verify(s,g)
                proved[h]=dict(graph=h,score=g.score(),proof=proof,text=sha(text))
                if a.map and h not in rec['metrics']:rec['metrics'][h]=measure(text,s.top)
            rec['actions'][label]=dict(entry,**proved[h])
            v=rec['metrics'].get(h,{})
            print(label,h[:9],g.score(),v.get('area'),v.get('slack'),v.get('error',''),round(cpu()-t,3),flush=True)
            write(target,rec)
        rec.update(cpu=cpu()-t,wall=time.monotonic()-w,peak_kib=resource.getrusage(0).ru_maxrss)
        write(target,rec)
    require(seen==set(a.only),'source missing')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','screens','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--trees',nargs='+',default=['bk','linear'])
    p.add_argument('--programs',nargs='+',default=['reverse','low2','high2'])
    p.add_argument('--arms',nargs='+',default=['map','catalogue','out','cold'])
    p.add_argument('--method',choices=['mux','generate'],default='mux')
    p.add_argument('--residual',default='solo')
    p.add_argument('--style',default='steady')
    p.add_argument('--map',action='store_true')
    run(p.parse_args())

