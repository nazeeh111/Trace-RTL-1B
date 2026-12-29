"""Late wiring of an unmasked ALU. Check all eight local input patterns.

At each use of the shifted operand independently choose the original
wire or the output of an identity-capable shifter. In movement modes
the output is treated as *unrelated* to either operand, even though
one bit must be copied or padded. In every other mode the shifter must
be the identity. Prove the full circuit again after reconnecting it.
"""
from splice import (Path,scope,sources,recover,measure,rtl,verify,sha,require,Counter,
                static,block,weights,raw,base,cells,identify,movement_cases,Control,
                cpu,time,resource,random,write,json,argparse,library,code as core)
import splice
from symbols import semantic,variable
from dataclasses import replace
from unittest.mock import patch
from itertools import product


def code():return sha(Path(__file__).read_bytes()+core().encode())


def terminals(e,src):
    if e[0]=='x':return int(e[1]==src)
    if e[0]=='s':return 0
    return sum(terminals(v,src) for v in e[1:])


def join(x,src,bits):
    if x[0]=='x':return variable(2) if x[1]==src and next(bits) else x
    if x[0]=='s':return x
    return (x[0],)+tuple(join(v,src,bits) for v in x[1:])


def checked(b,src,moves,where):
    bits=iter(where)
    expr=tuple(join(v,src,bits) for v in b.cols)
    require(next(bits,None) is None,'extra selectors')
    m=len(moves).bit_length()-1
    values=tuple(semantic(v,3,m) for v in expr)
    for j,move in enumerate(moves):
        if not move:continue
        p,v,z=(q[j] for q in values)
        k=255*b.initial[j]
        if not b.gate[j] or z^(k if b.enable[j] else 0)!=240:return
        if b.enable[j] and ((p&k)|(~p&v))!=k:return
    return replace(b,cols=expr)


class Pins(Control):
    def column(self,signals,words):
        return super().column(signals,(*words,self.replacement[self.select]))


def choices(s,b,cap=12):
    src,_,k,moves=identify(s.primary)
    loc=sum(terminals(e,src) for e in b.cols)
    require(0<loc<=cap,'contact bound')
    for where in product((0,1),repeat=loc):
        q=checked(b,src,moves,where)
        if q:yield ''.join(map(str,where)),q


def layout(s,b,tree,kind):
    src,_,k,_=identify(s.primary)
    seq=base((1<<k)-1,tree)
    forms=cells(seq,'mux',random.Random(270))
    plan=dict(movement_cases(k))[kind]
    with patch.object(splice,'Feed',Pins):
        return splice.fuse(s,b,seq,plan,src,forms)


def trial(s,lib,net,style,arm,w,tree,kind):
    values=scope(s)
    t=cpu()
    b,path=block(values,arm,style,w,lib,net)
    distinct=set()
    stats=Counter()
    graphs={}
    results={}
    for label,q in choices(s,b):
        g=layout(s,q,tree,kind)
        stats.update(valid=1)
        h=sha(g.binary())
        if h in distinct:continue
        distinct.add(h)
        proof=verify(s,g)
        stats.update(verified=1)
        info=dict(keys=label,score=g.score(),proof=proof,seal=sha(raw(q.cols)),graph=h)
        graphs[h]=g
        results[label]=info
    require(results,'no identity-preserving wiring')
    return dict(stats=dict(stats),program=path,results=results,elapsed=cpu()-t),graphs


def run(a):
    lib=library()
    net=weights(a.model)[0]
    for name,src in sources(a):
        s=recover(src)
        try:scope(s)
        except (ValueError,ArithmeticError):
            print(name,"unsupported data movement or wiring",flush=True)
            continue
        w=len(s.primary.word.c.result)
        plan=dict(engine=code(),source=sha(src),checkpoint=sha(a.model.read_bytes()),styles=a.styles,
                  arms=a.arms,tree=a.tree,shift=a.shift,map=a.map)
        dest=a.out/(name+'.json')
        dest.parent.mkdir(parents=True,exist_ok=True)
        info=dict(plan=plan,decisions={},metrics={})
        if dest.exists():
            info=json.loads(dest.read_bytes())
            require(raw(info['plan'])==raw(plan),'plan changed')
        for style,arm_ in product(a.styles,a.arms):
            key=style+'.'+arm_
            if key in info['decisions']:continue
            q,graphs=trial(s,lib,net,style,arm_,w,a.tree,a.shift)
            print(key,q['stats'],[(k,t['score']) for k,t in q['results'].items()],flush=True)
            if a.map:
                for h,g in graphs.items():
                    if h in info['metrics']:continue
                    v=measure(rtl(s,g),s.top)
                    info['metrics'][h]=v
                    print(h[:10],v.get('area'),v.get('slack'),v.get('error'),flush=True)
                    write(dest,info)
            info['decisions'][key]=q
            write(dest,info)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('inputs','out','model'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--styles',nargs='+',default=['steady','free','blank'])
    p.add_argument('--arms',nargs='+',default=['static','catalogue','mapping'])
    p.add_argument('--shift',default='reverse')
    p.add_argument('--tree',default='bk')
    p.add_argument('--map',action='store_true')
    run(p.parse_args())
