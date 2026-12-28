"""Area and timing study on complete variable shift cores.

All control valuations of the chosen shift operation are defined.
Arithmetic sign extension uses one fill input computed ahead of the
movement. A half-word output is always extended from the result sign.
"""
from circuit import (Motion,Plan,shifts,ladder,simulate,prove,emit,build,compile,
          Graph,Counter,cpu,time,require,random,argparse,Path,sha,raw,resource,
          json,zlib,db_open,lru_cache,replace,permutations,np,code as kernel)
from audit import write
from interventions import outcome,stamp


def code():return sha(Path(__file__).read_bytes()+kernel().encode())


def traditional(g,a,b,left,small,fill):
    h=len(a)//2
    def orient(v):return [g.MUX(left,x,y) for x,y in zip(v,v[::-1],strict=True)]
    u=orient([t if i<h else g.MUX(small,t,fill) for i,t in enumerate(a)])
    for j,c in enumerate(b):
        x=1<<j
        sel=c if x<h else g.AND(c,small^1)
        u=[g.MUX(sel,u[i],v) for i,v in enumerate(u[x:]+[fill]*x)]
    return orient(u)


def variable(g,a,b,left,small,fill,plan,narrow):
    if plan is None:return traditional(g,a,b,left,small,fill)
    s=shifts(len(a),narrow)
    amount=list(b)+[left]+([small] if narrow else [])
    return emit(g,a,amount,fill,plan,build(s,plan))


def form(m,p,narrow):
    k=m.bit_length()-1
    g=Graph(m+k+2+int(narrow))
    h=m//2
    a=[2*(i+1) for i in range(m)]
    b=[2*(i+m+1) for i in range(k)]
    left,sign=b[-1]+2,b[-1]+4
    small=sign+2 if narrow else 0
    select=g.MUX(small,a[-1],a[h-1])
    fill=g.AND(g.AND(sign,left^1),select)
    y=variable(g,a,b,left,small,fill,p,narrow)
    g.out=y[:h]+[g.MUX(small,t,y[h-1]) for t in y[h:]]
    return g.prune()


def cases(k):
    a=ladder(k)
    yield 'reverse',None
    for rank,order in enumerate((a.order,a.order[::-1])):
        choices=[0,k,k//2]
        for style in ('rotate','cross'):
            b=replace(a,order=order,style=style)
            for c in choices:
                yield f'{style}.{rank}.{c}',replace(b,cut=c)
        for name,stride,align in (('neg',-1,0),('skew',1,1),('align',1,(1<<k)-1)):
            yield f'{name}.{rank}',replace(a,order=order,strides=(stride,)*k,align=align)
        for mode in ('split','factor','clear'):
            yield f'{mode}.{rank}',replace(a,order=order,merge=mode)
    for align in (1,(1<<k)-1):
        yield 'fold.'+str(align),replace(a,style='fold',align=align)


def check(s,g,narrow):
    # Prove the real sign and half-word wrapper as well. It is a pure
    # conditional literal map with sign as an additional control.
    from circuit import basis
    m=s.width
    n=m*4*(1+int(narrow))
    h=m//2
    bits=np.arange(n)
    require(g.n==m+n.bit_length()-1 and len(g.out)==m,'wrapper')
    vals=np.empty((len(g.gates),n),np.int32)
    vals[:m+1]=np.arange(m+1)[:,None]*2
    for i in range(n.bit_length()-1):vals[m+1+i]=(bits>>i)&1
    for i,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        require(0<=x<2*i and 0<=y<2*i,'bad node')
        a,b=vals[x>>1]^(x&1),vals[y>>1]^(y&1)
        opp=(a>=0)&(b>=0)&((a^b)==1)
        vals[i]=np.where((a==0)|(b==0)|opp,0,np.where(a==1,b,
                np.where((b==1)|(a==b),a,-2)))
    v=np.array(g.out)
    ans=(vals[v>>1]^(v&1)[:,None]).T
    small=(bits//(4*m))>0
    left=((bits//m)&1)>0
    arithmetic=((bits//(2*m))&1)>0
    width=np.where(small,h,m)
    amount=bits%width
    for i in range(m):
        row=np.minimum(i,width-1)
        src=row+np.where(left,-amount,amount)
        want=np.where((src>=0)&(src<width),2*(1+src),
                  np.where(arithmetic&~left,2*width,0))
        require(np.all(want==ans[:,i]),'bad literal '+str(i))
    return n*m


def run(a):
    t=cpu()
    s=shifts(a.width,a.narrow)
    cfg=dict(engine=code(),width=s.width,narrow=a.narrow,setup=stamp() if a.map else None)
    d=dict(cfg=cfg,plans={},labels={})
    if a.out.exists():
        d=json.loads(a.out.read_bytes())
        require(raw(d['cfg'])==raw(cfg),'different study')
    pool={}
    for name,p in cases(s.k):
        g=form(a.width,p,a.narrow)
        h=sha(g.binary())
        if p:prove(s,compile(s,p))
        pins=check(s,g,a.narrow)
        d['plans'][name]=dict(program=p.encode() if p else None,graph=h,
                            score=g.score(),pins=pins)
        if h not in pool:
            print(name,h[:9],g.score(),round(cpu()-t,3),flush=True)
            pool[h]=g
    write(a.out,d)
    if a.map:
        for h,g in pool.items():
            if h in d['labels']:continue
            q=outcome({h:g})[h]
            d['labels'][h]=q
            print('measured',h[:9],q.get('area'),q.get('slack'),q.get('error',''),flush=True)
            write(a.out,d)
    print('complete',len(pool),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--narrow',action='store_true')
    parser.add_argument('--map',action='store_true')
    parser.add_argument('--width',type=int,default=32)
    run(parser.parse_args())

