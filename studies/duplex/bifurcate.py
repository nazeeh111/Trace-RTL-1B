"""Check and lower a shared formula library to executable one-bit programs.

The native enumerator never supplies assignments to this reader. The
reference implementation recovers the whole capability set from scratch,
including state phase, stateless singleton invariants and cofactor choices.
"""
from lattice import (Index,Path,Program,pack,Rule,require,truth,np,sha,
        improvement,Counter,argparse,time,resource,transform)
from twoport import MUX,AND,XOR

MODES=tuple((i*17,0) for i in range(16))+((105,113),(105,178),(0,144),(0,178))


def assemble(pins,k,swap,x,y):
    require(0<=k<6 and swap in (0,1) and 1<=pins<=11,'cell descriptor')
    gates=[]
    fresh=iter(range(8,8+2*pins,2))

    def gate(op,a,b,c=0):
        gates.append((op,a,b,c))
        return 2*(3+pins+len(gates))

    def expr(text,z):
        tokens=iter(text)
        def parse():
            op=next(tokens)
            if op=='p':return next(fresh)
            if op=='~':return parse()^1
            if op in 'xy01z':return dict(x=2,y=4,z=z)[op] if op in 'xyz' else int(op)
            if op=='&':return gate(AND,parse(),parse())
            if op=='^':return gate(XOR,parse(),parse())
            require(op=='?','unknown gate')
            return gate(MUX,parse(),parse(),parse())
        out=parse()
        require(next(tokens,None) is None,'trailing tokens')
        return out

    u=expr(x,0)
    v=expr(y,u)
    w,g=(v,u) if swap else (u,v)
    out=gate(AND,gate(XOR,w^(k&1),6),next(fresh))
    require(next(fresh,None) is None,'extra pin')
    if k<2:carry=gate(MUX,w,g,6)
    elif k<4:carry=gate(AND,g^1,gate(AND,w,6)^1)^1
    else:carry=gate(AND,g,gate(AND,w^1,7)^1)
    return Program(pins,tuple(gates),(out,carry))


def validate(rules,line):
    a,b,c,d,e,x,y=line.split()
    mask,cost,pins,k,swap=map(int,(a,b,c,d,e))
    r=assemble(pins,k,swap,x,y)
    require(r.cost==cost,'wrong gate bill')
    t=[Rule(0,*m,0,0) for m in MODES]
    answers=r.solve(t)
    inferred=sum(1<<i for i,q in enumerate(t) if answers[q])
    require(inferred==mask,f'coverage {mask} vs {inferred} for {line}')
    allowed=rules.demand(m for i,m in enumerate(MODES) if mask&(1<<i))
    key=pack(r)
    target=np.array([a+256*b for a,b in (r.table(w) for w in range(1<<pins))])
    require(np.array_equal(target,truth(key)),'truth table mismatch')
    return allowed,key


def run(a):
    started=time.process_time()
    table,_=Index.restore(a.bank)
    rules=table.rules
    require(set(rules.modes)==set(MODES),'operation vocabulary')
    inputs=[p.read_bytes() for p in a.library]
    rows=[s for data in inputs for s in data.decode().splitlines()]
    before=table.labels()
    space=table.universe()
    expected,keys=zip(*(validate(rules,s) for s in rows),strict=True)
    b=rules.evaluate(keys)
    require(np.array_equal(b.masks[:,0],expected),'lowered mask disagrees')
    plain=table.fork()
    plain.add(b,False)
    changed=table.add(b)
    require(table.audit()==len(table.books),'witness check')
    stats=dict(source=sha(a.bank.read_bytes()),libraries=list(map(sha,inputs)),checked=len(rows),
            distinct=len(set(keys)),changed=changed,profile=len(table.books),
            unsymmetrized=improvement(before,plain.labels(),space),
            signed=improvement(before,table.labels(),space),all=table.best(len(table.cost)-1).hex())
    h=table.snapshot(a.out,stats)
    q,v=Index.restore(a.out)
    require(np.array_equal(q.cost,table.cost) and v==stats,'replay')
    print(stats,h,round(time.process_time()-started,4),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('library',type=Path,nargs='+')
    run(p.parse_args())
