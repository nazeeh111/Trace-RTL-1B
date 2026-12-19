"""Cross-operator resource sharing. All guards refer to the pre-transform graph."""
from collections import defaultdict
from graph import chunks


def merge_addsub(net,bounds):
    g=net.g
    adds=defaultdict(list)
    comps=defaultdict(list)
    subs=[]
    for i in net.order:
        c=net.conn[i]
        kind=net.kind[i]
        if kind not in ['lt','ge','gt','le','add','sub']:continue
        if len(c['A'])!=len(c['B']) or len(c['A'])<4:continue
        a,b=tuple(c['A']),tuple(c['B'])
        if kind in ['lt','ge','gt','le']:
            comps[a,b].append(i)
        elif len(c['Y'])==len(c['A']):
            if kind=='sub':subs.append((i,a,b))
            else:
                adds[a,b].append(i)
                adds[b,a].append(i)
    for j,a,b in subs:
        for i in adds[a,b]:
            if i in net.override:continue
            ma,mb=bounds[i],bounds[j]
            if not g.disjoint([ma,mb]):continue
            flags=[k for k in comps[a,b] if g.disjoint([ma,bounds[k]])]
            aux=g.ANY([mb]+[bounds[k] for k in flags])
            sub=g.separator(ma,aux,min([ma^1,aux],key=lambda v:g.level[v>>1]))
            aa,bb=net.vec(a),net.vec(b)
            if net.mode==1:
                z=net.dual(aa,bb,sub)
            else:
                ib=[g.XOR(x,sub) for x in bb]
                z,carry=net.add(aa,ib,sub)
            net.override[i]=net.override[j]=z
            for k in flags:
                signed=net.params[k].get('A_SIGNED') and net.params[k].get('B_SIGNED')
                msb=aa[-1] if signed else bb[-1]
                lower=g.MUX(g.XOR(aa[-1],bb[-1]),z[-1],msb)
                if net.kind[k] in ['gt','le']:
                    neq=g.ANY(g.XOR(x,y) for x,y in zip(aa,bb))
                    lower=g.AND(lower^1,neq)
                lower^=int(net.kind[k] in ['le','ge'])
                net.override[k]=[lower]+[0]*(len(net.conn[k]['Y'])-1)
            break


def barrel(net,i):
    c=net.conn[i]
    n=len(c['Y'])
    if n<8:return
    if net.kind[i] in ['shl','shr','sshl','sshr'] and len(c['A'])==n:
        right=net.kind[i].endswith('r')
        fill=c['A'][-1] if net.kind[i]=='sshr' and net.params[i].get('A_SIGNED') else '0'
        return right,c['A'],[(min(1<<k,n),sel,fill) for k,sel in enumerate(c['B'])]
    if net.kind[i]!='mux':return
    stages=[]
    direction=None
    current=c['Y']
    while True:
        idx=net.driver.get(current[0])
        if idx is None or net.kind[idx]!='mux' or net.conn[idx]['Y']!=current:break
        cc=net.conn[idx]
        a,b=cc['A'],cc['B']
        opts=[]
        d=1
        while d<n:
            if a[d:]==b[:-d] and len(set(net.vec(b[-d:])))==1:opts.append((True,d,b[-1]))
            if a[:-d]==b[d:] and len(set(net.vec(b[:d])))==1:opts.append((False,d,b[0]))
            d*=2
        if len(opts)!=1:break
        right,d,fill=opts[0]
        if direction is not None and right!=direction:break
        direction=right
        stages.append((d,cc['S'][0],fill))
        current=a
    if len(stages)>=3:return direction,current,stages[::-1]


def merge_barrels(net,bounds):
    g=net.g
    groups=defaultdict(list)
    for i in reversed(net.order):
        desc=barrel(net,i)
        if not desc:continue
        right,x,stages=desc
        if len(stages)<3:continue
        key=(len(x),tuple(d for d,s,f in stages))
        groups[key].append((i,right,x,stages))
    def blend(s,a,b):return [g.MUX(s,x,y) for x,y in zip(a,b)]
    excluded=set()
    for key in sorted(groups,key=lambda k:-len(k[1])):
        for i,ri,xi,si in groups[key]:
            if i in excluded:continue
            for j,rj,xj,sj in groups[key]:
                if j in excluded or j==i:continue
                if not g.disjoint([bounds[i],bounds[j]]):continue
                sel=g.separator(bounds[i],bounds[j],min([bounds[i]^1,bounds[j]],key=lambda v:g.level[v>>1]))
                reverse=ri!=rj
                z=blend(sel,net.vec(xi),net.vec(xj)[::-1] if reverse else net.vec(xj))
                for (d,sa,fa),(_,sb,fb) in zip(si,sj):
                    choose=g.MUX(sel,net.values[sa],net.values[sb])
                    fill=g.MUX(sel,net.values[fa],net.values[fb])
                    shift=z[d:]+[fill]*d if ri else [fill]*d+z[:len(z)-d]
                    z=blend(choose,z,shift)
                net.override[i]=net.override[j]=blend(sel,z,z[::-1]) if reverse else z
                excluded.update([i,j])
                break


def prefix_xor(g,terms,max_chain):
    if len(terms)<=max_chain:
        result=[]
        acc=0
        for x in terms:
            acc=g.XOR(acc,x)
            result.append(acc)
        return result
    pair=[g.XOR(a,b) for a,b in zip(terms[::2],terms[1::2])]
    small=prefix_xor(g,pair,max_chain)
    out=[terms[0]]
    for i,v in enumerate(small):
        out.append(v)
        if 2*i+2<len(terms):out.append(g.XOR(v,terms[2*i+2]))
    return out


def linear_prefixes(net):
    groups=defaultdict(list)
    for i in net.order:
        if net.kind[i] not in ('reduce_xor','reduce_xnor'):continue
        a=net.conn[i]['A']
        if len(set(a))!=len(a) or len(a)<2:continue
        groups[len(a)].append(i)
    for n in sorted(groups,reverse=True):
        for i in groups[n]:
            if i in net.override:continue
            chain=[i]
            terms=set(net.conn[i]['A'])
            ordered=[]
            for width in range(n-1,1,-1):
                sub=next((j for j in groups.get(width,[]) if j not in net.override and set(net.conn[j]['A'])<terms),None)
                if sub is None:break
                chain.append(sub)
                smaller=set(net.conn[sub]['A'])
                ordered.append(next(iter(terms-smaller)))
                terms=smaller
            if len(chain)<4:continue
            seq=[net.g.parity(net.vec(net.conn[chain[-1]]['A']))]+net.vec(ordered[::-1])
            vals=prefix_xor(net.g,seq,{1:8,2:8,3:24}[net.mode])
            for j,v in zip(chain[::-1],vals):
                net.override[j]=[v^int(net.kind[j]=='reduce_xnor')]+[0]*(len(net.conn[j]['Y'])-1)


def share(net):
    linear_prefixes(net)
    if net.order:
        g=net.g
        bounds=net.care()
        for i in net.order:
            if net.kind[i]!='mux' or bounds[i]==1:continue
            sel=net.values[net.conn[i]['S'][0]]
            if g.level[sel>>1]<1:continue
            alt=g.separator(g.AND(bounds[i],sel^1),g.AND(bounds[i],sel),sel)
            if alt!=sel:net.select[i]=alt
        merge_addsub(net,bounds)
        merge_barrels(net,bounds)
    return len(net.override)+len(net.select)


def product_sum(net,i):
    # Flatten private parallel muxes. Complementary min/max arms and
    # duplicate buses use shared select logic. Keep barrel stages intact.
    netc=net.conn
    g=net.g
    n=len(netc[i]['Y'])
    terms=[]
    def collect(j,enable):
        c=netc[j]
        s=net.vec(c['S'])
        buses=[c['A']]+chunks(c['B'],n)
        guards=[g.ANY(s)^1]+s
        for v,x in zip(guards,buses):
            m=g.AND(enable,v)
            if not m or all(t=='0' for t in x):continue
            k=net.driver.get(x[0])
            private=k is not None and netc[k]['Y']==x and k not in net.override and all(net.uses[t]==1 for t in x)
            if private and net.kind[k]=='pmux' and g.disjoint(net.vec(netc[k]['S'])):
                collect(k,m)
            else:terms.append((tuple(x),m,k if private else None))
    collect(i,1)
    pairs=defaultdict(int)
    for x,m,k in terms:
        if k is not None and net.kind[k]=='mux':
            pairs[frozenset((tuple(netc[k]['A']),tuple(netc[k]['B'])))]+=1
    data=defaultdict(list)
    groups=defaultdict(dict)
    for x,m,k in terms:
        if k is not None and net.kind[k]=='mux':
            a,b=tuple(netc[k]['A']),tuple(netc[k]['B'])
            if pairs[frozenset((a,b))]>1 or set(a)=={'0'} or set(b)=={'0'}:
                s=net.select.get(k,net.values[netc[k]['S'][0]])
                data[a].append(g.AND(m,s^1))
                data[b].append(g.AND(m,s))
                continue
        data[x].append(m)
        if (k is not None and net.kind[k] in ['or','and','xor']
                and len(netc[k]['A'])==len(netc[k]['B'])==n):
            key=frozenset((tuple(netc[k]['A']),tuple(netc[k]['B'])))
            groups[key][net.kind[k]]=x
    for family in groups.values():
        # A | B = (A XOR B) | (A AND B).
        if len(family)==3:
            m=data.pop(family['or'])
            for op in ('and','xor'):data[family[op]].extend(m)
    items=cofactor_buses(net,data,n)
    items.extend((net.vec(x),g.ANY(gs)) for x,gs in data.items())
    result=[]
    for k in range(n):
        by_bit=defaultdict(list)
        for x,m in items:
            if x[k]:by_bit[x[k]].append(m)
        result.append(g.ANY(g.AND(bit,g.ANY(ms)) for bit,ms in by_bit.items()))
    return result


def conditional_add(net,i):
    # Detect a broadcast conditional inversion, optionally followed by
    # a one-bit addend. Carry-in and inversion need not be identical.
    c=net.conn[i]
    n=len(c['Y'])
    if n<4:return None
    cin=0
    for port,other in [('A','B'),('B','A')]:
        a,b=c[port],c[other]
        if set(b[1:])<={'0'} and len(a)==n and (len(b)==n or not net.params[i].get(other+'_SIGNED')):
            j=net.driver.get(a[0])
            if j is not None and net.kind[j]=='add' and net.conn[j]['Y']==a:
                cin=net.values[b[0]]
                c=net.conn[j]
                break
    for port,other in [('A','B'),('B','A')]:
        a,b=c[port],c[other]
        if len(a)!=n or len(b)!=n:continue
        j=net.driver.get(b[0])
        if j is None or net.kind[j]!='xor' or net.conn[j]['Y']!=b:continue
        for d,e in [('A','B'),('B','A')]:
            x,y=net.conn[j][d],net.conn[j][e]
            if len(x)==n==len(y) and len(set(y))==1:
                return net.dual(net.vec(a),net.vec(x),net.values[y[0]],cin)
    return None


def cofactor_buses(net,data,n):
    """Replace repeated bitwise logic by shared control cofactors."""
    if n<4:return []
    g=net.g
    def parse(xs):
        if len(set(xs))==1:return ('ctrl',net.values[xs[0]]),set(),True
        j=net.driver.get(xs[0])
        if j is not None and j not in net.override and tuple(net.conn[j]['Y'])==xs:
            kind=net.kind[j]
            ins=[tuple(net.conn[j][k]) for k in ('A','B') if k in net.conn[j]]
            if kind in ['and','or','xor','xnor','not'] and all(len(x)==n for x in ins):
                args=[parse(x) for x in ins]
                return (kind,*(a[0] for a in args)),set().union(*(a[1] for a in args)),any(a[2] for a in args)
        return ('wire',xs),{xs},False
    def evaluate(expr,assignments):
        op=expr[0]
        if op=='ctrl':return expr[1]
        if op=='wire':return assignments[expr[1]]
        a=evaluate(expr[1],assignments)
        if op=='not':return a^1
        b=evaluate(expr[2],assignments)
        f={'and':g.AND,'or':g.OR,'xor':g.XOR,'xnor':g.XOR}[op]
        return f(a,b)^int(op=='xnor')
    patterns={x:parse(x) for x in data}
    items=[]
    for expr,bases,control in patterns.values():
        if len(bases)!=2:continue
        common=[x for x in data if patterns[x][1] and patterns[x][1]<=bases]
        if len(common)<2 or not any(patterns[x][2] for x in common):continue
        a,b=sorted(bases,key=lambda x:tuple(map(str,x)))
        arms=[(g.ANY(data.pop(x)),patterns[x][0]) for x in common]
        def term(u,v):
            return g.ANY(g.AND(m,evaluate(e,{a:u,b:v})) for m,e in arms)
        f00,f01,f10,f11=[term(u,v) for u in [0,1] for v in [0,1]]
        result=[]
        for x,y in zip(net.vec(a),net.vec(b)):
            if net.mode==1:
                z=g.MUX(x,g.MUX(y,f00,f01),g.MUX(y,f10,f11))
            else:
                z=g.MUX(g.XOR(x,y),g.MUX(y,f00,f11),g.MUX(y,f10,f01))
            result.append(z)
        items.append((result,1))
    return items
