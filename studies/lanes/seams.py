"""Mode-specific changes of Boolean basis on a common binary data tree.

For a set U of lane pins, take cofactors with respect to all assignments
of U in each control mode. If there are at most two different cofactors
in each mode, the group's dependence can be carried by one conditional
wire. Its polarity may change from mode to mode. A pair of compatible
child wires determines the corresponding parent response. Mode-specific
polarity choices affect the gate costs of both adjacent vertices.
"""
from catalogue import (library,scalar,variable,basis,validate,require,raw,sha,Path,
                       lru_cache,itertools,time,Counter,code as cells)
from symbols import complete,cof,support,flip
from factorize import splitset,pack,Algebra


def code():return sha(Path(__file__).read_bytes()+cells().encode())


def subsets(mask):
    u=mask
    while True:
        yield u
        if not u:break
        u=(u-1)&mask


@lru_cache(262144)
def signature(d,f,group):
    if not (support(d,f)&group):return 0
    unit,xs=basis(d)
    live=[(unit,f)]
    for idx in range(d):
        if not group>>idx&1:continue
        follow=[]
        for rows,t in live:
            lo,hi=cof(d,t,idx)
            if lo==hi:follow.append((rows,t))
            else:follow.extend(((rows&~xs[idx],lo),(rows&xs[idx],hi)))
        live=follow
    v0=live[0][1]
    other=None
    mask=0
    for rows,v in live:
        if v==v0:continue
        if other is not None and v!=other:return None
        other=v
        mask|=rows
    require(not mask&1,'phase normalization')
    return mask


def trailing(t):return (t&-t).bit_length()-1 if t else 0


def polarity(t,u,v,w):
    if t is None:return None
    if u:t=((t&5)<<1)|((t&10)>>1)
    if v:t=((t&3)<<2)|((t&12)>>2)
    return 15-t if w else t


@lru_cache(262144)
def lut(unit,a,b,y):
    u,v=trailing(a),trailing(b)
    out=(y&1)|((y>>u&1)<<1)|((y>>v&1)<<2)|((y>>(u|v)&1)<<3)
    z=0
    for j in range(4):
        if out>>j&1:z|=(a if j&1 else unit^a)&(b if j&2 else unit^b)
    require(z==y,'invalid functional decomposition')
    return out


@lru_cache(128)
def variants(count):
    return tuple(tuple(polarity(t,i&1,i>>1&1,i>>2&1) for i in range(8)) for t in range(16))


class Instance:
    def __init__(self,d,m,rows):
        require(1<=d<=6 and 0<=m<=10 and len(rows)==1<<m,'control dimensions')
        self.d=d
        self.m=m
        self.rows=rows
        self.unit,self.xs=basis(d)
        self.target=complete(d,rows)
        self.functions=tuple(dict.fromkeys(self.target))
        lookup={v:i for i,v in enumerate(self.functions)}
        self.lookup=tuple(lookup[x] for x in self.target)
        self.count=len(self.functions)
        self.root=0
        for f in self.functions:self.root|=support(d,f)
        self.axes={}
        self.outputs={}
        self.splits={}
        self.active={}
        self.terms={}
        for u in sorted(subsets(self.root)):
            if not u:continue
            n=u.bit_count()
            if u==self.root:
                values=self.functions
            else:values=tuple(signature(d,t,u) for t in self.functions)
            if None in values:continue
            if n>1:
                choices=tuple((a,b) for a,b in splitset(u) if a in self.outputs and b in self.outputs)
                if not choices:continue
                self.splits[u]=choices
            self.axes[u]=tuple(i for i in range(d) if u>>i&1)
            self.outputs[u]=values
            self.active[u]=pack(support(d,t)&u!=0 for t in self.functions)
        for u,choices in self.splits.items():
            for a,b in choices:
                self.terms[a,b]=tuple(lut(self.unit,x,y,z) if u==self.root or self.active[u]>>j&1 else None
                    for j,(x,y,z) in enumerate(zip(self.outputs[a],self.outputs[b],
                                                self.outputs[u],strict=True)))

    @property
    def eligible(self):return self.root==0 or self.root in self.outputs

    def orientations(self,u):
        if u==self.root or u.bit_count()<=1:return (0,)
        choices=self.active[u]
        # Complementing the entire wire is free. Fix its first active mode.
        return tuple(sorted(subsets(choices&(choices-1))))

    def truth(self,a,b,x,y,z):
        return tuple(polarity(t,x>>i&1,y>>i&1,z>>i&1)
                    for i,t in enumerate(self.terms[a,b]))

    def columns(self,values):
        return tuple(values[j] for j in self.lookup)

    def masks(self,a,b,x,y,z):
        return sum(1<<v for v in set(self.truth(a,b,x,y,z)) if v is not None)

    def materialize(self,program,lib=None):
        lib=lib or library()
        if self.root.bit_count()<2:
            expr=Algebra(self.d,self.m).direct(self.target)
        else:
            def visit(u,phase):
                if u.bit_count()==1:
                    require(phase==0,'modified input')
                    return variable(trailing(u))
                a,b,x,y=program[u,phase]
                require((a,b) in self.splits[u] and not (x&~self.active[a] or y&~self.active[b]),
                        'invalid program')
                args=visit(a,x),visit(b,y)
                v=self.columns(self.truth(a,b,x,y,phase))
                return lib.lower(v,self.m,args)
            expr=visit(self.root,0)
        validate(expr,self.d,self.m,self.rows)
        return expr

    def trace(self,program,lib=None):
        lib=lib or library()
        if self.root.bit_count()<2:return []
        def visit(u,z):
            if u.bit_count()<=1:return []
            a,b,x,y=program[u,z]
            tag=self.masks(a,b,x,y,z)
            return [dict(group=u,phase=z,left=a,right=b,lphase=x,rphase=y,
                         signature=tag,bill=lib.cost[tag])]+visit(a,x)+visit(b,y)
        return visit(self.root,0)


def program(trail):
    return {(v['group'],v['phase']):(v['left'],v['right'],v['lphase'],v['rphase']) for v in trail}
