"""Translate selected Yosys cells into a shared, technology-independent Boolean graph."""
from collections import Counter
from passes import share, product_sum, conditional_add
from graph import Graph, balanced, chunks


def extend(xs,n,signed=False):
    return xs[:n]+[xs[-1] if signed else 0]*max(0,n-len(xs))


class Compiler:
    def __init__(self,module,mode=1):
        self.mode=mode
        self.ports=module['ports']
        inputs=[b for x in self.ports.values() if x['direction']=='input' for b in x['bits']]
        self.outputs=[b for x in self.ports.values() if x['direction']=='output' for b in x['bits']]
        if len(inputs)!=len(set(inputs)) or not inputs or not self.outputs:raise ValueError('bad interface')
        self.values={'0':0,'1':1}
        self.values.update((x,2*i+2) for i,x in enumerate(inputs))
        self.g=Graph(len(inputs))
        self.driver={}
        self.uses=Counter(self.outputs)
        self.kind={}
        self.conn={}
        self.params={}
        self.order=[]
        self.override={}
        self.select={}
        for i,c in enumerate(module['cells'].values()):
            if not c['type'].startswith('$'):raise ValueError('not flat')
            self.kind[i]=c['type'][1:]
            a=self.conn[i]=c['connections']
            self.params[i]={k:int(v,2) for k,v in c['parameters'].items() if k in ('A_SIGNED','B_SIGNED')}
            if set(a)-{'A','B','S','Y'}:raise ValueError('unsupported ports')
            for y in a['Y']:
                if y in self.driver or y in self.values:raise ValueError('driven twice')
                self.driver[y]=i
            for port in set(a)-{'Y'}:self.uses.update(a[port])
        done=set()
        def visit(b):
            if b in self.values:return
            i=self.driver[b]
            if i in done:return
            done.add(i)
            for k,v in self.conn[i].items():
                if k!='Y':
                    for x in v:visit(x)
            self.order.append(i)
        for b in self.outputs:visit(b)

    def vec(self,xs):
        return [self.values[x] for x in xs]

    def run(self):
        for i in self.order:self.emit(i)
        if share(self):
            for i in self.order:self.emit(i)
        self.g.out=self.vec(self.outputs)
        return self.g.prune()

    def care(self):
        # A control literal is frozen in the unfused graph. Only mux arms
        # narrow observability. Other inputs inherit the whole output mask.
        g=self.g
        needed={y:1 for y in self.outputs}
        bounds={}
        for i in reversed(self.order):
            c=self.conn[i]
            m=bounds[i]=g.ANY(needed.get(y,0) for y in c['Y'])
            def mark(xs,guard):
                for x in xs:
                    if x in self.driver:needed[x]=g.OR(needed.get(x,0),guard)
            if self.kind[i] in ('mux','pmux'):
                s=self.vec(c['S'])
                mark(c['S'],m)
                mark(c['A'],g.AND(m,g.ANY(s)^1))
                for sel,arm in zip(s,chunks(c['B'],len(c['Y']))):
                    mark(arm,g.AND(m,sel))
            else:
                for k,xs in c.items():
                    if k!='Y':mark(xs,m)
        return bounds

    def dual(self,a,b,sub,cin=None):
        # The running bit is a carry for addition, a borrow for
        # subtraction. It propagates exactly when a XOR b XOR sub.
        g=self.g
        p=[g.XOR(x,y) for x,y in zip(a,b)]
        q=[g.XOR(x,sub) for x in p]
        cache={}
        def block(l,r):
            if r-l==1:return b[l],q[l]
            if (l,r) not in cache:
                m=(l+r)//2
                low,pl=block(l,m)
                high,ph=block(m,r)
                cache[l,r]=g.MUX(ph,high,low),g.AND(ph,pl)
            return cache[l,r]
        carries=[0 if cin is None else g.XOR(cin,sub)]
        for k in range(1,len(a)):
            d=min(k&-k,max(1,k//2))
            value,prop=block(k-d,k)
            carries.append(g.MUX(prop,value,carries[k-d]))
        return [g.XOR(x,y) for x,y in zip(p,carries)]

    def add(self,a,b,cin=0):
        g=self.g
        width=len(a)
        p=[g.XOR(x,y) for x,y in zip(a,b)]
        gen=[g.AND(x,y) for x,y in zip(a,b)]
        cache={}
        def block(l,r):
            if r-l==1:return gen[l],p[l]
            if (l,r) not in cache:
                m=(l+r)//2
                gl,pl=block(l,m)
                gh,ph=block(m,r)
                cache[l,r]=(g.OR(gh,g.AND(ph,gl)),g.AND(ph,pl))
            return cache[l,r]
        carries=[cin]
        for k in range(1,width+1):
            if self.mode==1:
                d=min(k&-k,max(1,k//2))
            elif self.mode==2:
                d=1<<(max(1,k-1).bit_length()-1)
            else:
                d=1 if k%4 else 4
            carry,prop=block(k-d,k)
            carries.append(g.OR(carry,g.AND(prop,carries[k-d])))
        return [g.XOR(x,y) for x,y in zip(p,carries)],carries[-1]

    def add_tree(self,i,n):
        # Flatten only when every intermediate modulus is at least the
        # final one. Compress columns in parallel, then resolve carries.
        g=self.g
        cols=[[] for _ in range(n)]
        def walk(bits,signed):
            j=self.driver.get(bits[0])
            if (len(bits)>=n and j is not None and self.kind[j]=='add'
                and bits==self.conn[j]['Y'] and max(self.uses[x] for x in bits)==1):
                for p in ['A','B']:walk(self.conn[j][p],self.params[j].get(p+'_SIGNED',0))
                return
            for k,x in enumerate(extend(self.vec(bits),n,signed)):
                if x:cols[k].append(x)
        for p in ['A','B']:walk(self.conn[i][p],self.params[i].get(p+'_SIGNED',0))
        return self.compress(cols)

    def multiply(self,a,b,n):
        # Shift and add signed digits for a constant coefficient.
        # Only small variable products are lowered to partial products.
        g=self.g
        cols=[[] for _ in range(n)]
        if set(a)<={0,1}:a,b=b,a
        if set(b)<={0,1}:
            c=sum(x<<i for i,x in enumerate(b))
            for shift in range(n):
                if c&1:
                    digit=1 if c%4==1 else -1
                    for k,x in enumerate(a[:n-shift]):
                        cols[k+shift].append(x^int(digit<0))
                    if digit<0:cols[shift].append(1)
                    c-=digit
                c>>=1
        else:
            if n>16:raise ValueError('wide product')
            for i,x in enumerate(a):
                for j,y in enumerate(b[:n-i]):cols[i+j].append(g.AND(x,y))
        return self.compress(cols)

    def compress(self,cols):
        n=len(cols)
        g=self.g
        while max(map(len,cols))>2:
            nxt=[[] for _ in range(n+1)]
            for k,col in enumerate(cols):
                for group in chunks(col,3):
                    if len(group)<3:nxt[k].extend(group);continue
                    a,b,c=group
                    u=g.XOR(a,b)
                    nxt[k].append(g.XOR(u,c))
                    nxt[k+1].append(g.OR(g.AND(a,b),g.AND(c,u)))
            cols=nxt[:n]
        return self.add(*[[col[j] if j<len(col) else 0 for col in cols] for j in [0,1]])[0]

    def shift(self,a,b,right,fill):
        g=self.g
        n=len(a)
        if a.count(1)==1 and set(a)<={0,1} and not fill and n>8:
            pos=a.index(1)
            return [g.ALL(sel^int(not (idx>>j)&1) for j,sel in enumerate(b))
                    if 0<=idx<(1<<len(b)) else 0
                    for idx in (pos-k if right else k-pos for k in range(n))]
        for j,sel in enumerate(b):
            d=min(1<<j,n)
            end=[fill]*d
            shifted=a[d:]+end if right else end+a[:n-d]
            a=[g.MUX(sel,x,y) for x,y in zip(a,shifted)]
        return a

    def emit(self,i):
        g=self.g
        c=self.conn[i]
        op=self.kind[i]
        n=len(c['Y'])
        sa=self.params[i].get('A_SIGNED',0)
        sb=self.params[i].get('B_SIGNED',0)
        a=self.vec(c['A'])
        b=self.vec(c.get('B',[]))
        s=self.vec(c.get('S',[]))
        if i in self.override:z=self.override[i]
        elif op=='mux':z=[g.MUX(self.select.get(i,s[0]),x,y) for x,y in zip(a,b)]
        elif op=='pmux':
            arms=chunks(b,n)
            if self.mode!=3 and g.disjoint(s):z=product_sum(self,i)
            elif g.disjoint(s):
                off=g.ANY(s)^1
                z=[g.ANY([g.AND(off,a[k])]+[g.AND(t,arm[k]) for t,arm in zip(s,arms)]) for k in range(n)]
            else:
                z=a
                for t,arm in reversed(list(zip(s,arms))):
                    z=[g.MUX(t,x,y) for x,y in zip(z,arm)]
        elif op in ['and','or','xor','xnor']:
            f={'and':g.AND,'or':g.OR,'xor':g.XOR,'xnor':g.XOR}[op]
            z=[f(x,y)^int(op=='xnor') for x,y in zip(extend(a,n,sa),extend(b,n,sb))]
        elif op in ['not','pos']:
            z=[x^int(op=='not') for x in extend(a,n,sa)]
        elif op in ['reduce_and','reduce_or','reduce_bool','reduce_xor','reduce_xnor','logic_not','logic_and','logic_or']:
            if op=='reduce_and':v=g.ALL(a)
            elif op in ('reduce_xor','reduce_xnor'):v=g.parity(a)^int(op=='reduce_xnor')
            elif op=='logic_and':v=g.AND(g.ANY(a),g.ANY(b))
            elif op=='logic_or':v=g.OR(g.ANY(a),g.ANY(b))
            else:v=g.ANY(a)^int(op=='logic_not')
            z=extend([v],n)
        elif op in ['eq','ne','eqx','nex','lt','le','gt','ge']:
            size=max(len(a),len(b))
            a,b=extend(a,size,sa),extend(b,size,sb)
            if op in ['eq','ne','eqx','nex']:
                v=g.ANY(g.XOR(x,y) for x,y in zip(a,b))^int(op in ['eq','eqx'])
            else:
                if sa and sb:a[-1]^=1;b[-1]^=1
                if op in ['gt','le']:a,b=b,a
                _,co=self.add(a,[x^1 for x in b],1)
                v=co^int(op in ['lt','gt'])
            z=extend([v],n)
        elif op=='mul':
            z=self.multiply(extend(a,n,sa),extend(b,n,sb),n)
        elif op in ['add','sub','neg']:
            if op=='add':z=(conditional_add(self,i) if self.mode!=3 else None) or self.add_tree(i,n)
            else:
                if op=='neg':a,b,sa,sb=[0],a,0,sa
                a,b=extend(a,n,sa),extend(b,n,sb)
                inv=int(op!='add')
                z=self.add(a,[x^inv for x in b],inv)[0]
        elif op in ['shl','shr','sshl','sshr']:
            right=op.endswith('r')
            width=max(n,len(a))
            z=self.shift(extend(a,width,sa),b,right,a[-1] if op=='sshr' and sa else 0)[:n]
        else:raise ValueError('unsupported: '+op)
        if len(z)!=n:raise ValueError('wrong width')
        self.values.update(zip(c['Y'],z))
