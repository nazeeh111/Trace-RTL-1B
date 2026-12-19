"""Deterministic synthetic CPU combinational tasks. Split roots before variants."""
import random
from hashlib import sha256

WIDTHS=(5,6,7,8,9,10,12,14,16,18,20,24,28,32,33,40,48,64)
KINDS=('arith','logic','router','align','test','table','priority','prefix','blend','mix')
def cat(xs):
    return '{'+', '.join(xs)+'}'
def rep(s,n):
    return '{'+str(n)+'{'+s+'}}'
def join(op,xs,default="1'b0"):
    return '('+(' '+op+' ').join(xs)+')' if xs else default
def reverse(x,n):
    return cat([f'{x}[{i}]' for i in range(n)])
def masked(e,x,w):
    return f'({rep(e,w)} & ({x}))'
def mux(e,x,y):
    return f'(({e}) ? ({x}) : ({y}))'

class Task:
    def __init__(self,seed,kind=None):
        self.seed=seed
        r=random.Random(seed*277+3952)
        self.kind=kind or KINDS[seed%len(KINDS)]
        self.w=r.choice(WIDTHS if seed%7==0 else WIDTHS[:14])
        self.n=r.randint(3,8)
        self.codes=r.sample(range(16),self.n)
        self.sel=[f"(s == 4'd{i})" for i in self.codes]
        self.src=list("abcdef")
        r.shuffle(self.src)
        a,b,c,d,e,f=self.src
        self.logic=[a,b,c,f'{a}&{b}',f'{a}|{b}',f'{a}^{b}',f'{a}&~{b}',f'{c}^{d}',f'~{a}',f'{b}&{c}',f'{a}|~{c}',f'~({a}&{c})']
        self.mask=r.getrandbits(self.w)
        self.pick=r.sample(range(len(self.logic)),self.n)
        self.tags=r.sample(range(1,2**min(9,self.w)),self.n)
        self.aff=[r.getrandbits(min(9,self.w)) for _ in self.tags]
        self.shifts=r.sample(range(self.w),min(self.w,self.n))
        self.op=r.randrange(4)
        self.neg=r.choice([True,False])
        self.inputs=r.sample(range(6),5)
        # Root identity excludes variant numbers. Split by generator family.
        self.split='validation' if self.kind in ('blend','mix') else 'train'
    def render(self,variant):
        w=self.w
        a,b,c,d,e,f=self.src
        sel=self.sel
        r=random.Random(variant+7919*self.seed)
        lines=[f'module top(input [{w-1}:0] a,b,c,d,e,f, input [3:0] s, output [{w-1}:0] y);']
        def wire(n,x,nw=w):
            lines.append(f'wire [{nw-1}:0] {n} = {x};')
            return n
        def select(es,xs,default="0",style=None):
            style=variant%4 if style is None else style
            if style==0:
                v=default
                for cond,x in zip(es,xs):v=mux(cond,x,v)
                return v
            if style==1:
                ys=[masked(cond,x,w) for cond,x in zip(es,xs)]
                if default!='0':ys.append(masked('~'+join('|',es),default,w))
                return join('|',ys)
            if style==2 and len(es)>1:
                mid=len(es)//2
                return mux(join('|',es[:mid]),select(es[:mid],xs[:mid],'0',1),select(es[mid:],xs[mid:],default,1))
            if style==3:
                order=list(range(len(es)));r.shuffle(order)
                return select([es[i] for i in order],[xs[i] for i in order],default,0)
            return select(es,xs,default,0)
        def arithmetic(values):
            # The add mode is the only one that needs positive B.
            opmode=(variant//2)%3
            flip=wire('flip','~'+sel[0] if variant%2 else join('|',sel[1:3]),1)
            add=wire('sum',f'{a}+{b}')
            sub=wire('diff',f'{a}-{b}')
            ext=wire('wide',cat(["1'b0",a])+' - '+cat(["1'b0",b]),w+1)
            if opmode==0:aux=[add,sub,f'{a} < {b}']
            elif opmode==1:
                bb=wire('operand',f'{b} ^ '+rep(flip,w))
                v=wire('combined',f"{{1'b0, {a}}} + {{1'b0, {bb}}} + flip",w+1)
                aux=[f'{v}[{w-1}:0]']*2+[wire('borrow',f'~{v}[{w}]',1)]
            else:aux=[add,f'{ext}[{w-1}:0]',f'{ext}[{w}]']
            return select(sel,aux+values[3:])
        def shifted():
            z=f'{a}[{w-1}]' if self.neg else "1'b0"
            amt=f"{b}[{(w-1).bit_length()-1}:0]"
            if variant%3==0:
                right=f'($signed({a}) >>> {amt})' if self.neg else f'({a} >> {amt})'
                # Materialize the signed expression to avoid unsigned promotion by the mux.
                return mux('s[0]',f'{a} << {amt}',wire('right',right))
            if variant%3==1:
                v=wire('rev',mux('s[0]',reverse(a,w),a))
                for i in range((w-1).bit_length()):
                    n=2**i
                    fill=rep(f"({z} & ~s[0])",n)
                    v=wire('v'+str(i),mux(f'{b}[{i}]',cat([fill,f'{v}[{w-1}:{n}]']),v))
                return mux('s[0]',reverse(v,w),v)
            left=a;right=a
            order=list(range((w-1).bit_length())); r.shuffle(order)
            for i in order:
                n=2**i
                right=wire('r'+str(i),mux(f'{b}[{i}]',cat([rep(z,n),f'{right}[{w-1}:{n}]']),right))
                left=wire('l'+str(i),mux(f'{b}[{i}]',cat([f'{left}[{w-1-n}:0]',f"{n}'b0"]),left))
            return mux('s[0]',left,right)
        def comparisons():
            z=min(9,w)
            terms=[]
            for t,mask in zip(self.tags,self.aff):
                if variant%3==0:cond=f"(({a}[{z-1}:0] & {z}'d{mask}) == {z}'d{t&mask})"
                else:
                    tests=[('' if t>>j&1 else '~')+f'{a}[{j}]' for j in range(z) if mask>>j&1]
                    if variant%3==2:r.shuffle(tests)
                    cond=join('&',tests,"1'b1")
                terms.append(cond)
            return terms
        def chain():
            distances=[1,2,4,8,3,5,6,12]
            stride=distances[variant%len(distances)]
            v=wire('par',f'{a} ^ {b}')
            wire('gen',f'{a} & {b}')
            lines.append(f"wire [{w-1}:0] carry; assign carry[0]=s[0];")
            for i in range(1,w):
                j=max(0,i-stride) if i%stride==0 else i-1
                g=f'carry[{j}]'
                for k in range(j,i):g=f'(gen[{k}] | (par[{k}] & {g}))'
                if i-j>1:
                    items=[f'gen[{i-1}]']+[f'(gen[{k}] & (&par[{i-1}:{k+1}]))' for k in range(j,i-1)]
                    items.append(f'(carry[{j}] & (&par[{i-1}:{j}]))')
                    g=join('|',items)
                lines.append(f'assign carry[{i}]={g};')
            return v+' ^ carry'
        vals=[self.logic[j] for j in self.pick]
        if self.kind=='arith':y=arithmetic(vals)
        elif self.kind=='logic':
            # independent masks on a collection of binary functions
            y=select(sel,vals,default=a)
        elif self.kind=='router':
            sources=[self.src[i%6] for i in self.pick]
            offsets=[self.shifts[i%len(self.shifts)] for i in self.pick]
            routes=[wire(f'p{i}',cat([f'{x}[{k-1}:0]',f'{x}[{w-1}:{k}]']) if k else x) for i,(x,k) in enumerate(zip(sources,offsets))]
            y=select(sel,routes,default=b)
        elif self.kind=='align':y=shifted()
        elif self.kind=='test':
            flags=comparisons()
            terms=[masked(cond,ex,w) for cond,ex in zip(flags,vals)]
            if variant>=3:r.shuffle(terms)
            y=join('|',terms)
        elif self.kind=='table':
            vals=[f"{w}'d{(t*self.mask)%(1<<w)}" for t in self.tags]
            if variant%2==0:y=select(sel,vals)
            else:
                bits=[join('|',[g for g,t in zip(sel,self.tags) if t*self.mask>>i&1]) for i in reversed(range(w))]
                y=cat(bits)
        elif self.kind=='priority':
            conds=[f'{a}[{i%w}]' for i in range(self.n)]
            if variant%4==0:y=select(conds,vals)
            else:
                es=[g+' & ~'+join('|',conds[i+1:]) for i,g in enumerate(conds)]
                y=select(es,vals)
        elif self.kind=='prefix':
            y=(f'{a}+{b}+s[0]' if variant==0 else chain())
        elif self.kind=='blend':
            u=wire('shifted',shifted())
            y=mux('s[3]',arithmetic(vals),u)
        elif self.kind=='mix':
            u=wire('logic',select(sel,vals))
            v=wire('compare',join('^',comparisons()),1)
            y=f'({u} ^ {rep(v,w)}) + {c}'
        else:raise ValueError(self.kind)
        return '\n'.join(lines+[f'assign y = {y};','endmodule',''])
    def family_id(self):
        return sha256(self.render(0).encode()).hexdigest()
