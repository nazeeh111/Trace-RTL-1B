"""Original combinational CPU training problems under the repository MIT license.

Register complete parent RTL and its family before any synthesis. Families
have disjoint implementation templates. This module has no external inputs.
"""
import hashlib
from pathlib import Path
import argparse
import random
import json


TRAIN=('condition','decode','rotate','bypass','saturate','field','leading','lanes')
SELECT=('byte','order')
TRANSFER=('pack','carry')
WIDTHS=(8,12,16,20,24,28,32,32,32,36,40,48,64)


def sha(data):return hashlib.sha256(data).hexdigest()


def cat(parts):return '{'+', '.join(parts)+'}'


def repeat(n,x):return '{'+str(n)+'{'+x+'}}'


def word(n,x):return f"{n}'h{x%(1<<n):x}"


def render(kind,number):
    rng=random.Random(f'core-logic-3761/{kind}/{number}')
    w=rng.choice(WIDTHS)
    if kind in ('byte','lanes','pack'):w=rng.choice((16,24,32,40,48,64))
    names=list('abcd')
    rng.shuffle(names)
    a,b,c,d=names
    codes=rng.sample(range(256),36)
    mask=word(w,rng.getrandbits(w))
    rows=[f'module top(input [{w-1}:0] a,b,c,d, input [7:0] op, input [3:0] mode, output [{w+2}:0] y);']
    def wire(n,expr):
        k='v'+str(len(rows))
        rows.append('wire '+(f'[{n-1}:0] ' if n>1 else '')+k+' = '+expr+';')
        return k
    def choose(xs,default):
        z=default
        for i,x in reversed(list(enumerate(xs))):
            z=f"((op == 8'd{codes[i]}) ? ({x}) : {z})"
        return z
    def select(pairs,default):
        z=default
        for predicate,value in reversed(list(pairs)):
            z=f'(({predicate}) ? ({value}) : {z})'
        return z
    def bit(x,j):return f'{x}[{j}]'
    def low(x,n):return f'{x}[{n-1}:0]'
    def high(x,n):return f'{x}[{w-1}:{w-n}]'
    def sign(x):return bit(x,w-1)
    def inv(x):return '(~'+x+')'
    if kind=='condition':
        # Both arithmetic flags and signed comparisons can use carry logic.
        sub=wire(1,f'op[{rng.randrange(8)}] ^ mode[1]')
        rhs=wire(w,f'{b} ^ {repeat(w,sub)}')
        add=wire(w+1,f"{{1'b0,{a}}} + {{1'b0,{rhs}}} + {sub}")
        less=wire(1,f'({a} < {b})')
        signless=wire(1,f'({sign(a)} != {sign(b)}) ? {sign(a)} : {less}')
        flags=[bit(add,w),less,signless,wire(1,f'{a} == {b}'),wire(1,f'{a} > {b}')]
        test=wire(1,choose(rng.sample(flags,4),'mode[3]'))
        values=[low(add,w),f'{a} ^ {b}',f'{a} & {c}',f'{less} ? {a} : {b}',
                f'{signless} ? {b} : {a}',f'{test} ? {c} : {d}',f'{mask} | {a}']
        out=choose(rng.sample(values,rng.randint(4,len(values))),low(add,w))
        extra=rng.sample(flags,3)
    elif kind=='decode':
        fields=[f"((op & {word(8,m)}) == {word(8,m&k)})" for k,m in
                zip(codes,[rng.choice((255,251,247,223,240,252,127)) for _ in codes])]
        signals=[wire(1,x) for x in fields[:rng.randint(12,33)]]
        groups=[rng.sample(signals,rng.randint(2,7)) for _ in range(rng.randint(4,10))]
        grants=[wire(1,' | '.join(g)) for g in groups]
        result=[]
        for j in range(w):
            choices=rng.sample(grants,2)+rng.sample(signals,2)
            result.append(f'(({choices[0]} & mode[{j%4}]) | {choices[1]} | ({choices[2]} & ~{choices[3]}))')
        out=cat(result)
        extra=rng.sample(grants,3)
    elif kind=='rotate':
        k=(w-1).bit_length()
        amount=wire(k,low('op',k))
        buf=wire(2*w,cat([a,a if rng.randrange(2) else b]))
        right=wire(w,f'{buf} >> {amount}')
        left=wire(2*w,f'{buf} << {amount}')
        fill=wire(2*w,cat([repeat(w,f'{sign(a)} & mode[0]'),a]))
        out=choose([right,f'{left}[{2*w-1}:{w}]',f'{a} << {amount}',f'{fill} >> {amount}'],right)
        extra=[f'|{low(left,w)}',sign(right),f'{amount} == 0']
    elif kind=='bypass':
        tag_width=rng.randint(3,7)
        tag=wire(tag_width,low('op',tag_width))
        def guard(i,x):
            k=wire(tag_width,choose([high(x,tag_width)],low(x,tag_width)))
            return wire(1,f'(mode[{i}] & ({k} == {tag}) & (|{k}))')
        ready=[guard(i,x) for i,x in enumerate(names)]
        priority=rng.sample(range(4),4)
        out=select([(ready[i],names[i]) for i in priority],f'{a} ^ {mask}')
        extra=[' | '.join(ready),ready[priority[0]],f'{ready[1]} & {ready[3]}']
    elif kind=='saturate':
        sub=wire(1,f'mode[{rng.randrange(4)}]')
        twos=wire(w,f'{b} ^ {repeat(w,sub)}')
        s=wire(w+1,f"{{1'b0,{a}}} + {{1'b0,{twos}}} + {sub}")
        ov=wire(1,f'({sign(a)} == {sign(twos)}) & ({sign(a)} != {bit(s,w-1)})')
        clamp=wire(w,f'{sign(a)} ? {word(w,1<<(w-1))} : {word(w,(1<<(w-1))-1)}')
        sat=wire(w,f'{ov} ? {clamp} : {low(s,w)}')
        under=wire(1,f'{bit(s,w)} ^ {sub}')
        unsigned=wire(w,f'{under} ? {repeat(w,inv(sub))} : {low(s,w)}')
        out=choose([sat,unsigned,f'{low(s,w)} & {mask}'],f'mode[3] ? {sat} : {unsigned}')
        extra=[ov,under,f'~(|{low(s,w)})']
    elif kind=='field':
        k=(w-1).bit_length()
        base=wire(k,low('op',k))
        width=wire(k,low(b,k))
        bits=wire(w,f'~({word(w,-1)} << {width})')
        field=wire(w,f'{bits} << {base}')
        ext=wire(w,f'({a} >> {base}) & {bits}')
        put=wire(w,f'({a} & ~{field}) | (({c} << {base}) & {field})')
        out=choose([ext,put,f'{c} ^ {field}',f'{d} | {mask}'],f'mode[1] ? {ext} : {put}')
        extra=[f'|{field}',f'|{ext}',f'({base} < {width})']
    elif kind=='leading':
        k=w.bit_length()
        v=wire(w,f'({a} ^ {mask}) & ({b} | {repeat(w,"mode[1]")})')
        order=list(range(w))
        if rng.randrange(2):order.reverse()
        idx=wire(k,select([(bit(v,j),word(k,i)) for i,j in enumerate(order)],word(k,w)))
        one=wire(w,f'{word(w,1)} << {idx}')
        out=choose([one,f'{v} >> {idx}',f'{c} & ~{one}'],f'{v} << {idx}')
        extra=[f'|{v}',f'|({v} & {one})',f'{idx} == 0']
    elif kind=='lanes':
        fields=[]
        comps=[]
        for i in range(w//8):
            x,y=rng.sample(names,2)
            aa=f'{x}[{8*i+7}:{8*i}]'
            bb=f'{y}[{8*i+7}:{8*i}]'
            cmp=wire(1,f'{aa} {rng.choice(["<",">","<=",">="])} {bb}')
            comps.append(cmp)
            fields.append(f'mode[{i%4}] ? ({cmp} ? {aa} : {bb}) : ({aa} + {bb})')
        out=cat(reversed(fields))
        extra=[' & '.join(comps),' ^ '.join(comps),' | '.join(comps)]
    elif kind=='byte':
        options=[]
        for x in (a,b,c):
            vals=[f'{x}[{8*i+7}:{8*i}]' for i in range(w//8)]
            rng.shuffle(vals)
            options.append(cat(vals))
        out=choose(options,f'{a} ^ {mask}')
        extra=[sign(k) for k in names[:3]]
    elif kind=='order':
        u=wire(1,f'{a} < {b}')
        v=wire(1,f'{c} < {d}')
        s=wire(w,f'{u} ? {a} : {b}')
        t=wire(w,f'{v} ? {c} : {d}')
        flag=wire(1,f'({s} < {t}) ^ op[{rng.randrange(8)}]')
        out=f'{flag} ? {s} : {t}'
        extra=[u,v,flag]
    elif kind=='pack':
        indices=rng.sample(range(w),w//2)
        z=wire(w//2,cat([bit(a,i) for i in indices]))
        v=wire(w//2,cat([bit(b,i) for i in reversed(indices)]))
        out=f'({cat([z,v])} & {mask}) | (({cat([v,z])} ^ {c}) & ~{mask})'
        extra=[f'|{z}',f'|{v}',f'{v} == {z}']
    elif kind=='carry':
        pair=wire(w+1,f"{{1'b0,{a}}} + {{1'b0,{b}}}")
        bias=wire(w+1,f"{{1'b0,{c}}} + {{1'b0,{d}}}")
        r=wire(w+2,f"{{1'b0,{pair}}} + {{1'b0,{bias}}} + mode[{rng.randrange(4)}]")
        out=choose([low(pair,w),low(bias,w),f'{low(r,w)} ^ {mask}'],low(r,w))
        extra=[bit(r,w+1),bit(r,w),f'|{low(r,w)}']
    else:raise ValueError(kind)
    q=wire(w,out)
    rows.extend(['assign y = '+cat([f'({x})' for x in extra]+[q])+';','endmodule',''])
    return '\n'.join(rows).encode()


def roster(count):
    entries=[]
    seen=set()
    for fold,kinds in [('train',TRAIN),('selection',SELECT),('unseen',TRANSFER)]:
        for i in range(count if fold=='train' else max(1,count//4)):
            for kind in kinds:
                source=render(kind,i)
                root=sha(source)
                if root in seen:continue
                seen.add(root)
                entries.append(dict(index=len(entries),source=root,kind=kind,number=i,fold=fold))
    return dict(license='MIT',program=sha(Path(__file__).read_bytes()),count=count,entries=entries)


def verify(path):
    record=json.loads(path.read_bytes())
    if record!=roster(record['count']):raise ValueError('parent registry mismatch')
    return record['entries']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=128)
    a=p.parse_args()
    records=roster(a.count)
    with a.output.open('x') as f:json.dump(records,f,indent=2,sort_keys=True)
    print(len(records['entries']),sha(a.output.read_bytes()))
