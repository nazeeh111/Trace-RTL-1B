"""Offline tool-using coding baseline. Model text is data, never shell or EDA code."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,re,subprocess,tempfile
ROOT=Path(__file__).resolve().parents[1]
for p in ('choice','agent','engine','recover'):sys.path.append(str(ROOT/p))
from graph import Graph
from compiler import Compiler
from datapath import Datapath,Plan
from radix import lower
from study import abc
from unify import Arena
from extract import flow,realize

PASSES={'skip':'','balance':'balance','factor':'refactor -z','rewrite':'rewrite -z',
        'resub':'resub -K 10 -N 2','dc2':'dc2','fraig':'ifraig','syn2':'&get -n; &syn2; &put',
        'dch':'dch -f; if -K 4 -a; strash','rewriteall':'drwsat'}
ARCH=('share','prefix','planes','merge','edit')
LETTERS='abcde'
GRAMMAR=r'''root ::= arch " " cmd (" " cmd){0,4}
arch ::= "share" | "prefix" | "planes" | "merge" | "edit " term
cmd ::= "skip" | "balance" | "rewrite" | "factor" | "resub" | "dc2" | "syn2" | "dch" | "fraig" | "rewriteall"
term ::= ("~"? [a-e]) | "(" term [|&^] term ")" | "(" term "?" term ":" term ")"
'''

def describe(module):
    counts=Counter()
    for c in module['cells'].values():
        symbol=c['type'].removeprefix('$')
        counts[symbol]+=len(c['connections']['Y'])
    io=[sum(len(p['bits']) for p in module['ports'].values() if p['direction']==d) for d in ['input','output']]
    return f'{io[0]} input bits, {io[1]} output bits. Operator bits '+', '.join(f'{k} {v}' for k,v in counts.most_common(10))

def motif(g):
    groups=defaultdict(list)
    for j in range(g.n+1,len(g.gates)):
        for depth in (2,3):
            leaves=[]
            def visit(x,d):
                k=x>>1
                if k<=g.n or not d:
                    if k not in leaves:leaves.append(k)
                    if len(leaves)>len(LETTERS):raise OverflowError
                    e=LETTERS[leaves.index(k)]
                else:
                    a,b=g.gates[k]
                    e=f'({visit(a,d-1)}&{visit(b,d-1)})'
                return ('~' if x&1 else '')+e
            try:s=visit(2*j,depth)
            except OverflowError:continue
            if s.count('&')>=2:groups[s].append((j,tuple(leaves)))
    if not groups:return None,[]
    key=max(groups,key=lambda s:(len(set(groups[s]))*s.count('&'),len(s),s))
    return key,sorted(set(groups[key]))

def parse(text):
    if not 1<=len(text)<=112:raise ValueError('expression length')
    cursor=iter(text)
    def term():
        q=next(cursor)
        if q in LETTERS:return q
        if q=='~':return (q,term())
        if q!='(':raise ValueError('opening bracket')
        a=term()
        op=next(cursor)
        if op not in '&|^?':raise ValueError('operator')
        b=term()
        if op=='?':
            if next(cursor)!=':':raise ValueError('ternary')
            b=term(),b
        if next(cursor)!=')':raise ValueError('closing bracket')
        return (op,a,*b) if op=='?' else (op,a,b)
    try:r=term()
    except StopIteration:raise ValueError('truncated expression') from None
    if next(cursor,None) is not None:raise ValueError('unused tokens')
    return r

def compile_expr(tree,g,wires):
    if isinstance(tree,str):
        i=LETTERS.index(tree)
        if i>=len(wires):raise ValueError('unbound variable')
        return wires[i]
    op,*children=tree
    vals=[compile_expr(t,g,wires) for t in children]
    return {'~':lambda x:x^1,'&':g.AND,'|':g.OR,'^':g.XOR,'?':g.MUX}[op](*vals)

def edit(g,trial):
    original,rows=motif(g)
    if not original:raise ValueError('no matching motif')
    tree=parse(trial)
    n=len(rows[0][1])
    t=Graph(n)
    args=list(range(2,2*n+1,2))
    a=compile_expr(parse(original),t,args)
    b=compile_expr(tree,t,args)
    _,variables,(x,y)=t.tables([a,b])
    if x!=y:
        i=((x^y)&-(x^y)).bit_length()-1
        values={v//2-1:i>>j&1 for j,(v,col) in enumerate(variables)}
        raise ValueError('counterexample '+','.join(f'{LETTERS[k]}={values.get(k,0)}' for k in range(n))+f' wanted {x>>i&1}')
    replace=dict(rows)
    h=Graph(g.n)
    m=[2*k for k in range(h.n+1)]
    def lit(v):return m[v>>1]^(v&1)
    for j,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        if j in replace:
            m.append(compile_expr(tree,h,[m[k] for k in replace[j]]))
        else:m.append(h.AND(lit(a),lit(b)))
    h.out=list(map(lit,g.out))
    return h.prune()

def merge(module):
    # Use the same SAT choice-extraction tools as the learned system.
    from mix import build
    pool,_,_=build(module,None,None,None,beam=12,limit=18)
    try:
        table=flow(pool,'typed')
        g,bad=realize(pool,table)
        if bad:raise ValueError('cyclic combination')
        return g
    finally:pool.close()

def execute(module,program):
    parts=program.strip().split()
    if not parts or parts[0] not in ARCH:raise ValueError('unknown architecture')
    action=parts.pop(0)
    expression=parts.pop(0) if action=='edit' and parts else ''
    if not 1<=len(parts)<=5 or any(s not in PASSES for s in parts):raise ValueError('unknown pass')
    if action=='prefix':
        g=Datapath(module,Plan(stride=2,mode=2)).run()
    elif action=='merge':g=merge(module)
    else:
        g=Compiler(module,1).run()
        if action=='planes':g=lower(g,1)[0]
        if action=='edit':g=edit(g,expression)
    if not 1<=g.score()[0]<=30000:raise ValueError('graph size')
    recipe='; '.join(PASSES[s] for s in parts if s!='skip')
    if recipe:
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            (d/'raw.aig').write_bytes(g.binary())
            proc=subprocess.run(['yosys-abc','-c',f'read_aiger raw.aig; {recipe}; strash; write_aiger -s final.aig'],
                                timeout=60,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            if proc.returncode or not (d/'final.aig').is_file():raise ValueError('ABC error')
            g=Graph.load((d/'final.aig').read_bytes(),g.n,len(g.out))
    return g

def emit(module,top,program):
    return execute(module,program).verilog(top,module['ports']).encode()
