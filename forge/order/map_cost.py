"""Isolated remapping of small functions, never a silicon measurement.

Each AIG gets a fresh ABC network and its own equivalence check. A
structural wrapper of disjoint instances reduces Yosys and OpenSTA startup.
The library, inputs, load and max-delay constraint match the local labels.
"""
from pathlib import Path
import json,sys,os,subprocess,tempfile,hashlib,time,re
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
for sub in ('pairs','engine','agent','recover','phase','credit'):
    sys.path.append(str(ROOT/sub))
sys.path.append(str(ROOT))
sys.path.append(str(ROOT.parent))
from localcost import FLOW,STA
from collect import LIB_HASH,areas
from graph import Graph
from audit import cpu,digest
from cofactors import axes

def stamp():
    return digest(Path(__file__).read_bytes()+FLOW.encode()+STA.encode()+LIB_HASH.encode())

def validate(g,expected):
    """An independent evaluator on every assignment of the original pins."""
    if not g.out or not 2<=g.n<=14:raise ValueError('interface')
    m,cols=axes(g.n)
    state=[0,*cols]
    def read(x):return state[x//2]^(m if x&1 else 0)
    for a,b in g.gates[g.n+1:]:state.append(read(a)&read(b))
    if tuple(map(read,g.out))!=tuple(expected):raise ArithmeticError('incorrect truth table')
    if len(set(expected))!=len(expected) or set(expected)&{0,m,*cols}:raise ValueError('redundant outputs')
    return g

def mapping(d,graphs):
    if digest(Path(os.environ['LIB']).read_bytes())!=LIB_HASH:raise ArithmeticError('technology')
    (d/'cells.lib').symlink_to(Path(os.environ['LIB']).resolve())
    def run(cmd):
        p=subprocess.run(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
        s=p.stdout.decode(errors='replace')
        if p.returncode or 'Error:' in s:raise ValueError('tool failure '+s[-280:])
        return s
    module=[]
    script=['read_lib -w cells.lib;']
    for i,g in enumerate(graphs):
        label='block'+str(i)
        module.append(label)
        (d/(label+'.aig')).write_bytes(g.binary())
        script.append(FLOW.split('; ',1)[1].replace('raw.aig',label+'.aig').replace(
               'mapped.v',label+'.v').replace('net.blif',label+'.blif')+';')
    report=run(['yosys-abc','-c',' '.join(script)])
    if report.count('Networks are equivalent')!=len(graphs) or 'NOT EQUIVALENT' in report.upper():
        raise ArithmeticError('CEC failure '+report[-380:])
    table=areas()
    totals=[];ordered=[];code=[];instances=[]
    owners={'i':[],'o':[]}
    for i,(name,g) in enumerate(zip(module,graphs,strict=True)):
        blif=(d/(name+'.blif')).read_text().replace('\\\n',' ')
        names=re.findall(r'(?m)^\.gate\s+(\w+)',blif)
        if not names or re.search(r'(?m)^\.names\b',blif):raise ValueError('incomplete mapping '+blif[-200:])
        totals.append(round(sum(table[k] for k in names),6))
        ordered.append(digest(('\n'.join(s for s in blif.splitlines() if s.startswith('.gate '))).encode()))
        text=(d/(name+'.v')).read_text()
        if not re.search(r'\bmodule\s+'+name+r'\s*\(',text):raise ValueError('netlist name '+text[:160])
        code.append(text)
        ports=[]
        for tag,n in [('i',g.n),('o',len(g.out))]:
            for k in range(n):
                ports.append(f'.{tag}_{k}({tag}_{len(owners[tag])})')
                owners[tag].append(i)
        instances.append(name+' u'+str(i)+' ('+', '.join(ports)+');')
    signals={k:', '.join(k+'_'+str(j) for j in range(len(v))) for k,v in owners.items()}
    code.extend(['module raw ('+signals['i']+', '+signals['o']+');','input '+signals['i']+';',
                 'output '+signals['o']+';',*instances,'endmodule'])
    (d/'mapped.v').write_text('\n'.join(code)+'\n')
    res=run(['yosys','-Q','-T','-p',
             'read_liberty -lib -ignore_miss_func cells.lib; read_verilog mapped.v; hierarchy -check -top raw; '
             'flatten; check -assert; stat -liberty cells.lib'])
    area=float(re.findall(r'Chip area for module .*?: ([\d.]+)',res)[-1])
    if abs(area-sum(totals))>.002 or 'Area for cell type' in res:raise ArithmeticError('area cross-check')
    (d/'timing.tcl').write_text(STA.format(size=len(owners['o'])))
    r=run(['sta','-no_init','-exit','timing.tcl'])
    if 'Warning:' in r:raise ValueError('timing warning '+r[:300])
    seen=set();slack=[None]*len(graphs)
    for a,b,c in re.findall(r'i_(\d+) \(input\)\s+o_(\d+) \(output\)\s+(-?[\d.]+)',r):
        t=int(b);k=owners['o'][t];v=float(c)
        if t in seen or owners['i'][int(a)]!=k or not -100<v<=2:raise ArithmeticError('unexpected endpoint')
        seen.add(t)
        slack[k]=v if slack[k] is None else min(slack[k],v)
    if len(seen)!=len(owners['o']):raise ArithmeticError('missing checks '+r[:300])
    return list(zip(totals,slack,ordered,strict=True))

def measured(graphs):
    with tempfile.TemporaryDirectory() as t:return mapping(Path(t),graphs)

if __name__=='__main__':
    examples=[]
    for n in (4,8,10):
        g=Graph(n)
        a,b,c,d=[i*2 for i in range(1,5)]
        g.out=[g.AND(a,b),g.XOR(b,c),g.MUX(d,c,a)]
        m,(w,x,y,z,*_)=axes(n)
        examples.append(validate(g,[w&x,x^y,(z&w)|(~z&y)]))
    direct=measured(examples)
    reverse=measured(examples[::-1])[::-1]
    if [a[:2] for a in direct]!=[a[:2] for a in reverse]:raise ArithmeticError('batch dependence')
    print('ABC, CEC, Yosys and STA',direct)
