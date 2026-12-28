"""Recover timing and area labels for every endpoint of a conditional word.

Use the immutable isolated ABC/Yosys/OpenSTA measurement. Retain its
mapped circuits only in the temporary directory. Replay STA to annotate
the worst path of each pin, and divide every mapped cell equally among
the different word outputs that use it. These allocations are additive,
not the area that would be saved by deleting an output.
"""
from experiments import (Path,raw,sha,require,Counter,code as source,stamp)
from map_cost import mapping,tempfile,re,subprocess,areas
from itertools import accumulate
import math


def code():return sha(Path(__file__).read_bytes()+(stamp()+source()).encode())


def attribution(blif,g,total,table):
    lines=blif.replace('\\\n',' ').splitlines()
    n=len(g.out)
    definitions={}
    for line in lines:
        if not line.startswith('.gate '):continue
        _,kind,*parts=line.split()
        signals=[s.split('=')[1] for s in parts]
        key=signals.pop()
        require(key not in definitions and kind in table,'cell')
        definitions[key]=kind,signals
    uses=Counter()
    inputs={'i_'+str(i) for i in range(g.n)}
    for i in range(n):
        todo=['o_'+str(i)]
        mark=1<<i
        while todo:
            k=todo.pop()
            if k in inputs or uses[k]&mark:continue
            require(k in definitions,'missing source')
            uses[k]|=mark
            todo.extend(definitions[k][1])
    require(len(uses)==len(definitions),'dead logic')
    items=[[] for _ in range(n)]
    for name,mask in sorted(uses.items()):
        v=table[definitions[name][0]]/mask.bit_count()
        while mask:
            bit=mask&-mask
            items[bit.bit_length()-1].append(v)
            mask^=bit
    values=list(map(math.fsum,items))
    require(abs(math.fsum(values)-total)<1e-5,'area conservation')
    return [round(s,7) for s in values]


def labels(root,pool):
    graphs=list(pool.values())
    scores=mapping(root,graphs)
    res=subprocess.run(['sta','-no_init','-exit','timing.tcl'],cwd=root,timeout=180,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    require(not res.returncode and all(t not in res.stdout for t in ('Error:','Warning:')),'STA replay')
    times={}
    for a,b,c in re.findall(r'i_(\d+) \(input\)\s+o_(\d+) \(output\)\s+(-?[\d.]+)',res.stdout):
        require(int(b) not in times,'duplicate pin')
        times[int(b)]=int(a),float(c)
    result={}
    table=areas()
    x=y=0
    for j,(key,g,(total,slack,digest)) in enumerate(zip(pool,graphs,scores,strict=True)):
        require(sha(g.binary())==key,'measurement identity')
        charges=attribution((root/f'block{j}.blif').read_text(),g,total,table)
        pins,margin=map(list,zip(*(times[i+y] for i in range(len(g.out))),strict=True))
        require(all(x<=s<x+g.n for s in pins) and min(margin)==slack,'STA discrepancy')
        result[key]=dict(area=total,slack=slack,net=digest,pins=[s-x for s in pins],
                         margin=margin,charges=charges)
        x+=g.n
        y+=len(g.out)
    require(len(times)==y,'missing pin')
    return result


def measure(pool):
    try:
        with tempfile.TemporaryDirectory(prefix='endpoint-') as tmp:
            return labels(Path(tmp),pool)
    except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as e:
        if len(pool)==1:return {next(iter(pool)):dict(error=type(e).__name__)}
        first,rest={},{}
        for i,k in enumerate(pool):(first if i<len(pool)//2 else rest)[k]=pool[k]
        return {**measure(first),**measure(rest)}
