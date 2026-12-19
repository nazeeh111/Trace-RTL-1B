"""Bitwise prefix action generation. Operand widths count arithmetic bits."""
from pathlib import Path
import os,sys,json,time,math,tempfile,re,hashlib,random,itertools,resource
from concurrent.futures import ThreadPoolExecutor
from flow import setup,run,measure

def rng_plan(n,r):
    # Prefix stride at each output. Reuse a larger carry prefix as an anchor
    # every few bits, leaving intermediate carries ripple or local lookahead.
    block=r.choice([2,3,4,5,6,8,12,16])
    offset=r.randrange(block)
    keep=r.choice([0.,.4,.65,.8,1.])
    p=[0]
    for i in range(1,n):
        if (i-offset)%block==0 and r.random()<keep:
            d=block
        elif r.random() < .86:
            d=1
        else:
            d=r.choice([2,3,4,8])
        p.append(min(i,d))
    return p

def plan(n,kind):
    p=[0]
    for i in range(1,n):
        if kind=='bk':d=(i+1)&-(i+1)
        elif kind=='ks':d=1<<(i.bit_length()-1)
        elif kind.startswith('skip'):
            b=int(kind[4:]);d=b if (i+1)%b==0 else 1
        elif kind=='ripple':d=1
        else:raise ValueError(kind)
        p.append(min(i,d))
    return p

def construct(n,op,p=None):
    assert op in ['add','sub','addsub','cin']
    extra={'add':'','sub':'','addsub':', input sub','cin':', input cin'}[op]
    lines=[f'module top(input [{n-1}:0] a,b{extra}, output [{n-1}:0] y);']
    if p==None:
        lines.append('assign y = '+dict(add='a+b',sub='a-b',addsub='sub ? a-b : a+b',cin='a+b+cin')[op]+';')
        return '\n'.join(lines+['endmodule',''])
    inv={'add':'b','sub':'~b','addsub':'b ^ {'+str(n)+'{sub}}','cin':'b'}[op]
    c0={'add':"1'b0",'sub':"1'b1",'addsub':'sub','cin':'cin'}[op]
    lines.extend([f'wire [{n-1}:0] t = {inv};',f'wire [{n-1}:0] z = a ^ t;',f'wire [{n-1}:0] g = a & t;',f'wire [{n-1}:0] c;',f'assign c[0] = {c0};'])
    memo={}
    def block(lo,hi):
        assert lo<=hi
        if lo==hi:return f'g[{lo}]',f'z[{lo}]'
        if (lo,hi) not in memo:
            mid=(lo+hi)//2
            gl,pl=block(lo,mid)
            gh,ph=block(mid+1,hi)
            gn=f'g_{lo}_{hi}';pn=f'p_{lo}_{hi}'
            lines.extend([f'wire {gn} = {gh} | ({ph} & {gl});',f'wire {pn} = {ph} & {pl};'])
            memo[lo,hi]=(gn,pn)
        return memo[lo,hi]
    for i in range(n-1):
        d=p[i] or 1
        lo=i+1-d
        gh,ph=block(lo,i)
        lines.append(f'assign c[{i+1}] = {gh} | ({ph} & c[{lo}]);')
    lines.append('assign y = z ^ c;')
    return '\n'.join(lines+['endmodule',''])

def evaluate(job):
    n,op,k,p=job
    rec=dict(n=n,op=op,k=k,p=p)
    t=time.monotonic()
    with tempfile.TemporaryDirectory(dir='.') as td:
        d=Path(td)
        for fname in ['cells.lib','macro.lef','tech.lef']:os.link(ROOT/fname,d/fname)
        src=construct(n,op,p)
        rec['sha']=hashlib.sha256(src.encode()).hexdigest()
        (d/'gold.v').write_text(construct(n,op))
        (d/'gate.v').write_text(src)
        try:
            if p is not None:
                f=run(d,'sat',['yosys','-s','proof.ys'],'''read_verilog gold.v
rename top gold
read_verilog gate.v
rename top gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0 -show-inputs -show-outputs
''')
                if 'SAT proof finished - no model found: SUCCESS!' not in f:
                    raise ValueError('unverified')
                rec['sat']=True
            try:
                result=measure(d,'gate')
            except ValueError:
                s=(d/'gate.log').read_text()
                tlog=(d/'gatesta.log').read_text()
                if 'Warning' in tlog or 'Error' in tlog or 'slack (VIOLATED)' not in tlog: raise
                result=dict(area=float(re.findall(r"Chip area for module .*?: ([\d.]+)",s)[-1]),
                    slack_ns=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',tlog)[-1]))
                if result['slack_ns']>=0:raise
            rec.update(result)
        except Exception as e:rec['error']=str(e)
    rec['sec']=time.monotonic()-t
    print(n,op,k,rec.get('area'),rec.get('slack_ns'),rec.get('error'),round(rec['sec'],2),flush=True)
    return rec

def batch(jobs,name):
    global ROOT
    with tempfile.TemporaryDirectory(dir='.') as t:
        ROOT=Path(t)/'lib'
        setup(ROOT)
        r0=resource.getrusage(resource.RUSAGE_CHILDREN)
        start=time.monotonic()
        path=Path(name+'.jsonl')
        rows=[json.loads(r) for r in path.read_text().splitlines()] if path.exists() else []
        done={r['sha'] for r in rows}
        todo=[]
        for j in jobs:
            sha=hashlib.sha256(construct(j[0],j[1],j[3]).encode()).hexdigest()
            if sha not in done:
                done.add(sha);todo.append(j)
        with ThreadPoolExecutor(2) as pool, path.open('a') as out:
            for r in pool.map(evaluate,todo):
                print(json.dumps(r),file=out,flush=True)
                rows.append(r)
        r=resource.getrusage(resource.RUSAGE_CHILDREN)
        with Path(name+'-cost.jsonl').open('a') as f:
            print(json.dumps(dict(wall=time.monotonic()-start,cpu=r.ru_utime+r.ru_stime-r0.ru_utime-r0.ru_stime,peak_kib=r.ru_maxrss,unique=len(todo))),file=f)
        return rows
TRAIN=[12,20,28,36,44,52,60,68,76]
def labels():
    jobs=[]
    rng=random.Random(31415)
    for k in ['ripple','skip2','skip4','skip8','bk','ks']+list(range(12)):
        for n in TRAIN:
            p=plan(n,k) if isinstance(k,str) else rng_plan(n,rng)
            jobs.append((n,'add',k,p))
    return jobs
if __name__=='__main__':batch(labels(),'train')
