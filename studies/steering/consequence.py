"""Produce paired physical labels from interventions on synthetic circuits.

All arms have identical technology, pin contract, floorplan and effort.
Each route is isolated. Prune the scratch area after recording the evidence.
A training label does not authorize replacement of any user input.
"""
from intervene import (Path,read,restore,parser,settings,FORGE,verify,emit,sha,raw,
                       cpu,time,open_db,check,fetch,dump)
from feedback import database
from audit import setup,write,aig,compare,implement,source_sat
from physical import route,FILES
import sqlite3
import subprocess
import tempfile
import math
import json
import re
import ctypes
import os
import zlib


def version():
    files=[Path(__file__),FORGE/'audit.py',FORGE/'physical.py',FORGE/'minimal.tcl',
           FORGE/'margin.tcl',FORGE.parent/'flow.py',FORGE.parent/'parity/route.tcl']
    return sha(b''.join(f.read_bytes() for f in files))


def flowstamp(platform):
    check(all(sha((platform/f).read_bytes())==v for f,v in FILES.items()),'routing tools')
    return dict(recipe=version(),platform=FILES,
       yosys=subprocess.check_output(['yosys','-V'],text=True).strip(),
       openroad=subprocess.check_output(['openroad','-version'],text=True).strip(),
       library=sha(Path(os.environ['LIB']).read_bytes()))


def ports(t):
    return {k:dict(direction='output' if k=='y' else 'input',bits=list(range(width)))
            for k,width in [('x',t.inputs),('s',t.selectors),('y',t.width)]}


def expression(t):
    """Generate an independent complete specification in canonical row order."""
    def wire(v):
        if v<2:return "1'b"+str(v)
        return ('~' if v&1 else '')+'x['+str((v>>1)-1)+']'
    def decl(direction,k,n):
        return direction+(' ['+str(n-1)+':0]' if n>1 else '')+' '+k
    hdr=', '.join(decl(p['direction'],key,len(p['bits'])) for key,p in ports(t).items())
    body=['module top('+hdr+');']
    values=[]
    for r,row in enumerate(t.data.tolist()):
        name='v'+str(r)
        line='{'+','.join(wire(i) for i in row[::-1])+'}'
        if t.inputs==1:line=line.replace('x[0]','x')
        body.append(decl('wire',name,t.width)+' = '+line+';')
        values.append(name)
    for j in range(t.selectors):
        bit='s' if t.selectors==1 else 's['+str(j)+']'
        values=['('+bit+' ? '+hi+' : '+lo+')' for lo,hi in zip(values[::2],values[1::2],strict=True)]
    return ('\n'.join([*body,'assign y = '+values[0]+';','endmodule',''])).encode()


def floorplan(t):
    # Determine the floorplan before looking at either candidate.
    bound=max(125,t.width*(2**t.selectors)*.85)
    return max(48,math.ceil((6+math.sqrt(bound/.28))/8)*8)


def logmetrics(d):
    if not (d/'route.log').is_file():return {}
    s=(d/'route.log').read_text(errors='replace')
    metrics={}
    for key,rule in [('wire_um',r'Total wire length\s*=\s*([\d.]+)'),
                     ('vias',r'Total number of vias\s*=\s*(\d+)'),
                     ('hpwl',r'HPWL\s*[:=]\s*([\d.]+)')]:
        found=re.findall(rule,s,re.I)
        if found:metrics[key]=float(found[-1])
    return metrics


def one(t,plan,expected,platform,detail):
    start=cpu()
    begin=time.monotonic()
    g=verify(t,emit(t,plan))
    check(sha(g.binary())==expected,'different rollout')
    rtl=g.verilog('top',ports(t)).encode()
    spec=expression(t)
    r=dict(graph=expected,side=floorplan(t),candidate=sha(rtl),source=t.digest(),
           spec=sha(spec),detailed=detail,top='top',proof='abc',verified=False)
    with tempfile.TemporaryDirectory(prefix='consequence-') as dst:
        root=Path(dst)
        d=root/'source'
        setup(d)
        (d/'spec.v').write_bytes(spec)
        (d/'candidate.v').write_bytes(rtl)
        try:
            source_sat(d,'top')
            aig(d,'spec','top')
            aig(d,'candidate','top')
            compare(d,'candidate')
            m=implement(d,'candidate','top')
            r.update(verified=True,result_impl=m,
                evidence={s:sha((d/(s+'.log')).read_bytes()) for s in ['binary','candidatecec','candidate_mappedcec']})
            write(d/'audit.json',r)
            if detail:
                q=root/'physical'
                layout=route(d,q,platform,side=r['side'],repair=True,targeted='guarded')
                if layout.get('error'):
                    layout['error']=layout['error'].replace(str(root),'<tmp>')[:100]
                r.update(layout=layout,probes=logmetrics(q))
        except (ValueError,ArithmeticError,subprocess.TimeoutExpired) as exc:
            r.update(verified=False,error=type(exc).__name__+' '+str(exc).replace(str(root),'<tmp>')[:90])
    r.update(cpu=round(cpu()-start,6),wall=round(time.monotonic()-begin,6))
    return r


def layoutdb(path,conf):
    db=open_db(path,conf)
    db.execute('create table if not exists staged (parent text, graph text, payload blob, primary key(parent,graph))')
    return db


def solve(db,t,record,platform):
    obs={}
    graphs={}
    status=[]
    source=record['record']
    for k,v in record['impl'].items():
        h=v['graph']
        if h not in graphs:graphs[h]=[]
        graphs[h].append(k)
    # If the two learned continuations coincide, still record both outcomes.
    for h,labels in sorted(graphs.items(),key=lambda row:not any(k.endswith('1') for k in row[1])):
        detail=any(k.endswith('1') for k in labels)
        prev=db.execute('select payload from staged where parent=? and graph=?',(source['hash'],h)).fetchone()
        if prev:r=json.loads(zlib.decompress(prev[0]))
        else:
            v=record['impl'][labels[0]]
            r=one(t,v['plan'],h,platform,detail)
            with db:db.execute('insert into staged values (?,?,?)',(source['hash'],h,dump(r)))
        check(r['graph']==h and r['detailed']==detail and r['source']==t.digest(),'resume changed')
        for k in labels:obs[k]=r
        m=r.get('result_impl',{})
        q=r.get('layout',{})
        status.append((labels,m.get('area'),q.get('area'),q.get('slack'),q.get('error',r.get('error')),r['cpu']))
    return dict(record=source,observations=obs,context=record['context'],branches=len(graphs)),status


def run(a):
    check(0<=a.lane<a.lanes and a.limit>0,'bounds')
    book=read(a.book)
    policy=settings(book,a.actor)
    previous=database(a.db,policy)
    db=layoutdb(a.out,dict(policy=policy,physical=flowstamp(a.platform)))
    t0=cpu()
    begin=time.monotonic()
    completed=0
    for idx,source in enumerate(book['parts'][a.part][:a.limit]):
        if idx%a.lanes!=a.lane or fetch(db,source) is not None:continue
        record=fetch(previous,source)
        if not record:continue
        rec,stats=solve(db,restore(source),record,a.platform)
        with db:db.execute('insert into trials values(?,?,?,?)',(source['hash'],a.part,idx,dump(rec)))
        completed+=1
        print(idx,source['family'],stats,round(cpu()-t0,2),round(time.monotonic()-begin,2),flush=True)
    print(a.part,'completed',completed,round(cpu()-t0,2),round(time.monotonic()-begin,2),flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('platform',type=Path)
    p.add_argument('out',type=Path)
    run(p.parse_args())
