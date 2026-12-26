"""Learn from OpenROAD's sizing response to competing synthetic programs.

These observations end after placement. They cannot authorize deployment.
No measurement from a held-out family or external repository enters this file.
"""
from actions import (HERE, FORGE, Network, Move, digest, check, cost, areas, LIB_HASH,
                     UNIT, cpu, np, re, json, Path, sqlite3, hashlib, zlib)
from lessons import decode
from hardware import render
from synthetic import Task
from physical import FILES
from audit import setup, run, aig, compare, STEPS
import math
import resource
import time
import tempfile
import argparse
import collections
import subprocess


def restore(blob):
    # Recover a synthetic program without importing PyTorch into each worker.
    data=decode(blob)
    a=Network.__new__(Network)
    a.seed=data['seed'].tolist()
    a.n=len(a.seed)
    a.roots=tuple(map(int,data['out']))
    a.choices=[]
    a.count=len(data['ops'])
    for lo,hi in zip(data['offset'],data['offset'][1:]):
        opts=[]
        for j in range(lo,hi):
            phase,q,n,*rest=data['ops'][j].tolist()
            gate=data['gate'][j].decode()
            check((cost(gate) if gate!='input' else 0)==q,'cell area')
            opts.append(Move(gate,phase,tuple(rest[:n]),q))
        a.choices.append(opts)
    k=sum(bool(z and z[0].gate=='input') for z in a.choices)
    check(all(len(z)==1 and z[0].gate=='input' for z in a.choices[1:k+1]),'inputs')
    a.input=list(range(2,k+2))
    return a,data


def verilog(row,ident):
    t=Task(ident)
    check(t.split=='train','training only')
    ports=[(k,'input',t.w,0,0,0) for k in 'abcdef']
    ports.extend([('s','input',4,0,0,0),('y','output',t.w,0,0,0)])
    return render(row,ports,'top')[1],t.render(0).encode()


def script(side,guarded):
    body=(FORGE.parent/'parity/route.tcl').read_text().split('detailed_placement')[0]
    body=body.replace('64 64',f'{side} {side}').replace('61 61',f'{side-3} {side-3}')
    body=body.replace('buffer_ports\n','')
    policy='repair_design -slew_margin 10 -cap_margin 10'
    if guarded:
        policy=(FORGE/'minimal.tcl').read_text()
        extra=(FORGE/'margin.tcl').read_text()
        policy=policy.replace('  if {![dict size $drivers]}',extra+'  if {![dict size $drivers]}')
    return STEPS.split('check_setup')[0]+body+f'''estimate_parasitics -placement
report_checks -digits 6
report_worst_slack -max -digits 6
report_check_types -max_slew -max_capacitance -violators -digits 6 -no_line_splits > before.rpt
set outputs [get_pins -hierarchical * -filter "direction == output"]
set redirection {{> initial.rpt}}
sta::parse_redirect_args redirection
foreach pin $outputs {{sta::report_capacitance_limit_short $pin NULL max}}
sta::redirect_file_end
{policy}
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.18 -max_passes 30
detailed_placement
estimate_parasitics -placement
report_worst_slack -max -digits 6
check_placement -verbose
report_design_area
write_verilog sized.v
'''


def instances(text):
    names=re.findall(r'^\s+(\w+_X[0-9]+)\s+(\S+)\s+\(',text,re.M)
    table={v:k for k,v in names}
    check(len(table)==len(names)>0 and all(k in areas() for k in table.values()),'cell census')
    return table


def tracks(d,net):
    # Extract a price label for every original driver. Track the rest of
    # area, including any new buffers, in a separate residual.
    before=instances((d/'padded.v').read_text())
    after=instances((d/'sized.v').read_text())
    labels={}
    for line in (d/'initial.rpt').read_text().splitlines():
        found=re.search(r'^\s*(\S+)/\S+\s+([\d.]+)\s+([\d.]+)\s+',line)
        if found:
            k,lim,obs=found.groups()
            check(k not in labels,'multiple outputs')
            labels[k]=[float(lim),float(obs)]
    p,q,rows=net
    counts=collections.Counter(q)
    for _,*pins,dst in rows:counts.update(pins)
    result=[]
    for j,(gate,*pins,dst) in enumerate(rows):
        k='trace_cell_u'+str(j)
        check(before.get(k)==gate and k in after,'cell correspondence')
        check(gate.split('_X')[0]==after[k].split('_X')[0],'function changed during sizing')
        result.append([gate,counts[dst],after[k],*labels.get(k,[None,None])])
    return dict(probes=result,initial=len(before),placed=len(after),
                base=sum(cost(g) for g in before.values()),sized=sum(cost(g) for g in after.values()))


def place(d,net,ident,side,platform,guarded):
    setup(d)
    for filename,expected in FILES.items():
        b=(platform/filename).read_bytes()
        check(hashlib.sha256(b).hexdigest()==expected,'wrong platform')
        (d/filename).write_bytes(b)
    impl,src=verilog(net,ident)
    (d/'impl.v').write_bytes(impl)
    (d/'spec.v').write_bytes(src)
    aig(d,'spec','top')
    run(d,'clean',['yosys','-s','clean.ys'],'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog -noautowire impl.v
hierarchy -check -top top
clean -purge
hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z
check -assert
write_verilog -noattr -noexpr clean.v
''')
    aig(d,'clean','top',True)
    compare(d,'clean')
    base='read_lef tech.lef\nread_lef macro.lef\nread_liberty cells.lib\nread_verilog clean.v\nlink_design top\n'
    def run_road(name,steps):
        return run(d,name,['openroad','-no_init','-threads','1','-exit',name+'.tcl'],steps)
    run_road('pad',base+'buffer_ports\nwrite_verilog padded.v\n')
    out=run_road('sizing',base.replace('clean.v','padded.v')+script(side,guarded))
    slack=re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',out)
    check(len(slack)==2 and 'No paths found' not in out,'missing timing')
    result=tracks(d,net)
    estimate=float(re.findall(r'Design area (\d+) u',out)[-1])
    check(abs(estimate-result['sized']*UNIT/1000)<1.01,'area mismatch')
    aig(d,'sized','top',True)
    compare(d,'sized')
    return dict(result,slacks=list(map(float,slack)),input=hashlib.sha256(impl).hexdigest(),
                output=digest(d/'sized.v'),cec=True,side=side)


def experiment(a):
    wall=time.monotonic()
    t=cpu()
    code=['placement.py','actions.py','lessons.py','hardware.py']
    conf=dict(code={k:digest(HERE/k) for k in code},library=LIB_HASH,platform=FILES,
              sizing=hashlib.sha256(script(64,a.guarded).encode()).hexdigest(),
              tools={cmd:subprocess.check_output([cmd,flag],text=True).strip()
                     for cmd,flag in [('openroad','-version'),('yosys','-V')]})
    db=sqlite3.connect(a.output,timeout=60)
    db.executescript('''create table if not exists observations(seed integer, root text, policy text,
             stamp text, payload blob, seconds real, primary key(seed,policy));
             create table if not exists meta(id integer primary key, config text);''')
    select='select seed,root,example from derived where fold=? and seed<? order by seed'
    with sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro',uri=True) as source:
        conf['teacher']=json.loads(source.execute('select value from config where id=0').fetchone()[0])
        check(conf['teacher']['library']==LIB_HASH and conf['teacher']['source']=='labels-v0','wrong data')
        rows=source.execute(select,('train',a.stop)).fetchall()
    db.execute('insert or ignore into meta values(0,?)',(json.dumps(conf),))
    db.commit()
    check(json.loads(db.execute('select config from meta where id=0').fetchone()[0])==conf,'mismatched study')
    total=collections.Counter()
    for ident,root,blob in rows:
        if ident%a.shards!=a.shard:continue
        check(root==Task(ident).family_id(),'root mismatch')
        network,data=restore(blob)
        bits=len(network.input)+len(network.roots)
        area=(network.walk(network.seed)[0]+bits*cost('BUF_X1'))*UNIT/1000
        side=max(64,8*math.ceil((math.sqrt(area/.29)+6)/8))
        seen=set()
        stamp=hashlib.sha256(blob).hexdigest()
        for key in a.policies:
            plan=data[key]
            v,_,net=network.walk(plan,True)
            msg=json.dumps(net)
            if msg in seen:continue
            seen.add(msg)
            old=db.execute('select stamp,payload from observations where seed=? and policy=?',(ident,key)).fetchone()
            if old:
                check(old[0]==stamp,'source modified')
                record=json.loads(zlib.decompress(old[1]))
            else:
                start=cpu()
                with tempfile.TemporaryDirectory() as tmp:
                    place_dir=Path(tmp)/'flow'
                    try:
                        record=place(place_dir,net,ident,side,a.platform,a.guarded)
                    except Exception as exc:
                        logs='\n'.join(log.read_text(errors='replace') for log in place_dir.glob('*.log'))
                        errors=sorted(set(re.findall(r'\[ERROR ([A-Z]+-\d+)\]',logs)))
                        record=dict(error=type(exc).__name__,codes=errors)
                        print('failed',ident,key,errors,str(exc)[:140],flush=True)
                record.update(original=v,root=root,seed=ident,policy=key)
                db.execute('insert into observations values (?,?,?,?,?,?)',
                           (ident,root,key,stamp,zlib.compress(json.dumps(record).encode()),cpu()-start))
                db.commit()
            total.update(count=1,success=int('sized' in record),probes=len(record.get('probes',[])))
            if total['count']<=6 or total['count']%25==0:
                print(ident,key,v,record.get('base'),record.get('sized'),record.get('slacks'),
                      dict(total),round(cpu()-t,2),flush=True)
    db.close()
    print(json.dumps(dict(total=total,wall=time.monotonic()-wall,cpu=cpu()-t,
                           rss=max(resource.getrusage(k).ru_maxrss for k in (-1,0)))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('data','platform','output'):p.add_argument(name,type=Path)
    for k,v in [('stop',1200),('shard',0),('shards',1)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--policies',nargs='+',choices=['seed','goal','greedy'],default=['seed','goal'])
    p.add_argument('--guarded',action='store_true')
    experiment(p.parse_args())
