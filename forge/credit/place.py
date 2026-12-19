"""Sample paired placement supervision, with netlist proof and matched constraints.

No routing is attempted here. The label includes buffers and resized cells
after OpenROAD placement and timing repair. The source labels remain intact.
"""
import sys,re,json,zlib,sqlite3,tempfile,time,math,struct,argparse,subprocess
from collections import Counter
from pathlib import Path
from ledger import ROOT,Graph,sha,areas,setup as ledger_version
sys.path.append(str(ROOT.parent))
from flow import setup,run
from audit import aig,compare,STEPS,cpu
from physical import FILES
from collect import slim
from synthetic import Task

def measure(d,platform,r,seed,side,trace=False):
    setup(d)
    for f in ('make_tracks.tcl','setRC.tcl'):
        v=(platform/f).read_bytes()
        if sha(v)!=FILES[f]:raise ValueError('technology')
        (d/f).write_bytes(v)
    src=Task(seed).render(r['v']).encode()
    if sha(src)!=r['digest']:raise ValueError('stale RTL')
    (d/'spec.v').write_bytes(src)
    run(d,'remap',['yosys','-s','remap.ys'],'''read_verilog spec.v
synth -top top -noabc
check -assert
write_json pre.json
abc -liberty cells.lib
clean
write_json post.json
clean -purge
write_verilog -noattr -noexpr clean.v
''')
    if slim(d/'pre.json')!=r['pre'] or slim(d/'post.json')!=r['post']:raise ValueError('remap mismatch')
    base='''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog clean.v
link_design top
'''
    run(d,'pad',['openroad','-no_init','-threads','1','-exit','pad.tcl'],base+'buffer_ports\nwrite_verilog padded.v\n')
    steps=STEPS.split('check_setup')[0]
    steps+=f"""initialize_floorplan -die_area {{0 0 {side} {side}}} -core_area {{3 3 {side-3} {side-3}}} -site FreePDK45_38x28_10R_NP_162NW_34O
source make_tracks.tcl
source setRC.tcl
set_routing_layers -signal metal2-metal9
set_global_routing_layer_adjustment metal2-metal9 0.25
place_pins -hor_layers metal3 -ver_layers metal2
global_placement -density 0.4
estimate_parasitics -placement
report_worst_slack -max -digits 6
repair_design -slew_margin 10 -cap_margin 10
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.18 -max_passes 30
detailed_placement
estimate_parasitics -placement
check_placement -verbose
report_worst_slack -max -digits 6
report_design_area
write_verilog placed.v
"""
    log=run(d,'place',['openroad','-no_init','-threads','1','-exit','place.tcl'],base.replace('clean.v','padded.v')+steps)
    slacks=[float(x) for x in re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',log)]
    if len(slacks)!=2 or not all(-100<s<2 for s in slacks):raise ValueError('slack')
    stat=run(d,'report',['yosys','-s','stat.ys'],'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog -noautowire placed.v
hierarchy -check -top top
check -assert
stat -liberty cells.lib
write_json placed.json
''')
    if 'Area for cell type' in stat:raise ValueError('unexpected gate')
    a=float(re.findall(r'Chip area for module .*?: ([\d.]+)',stat)[-1])
    if abs(a-int(re.findall(r'Design area (\d+) u',log)[-1]))>1.01:raise ValueError('area')
    # Compare the final placed circuit to the actual source, independently of
    # the graph correspondence and training labels.
    aig(d,'spec','top')
    aig(d,'placed','top',True)
    compare(d,'placed')
    count=Counter(c['type'] for c in json.loads((d/'placed.json').read_text())['modules']['top']['cells'].values())
    if abs(a-sum(areas()[k]*n for k,n in count.items()))>.002:raise ValueError('cell sum')
    return dict(area=a,side=side,delay=2-slacks[1],pre_slack=slacks[0],counts=dict(count),
                source=r['digest'],mapped_area=r['area'],post=sha((d/'placed.v').read_bytes()),cec=True)

def run_trials(args):
    out=sqlite3.connect(args.out)
    out.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS setup(config text);
        CREATE TABLE IF NOT EXISTS placed(id text primary key,area real,delay real,data text);
        CREATE TABLE IF NOT EXISTS cost(id text primary key,seed int,cpu real,wall real,success int,reason text);
    """)
    stamp=sha(Path(__file__).read_bytes()+ledger_version().encode()+str(args.variants).encode())
    prior=out.execute('select config from setup').fetchone()
    if prior and prior[0]!=stamp:raise ValueError('configuration mismatch')
    if not prior:out.execute('insert into setup values(?)',(stamp,))
    out.commit()
    done={x for x, in out.execute('select id from cost')}
    with sqlite3.connect(f'file:{args.ledger}?mode=ro',uri=True) as db:
        if db.execute('select code from info').fetchone()!=(ledger_version(),):raise ValueError('ledger mismatch')
        keys=dict(db.execute('select file,id from graphs where seed<?',(args.stop,)))
        if db.execute('select max(seed) from roots').fetchone()[0]<args.stop-1:raise ValueError('snapshot')
    with sqlite3.connect(f'file:{args.labels}?mode=ro',uri=True) as db:
        roots=db.execute('select seed,record from cases where seed<? order by seed',(args.stop,)).fetchall()
    t=cpu();w=time.monotonic();stats=Counter()
    for seed,blob in roots:
        data=json.loads(zlib.decompress(blob))
        pool=[v for v in data['scores'] if v['digest'] in keys and v['slack'] is not None]
        if not pool:continue
        side=max(64,8*math.ceil((math.sqrt(max(v['area'] for v in pool)/.26)+6)/8))
        for r in pool[:args.variants]:
            key=keys[r['digest']]
            if key in done:continue
            c=cpu();a=time.monotonic()
            obs=None;failure=''
            with tempfile.TemporaryDirectory() as td:
                d=Path(td)/'trial'
                try:obs=measure(d,args.platform,r,seed,side)
                except (ValueError,ArithmeticError,IndexError,subprocess.SubprocessError) as exc:
                    failure=type(exc).__name__ if not isinstance(exc,ValueError) else str(exc)[:90]
                    if args.debug:
                        for f in sorted(d.glob('*.log')):
                            print(f.name,f.read_text()[-400:])
                        raise
            with out:
                if obs:
                    out.execute('insert into placed values (?,?,?,?)',(key,obs['area'],obs['delay'],json.dumps(obs)))
                    stats['placed']+=1
                else:stats[failure]+=1
                out.execute('insert into cost values(?,?,?,?,?,?)',(key,seed,cpu()-c,time.monotonic()-a,int(bool(obs)),failure))
            stats['attempts']+=1;done.add(key)
            if stats['attempts']<=6 or stats['attempts']%20==0:
                print(seed,dict(stats),'cpu',round(cpu()-t,3),'wall',round(time.monotonic()-w,3),flush=True)
    print('finished',dict(stats),round(cpu()-t,3),round(time.monotonic()-w,3),flush=True)
    out.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('labels','ledger','platform','out'):p.add_argument(k,type=Path)
    p.add_argument('--variants',type=int,default=3)
    p.add_argument('--stop',type=int,default=300)
    p.add_argument('--debug',action='store_true')
    run_trials(p.parse_args())
