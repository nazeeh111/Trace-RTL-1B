"""Account for extra cells at each stage up to detailed placement.

Independent replay of the stages of the pinned physical protocol. The
four snapshots used for accounting are local and temporary. Compare final
area and both placement slacks to the original routing observation. This
diagnostic never promotes a proposal or replaces post-route signoff.
"""
from banks import (cpu,time,raw,sha,require,Path,json,argparse,Counter,resource)
from processor_shift import (reconstruct,verify,sources,recover,library,rtl,code as assembly)
from silicon_check import generate
from routes import ROOT,environment
from flow import run,setup
from audit import STEPS,aig,compare,implement,write,validate
from physical import FILES
import re,tempfile,subprocess


def code():return sha(Path(__file__).read_bytes()+assembly().encode())


def area_table(d):
    source=(d/'cells.lib').read_bytes()
    require(sha(source)=='8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1','technology')
    lookup={}
    for item in re.split(r'  cell \(',source.decode())[1:]:
        m=re.search(r'area\s+: ([\d.]+)',item)
        if m:lookup[item.split(')')[0]]=float(m[1])
    return lookup


def account(d,top,name,areas):
    v=run(d,name+'_stat',['yosys','-s',name+'_stat.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog -noautowire {name}.v
hierarchy -check -top {top}
check -assert
stat -liberty cells.lib
write_json {name}_stat.json
''')
    values=re.findall(r'Chip area for module .*?: ([\d.]+)',v)
    require(len(values)==1 and 'Area for cell type' not in v,'area')
    q=json.loads((d/(name+'_stat.json')).read_bytes())['modules'][top]
    hist=Counter(x['type'] for x in q['cells'].values())
    area=sum(areas[k]*n for k,n in hist.items())
    require(abs(area-float(values[0]))<.001,'area calculation')
    buffers=sum(areas[k]*n for k,n in hist.items() if 'BUF' in k)
    inv=sum(areas[k]*n for k,n in hist.items() if k.startswith('INV_'))
    return dict(area=round(area,6),buffers=round(buffers,6),inv=round(inv,6),
                cells=sum(hist.values()),counts=dict(hist),sha=sha((d/(name+'.v')).read_bytes()))


def stages(d,platform,top,side,metrics):
    validate(top)
    require(type(side)==int and 32<=side<=1024,'floorplan')
    areas=area_table(d)
    for name,digest in FILES.items():
        v=(platform/name).read_bytes()
        require(sha(v)==digest,'platform')
        (d/name).write_bytes(v)
    require(sha((d/'candidate_mapped.v').read_bytes())==metrics['sha'],'changed mapper')
    tie='hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z' if metrics['constants'] else ''
    run(d,'clean',['yosys','-s','clean.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog candidate_mapped.v
hierarchy -top {top}
clean -purge
{tie}
check -assert
write_verilog -noattr -noexpr clean.v
''')
    base=f'''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog clean.v
link_design {top}
'''
    run(d,'pad',['openroad','-no_init','-threads','1','-exit','pad.tcl'],
          base+'buffer_ports\nwrite_verilog padded.v\n')
    body=(ROOT.parent/'parity/route.tcl').read_text().split('detailed_placement')[0]
    body=body.replace('64 64',f'{side} {side}').replace('61 61',f'{side-3} {side-3}')
    body=body.replace('buffer_ports\n','').replace('-density 0.40','-density 0.4')
    body+='''estimate_parasitics -placement
report_checks -digits 6
report_worst_slack -max -digits 6
write_verilog initial.v
repair_design -slew_margin 10 -cap_margin 10
estimate_parasitics -placement
write_verilog electrical.v
repair_timing -setup -setup_margin 0.18 -max_passes 30
detailed_placement
estimate_parasitics -placement
report_checks -digits 6
report_worst_slack -max -digits 6
check_placement -verbose
write_verilog placed.v
report_design_area
'''
    script=base.replace('clean.v','padded.v')+STEPS.split('check_setup')[0]+body
    (d/'place.tcl').write_text(script)
    log=subprocess.run(['openroad','-no_init','-threads','1','-exit','place.tcl'],cwd=d,
                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=2100,check=True).stdout.decode()
    slacks=[float(x) for x in re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',log)]
    require(len(slacks)==2 and all(-100<x<2 for x in slacks),'timing measurement')
    reports={}
    for stage in ('clean','padded','initial','electrical','placed'):
        reports[stage]=account(d,top,stage,areas)
        if stage in ('clean','padded','placed'):
            aig(d,stage,top,True)
            compare(d,stage)
    require(abs(reports['placed']['area']-int(re.findall(r'Design area (\d+) u',log)[-1]))<=1.01,
                 'area mismatch')
    return dict(stages=reports,placement_slack=slacks,steps=sha(script.encode()),log=sha(log.encode()))


def measure(text,top,side,platform,expected=None):
    start=cpu()
    clock=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='repair-cost-') as tmp:
        d=Path(tmp)/'check'
        setup(d)
        # This CEC starts from the candidate that was already checked
        # against the source in the separately fingerprinted proof.
        for name in ('spec','candidate'):(d/(name+'.v')).write_bytes(text)
        aig(d,'spec',top)
        q=implement(d,'candidate',top)
        if expected is not None:require(q['sha']==expected,'unstable mapped RTL')
        results=stages(d,platform,top,side,q)
        return dict(results,candidate=sha(text),top=top,side=side,mapped=q,
            cpu=cpu()-start,wall=time.monotonic()-clock,peak_kib=resource.getrusage(0).ru_maxrss)


def trace(a):
    env=environment(a.platform)
    for name,src in sources(a):
        path=next(a.result.rglob('0.json'))
        prior=json.loads(path.read_bytes())
        proof=prior['proof']
        phy=prior['candidate']
        require(proof['verified'] and proof['eligible'] and proof['source']==sha(src) and
                phy['verified'] and phy['meets'] and phy['cec'],'source or reference')
        screening=json.loads((a.screens/(name+'.json')).read_bytes())
        if a.motion:
            cfg=screening['cfg']['inputs']
            s=recover(src,cfg['main'],cfg['other'])
            g=reconstruct(s,screening['actions'][a.tag],library())
            verify(s,g)
            top,text=s.top,rtl(s,g)
        else:top,text,_=generate(src,screening,a.tag)
        require(sha(text)==proof['candidate'] and top==proof['top'],'wrong replay instance')
        r=measure(text,top,phy['side'],a.platform,proof['result_impl']['sha'])
        changes=[[k,t['area'],t['buffers'],t['cells']] for k,t in r['stages'].items()]
        print(name,a.tag,changes,r['placement_slack'],phy['placement_slack'],phy['area'],flush=True)
        r.update(config=dict(engine=code(),flow=env,proof=sha(raw(prior)),tag=a.tag),
                 routed_area=phy['area'],routed_slack=phy['slack'],
                 matches=phy['placement_slack']==r['placement_slack'])
        write(a.out,r)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','platform','screens','result','out'):p.add_argument(k,type=Path)
    p.add_argument('--only',nargs=1,required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--motion',action='store_true')
    trace(p.parse_args())
