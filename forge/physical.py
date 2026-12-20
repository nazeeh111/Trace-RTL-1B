"""Matched single-threaded placement, detailed routing, RC extraction and independent timing."""
from audit import *
from math import ceil,sqrt
FILES={'make_tracks.tcl':'8f8fbff8d8e0dfd232307058f6766973742e36f8f27bd1c717ea001e142cba99',
       'setRC.tcl':'521df813bf4da9d7400df33e3f680c9a328cc720830dbfca1188083741503fa5',
       'rcx_patterns.rules':'2f65fafbe2c704b378563c53a680b93cef080c2799997019d43df7d1e5a563e9'}
def extraction(spef):
    """Exclude exactly one non-electrical SPEF timestamp from replay."""
    body,n=re.subn(rb'(?m)^\*DATE "[^"\r\n]*"\r?\n',b'',spef)
    if n!=1 or b'*D_NET ' not in body:raise ValueError('unrecognized extracted RC file')
    return digest(body)

def comparable(a,b):
    for r in (a,b):
        if not (r.get('verified') and r.get('cec') and r.get('meets')
                and not r.get('error') and r.get('violations')==0
                and r.get('electrical_violations')==0 and 0<=r['slack']<=2):
            return False
    for k in ('top','source','spec','side','density','repair','reload_buffers','targeted'):
        if a[k]!=b[k]:return False
    return (a.get('sizing_sha')==b.get('sizing_sha') and
            a['input']=='original' and b['input']=='candidate' and 0<b['area']<a['area'])

def consistent(one,two):
    for pair in (one,two):
        if not comparable(pair['original'],pair['candidate']):return False
    keys=('top','source','spec','input','area','slack','side','density','repair','targeted',
          'mapped','routed.v','routed.def','extraction','tie_pins','reload_buffers','placement_slack')
    for name in ('original','candidate'):
        a,b=one[name],two[name]
        if any(a[k]!=b[k] for k in keys) or a.get('sizing_sha')!=b.get('sizing_sha'):return False
    return True

def route(src,d,platform,name='candidate',side=None,density=.40,repair=False,targeted=False):
    t=cpu();start=time.monotonic()
    data=json.loads((src/'audit.json').read_text())
    top=data['top'];validate(top)
    if name not in ('candidate','original') or not data.get('verified'):raise ValueError('require verified source')
    if not .30<=density<=.65:raise ValueError('placement density')
    if targeted not in (False,True,'minimal','guarded'):raise ValueError('sizing mode')
    if targeted and not repair:raise ValueError('targeted requires repair')
    if side is None:side=max(64,8*ceil((sqrt(data['original_impl']['area']/.29)+6)/8))
    if type(side) is not int or not 32<=side<=1024:raise ValueError('die size')
    r=dict(top=top,side=side,density=density,source=data['source'],spec=data['spec'],mapped=data['result_impl' if name=='candidate' else 'original_impl']['sha'],
           input=name,repair=repair,reload_buffers=repair,targeted=targeted,verified=False)
    setup(d)
    try:
        for f,h in FILES.items():
            b=(platform/f).read_bytes()
            if digest(b)!=h:raise ValueError('platform')
            (d/f).write_bytes(b)
        for filename,sha in [('spec.v',r['spec']),(name+'_mapped.v',r['mapped'])]:
            if digest((src/filename).read_bytes())!=sha:raise ValueError('stale implementation')
            shutil.copyfile(src/filename,d/filename)
        aig(d,'spec',top)
        def verify_stage(stage):
            aig(d,stage,top,True)
            if data.get('proof')=='bdd':
                from certbdd import validate_set
                r.setdefault('diagrams',{})[stage]=validate_set(d,['spec',stage],stage)
            else:compare(d,stage)
        pins_expected=data['result_impl' if name=='candidate' else 'original_impl']['constants']
        # A literal assign may lose its physical driver when buffer_ports
        # rewrites a net. Bind each constant to a technology tie driver.
        tie='hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z' if pins_expected else ''
        r['tie_pins']=len(pins_expected)
        run(d,'clean',['yosys','-s','clean.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog {name}_mapped.v
hierarchy -top {top}
clean -purge
{tie}
check -assert
write_verilog -noattr -noexpr clean.v
''')
        verify_stage('clean')
        base=f'''read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog clean.v
link_design {top}
'''
        body=(Path(__file__).resolve().parents[1]/'parity/route.tcl').read_text()
        body=body.replace('64 64',f'{side} {side}').replace('61 61',f'{side-3} {side-3}').replace('-density 0.40',f'-density {density}')
        body=body.replace('write_verilog routed.v','write_verilog routed.v\nwrite_def routed.def')
        if repair:
            # Port insertion may invalidate in-memory paths in this tool build.
            # Reload the buffered module before applying timing constraints.
            run(d,'pad',['openroad','-no_init','-threads','1','-exit','pad.tcl'],
                base+'buffer_ports\nwrite_verilog padded.v\n')
            verify_stage('padded')
            body=body.replace('buffer_ports\n','')
            base=base.replace('clean.v','padded.v')
            # Implementation-only margin. Final timing always uses the same 2 ns SDC.
            body=body.replace('detailed_placement',"""estimate_parasitics -placement
report_checks -digits 6
report_worst_slack -max -digits 6
repair_design -slew_margin 10 -cap_margin 10
estimate_parasitics -placement
repair_timing -setup -setup_margin 0.18 -max_passes 30
detailed_placement
estimate_parasitics -placement
report_checks -digits 6
report_worst_slack -max -digits 6
""")
        if targeted:
            policy=Path(__file__).with_name('minimal.tcl' if targeted in ('minimal','guarded') else 'targeted.tcl').read_text()
            if targeted=='guarded':
                more=Path(__file__).with_name('margin.tcl').read_text()
                policy=policy.replace('  if {![dict size $drivers]}',more+'  if {![dict size $drivers]}')
            r['sizing_sha']=digest(policy.encode())
            body=body.replace('repair_design -slew_margin 10 -cap_margin 10',policy)
        (d/'route.tcl').write_text(base+STEPS.split('check_setup')[0]+body)
        with (d/'route.log').open('w') as f:
            status=subprocess.run(['openroad','-no_init','-threads','1','-exit','route.tcl'],
                                  cwd=d,stdout=f,stderr=subprocess.STDOUT,timeout=10800)
        log=(d/'route.log').read_text()
        if status.returncode:raise ValueError('physical run failed')
        if repair:
            slacks=re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',log)
            if len(slacks)!=2 or 'No paths found' in log or re.search(r'worst slack.*INF',log):
                raise ValueError('missing placement timing paths')
            r['placement_slack']=[float(z) for z in slacks]
        r['violations']=int(re.findall(r'Number of violations = (\d+)',log)[-1])
        if r['violations'] or (d/'drc.rpt').stat().st_size:raise ValueError('routing markers')
        if (d/'routed.spef').stat().st_size<100:raise ValueError('missing parasitics')
        r['reported_area']=int(re.findall(r'Design area (\d+) u',log)[-1])
        stat=run(d,'cells',['yosys','-s','cells.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog routed.v
hierarchy -check -top {top}
check -assert
stat -liberty cells.lib
write_json routed.json
''')
        if 'Area for cell type' in stat:raise ValueError('unaccounted gate')
        r['area']=float(re.findall(r'Chip area for module .*?: ([\d.]+)',stat)[-1])
        if abs(r['area']-r['reported_area'])>1.01:raise ValueError('area discrepancy')
        if pins_expected:
            run(d,'propagate',['yosys','-s','propagate.ys'],f'''read_liberty -ignore_miss_func cells.lib
read_verilog -noautowire routed.v
hierarchy -top {top}
proc
flatten
opt
check -assert
write_json propagated.json
''')
        pins=constants(json.loads((d/('propagated.json' if pins_expected else 'routed.json')).read_text())['modules'][top])
        if pins!=pins_expected:raise ValueError('constant outputs')
        post=base.replace('clean.v','routed.v').replace('padded.v','routed.v')+STEPS.replace('check_setup','read_spef routed.spef\ncheck_setup')
        post+="""puts TRACE_ELECTRICAL_BEGIN
report_check_types -max_slew -max_capacitance -violators -digits 6
puts TRACE_ELECTRICAL_END
"""
        report=run(d,'post',['openroad','-no_init','-threads','1','-exit','post.tcl'],post)
        section=re.findall(r'TRACE_ELECTRICAL_BEGIN(.*?)TRACE_ELECTRICAL_END',report,re.S)
        if len(section)!=1:raise ValueError('electrical report missing')
        r['electrical_violations']=section[0].count('(VIOLATED)')
        if section[0].strip():raise ValueError('electrical check violations or unexpected output')
        r['slack']=parse_timing(report,pins)
        r['meets']=r['slack']>=0
        verify_stage('routed')
        for f in ['routed.spef','routed.v','routed.def']:r[f]=digest((d/f).read_bytes())
        r['extraction']=extraction((d/'routed.spef').read_bytes())
        r.update(cec=True,verified=True)
    except Exception as e:r.update(verified=False,error=str(e)[:200])
    r['cpu']=round(cpu()-t,3);r['wall']=round(time.monotonic()-start,3)
    write(d/'route.json',r)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['src','output','platform']:p.add_argument(name,type=Path)
    p.add_argument('--name',choices=['candidate','original'],default='candidate')
    p.add_argument('--side',type=int)
    p.add_argument('--repair',action='store_true')
    size=p.add_mutually_exclusive_group()
    size.add_argument('--targeted',action='store_true')
    size.add_argument('--minimal',action='store_const',const='minimal',dest='targeted')
    size.add_argument('--guarded',action='store_const',const='guarded',dest='targeted')
    args=p.parse_args()
    print(json.dumps(route(args.src,args.output,args.platform,args.name,args.side,repair=args.repair,targeted=args.targeted)))
