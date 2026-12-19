"""Matched single-threaded placement, detailed routing, RC extraction and independent timing."""
from audit import *
from math import ceil,sqrt
FILES={'make_tracks.tcl':'8f8fbff8d8e0dfd232307058f6766973742e36f8f27bd1c717ea001e142cba99',
       'setRC.tcl':'521df813bf4da9d7400df33e3f680c9a328cc720830dbfca1188083741503fa5',
       'rcx_patterns.rules':'2f65fafbe2c704b378563c53a680b93cef080c2799997019d43df7d1e5a563e9'}
def route(src,d,platform,name='candidate',side=None,density=.40,repair=False):
    t=cpu();start=time.monotonic()
    data=json.loads((src/'audit.json').read_text())
    top=data['top'];validate(top)
    if name not in ('candidate','original') or not data.get('verified'):raise ValueError('require verified source')
    if not .30<=density<=.65:raise ValueError('placement density')
    if side is None:side=max(64,8*ceil((sqrt(data['original_impl']['area']/.29)+6)/8))
    if type(side) is not int or not 32<=side<=1024:raise ValueError('die size')
    r=dict(top=top,side=side,density=density,source=data['source'],spec=data['spec'],mapped=data['result_impl' if name=='candidate' else 'original_impl']['sha'],
           input=name,repair=repair,reload_buffers=repair,verified=False)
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
        run(d,'clean',['yosys','-s','clean.ys'],f'''read_liberty -lib -ignore_miss_func cells.lib
read_verilog {name}_mapped.v
hierarchy -top {top}
clean -purge
check -assert
write_verilog -noattr -noexpr clean.v
''')
        aig(d,'clean',top,True);compare(d,'clean')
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
            aig(d,'padded',top,True);compare(d,'padded')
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
        (d/'route.tcl').write_text(base+STEPS.split('check_setup')[0]+body)
        with (d/'route.log').open('w') as f:
            status=subprocess.run(['openroad','-no_init','-threads','1','-exit','route.tcl'],
                                  cwd=d,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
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
        pins=constants(json.loads((d/'routed.json').read_text())['modules'][top])
        if pins!=data['result_impl' if name=='candidate' else 'original_impl']['constants']:raise ValueError('constant outputs')
        post=base.replace('clean.v','routed.v').replace('padded.v','routed.v')+STEPS.replace('check_setup','read_spef routed.spef\ncheck_setup')
        report=run(d,'post',['openroad','-no_init','-threads','1','-exit','post.tcl'],post)
        r['slack']=parse_timing(report,pins)
        r['meets']=r['slack']>=0
        aig(d,'routed',top,True);compare(d,'routed')
        r.update(cec=True,verified=True)
        for f in ['routed.spef','routed.v','routed.def']:r[f]=digest((d/f).read_bytes())
    except Exception as e:r['error']=str(e)[:200]
    r['cpu']=round(cpu()-t,3);r['wall']=round(time.monotonic()-start,3)
    write(d/'route.json',r)
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['src','output','platform']:p.add_argument(name,type=Path)
    p.add_argument('--name',choices=['candidate','original'],default='candidate')
    p.add_argument('--side',type=int)
    p.add_argument('--repair',action='store_true')
    args=p.parse_args()
    print(json.dumps(route(args.src,args.output,args.platform,args.name,args.side,repair=args.repair)))
