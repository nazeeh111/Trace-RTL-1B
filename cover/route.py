"""Selected physical follow-up. Require fresh STA, CEC and zero DRT markers."""
from experiment import *
import subprocess
files={'make_tracks.tcl':'8f8fbff8d8e0dfd232307058f6766973742e36f8f27bd1c717ea001e142cba99',
       'setRC.tcl':'521df813bf4da9d7400df33e3f680c9a328cc720830dbfca1188083741503fa5',
       'rcx_patterns.rules':'2f65fafbe2c704b378563c53a680b93cef080c2799997019d43df7d1e5a563e9'}
def route(src,d,top,name,platform):
    start=cpu()
    setup(d)
    for f,h in files.items():
        b=(platform/f).read_bytes()
        if digest(b)!=h:raise ValueError('platform')
        (d/f).write_bytes(b)
    for f in ('gold.aig',name+'_mapped.v'):shutil.copyfile(src/f,d/f)
    if digest((d/'gold.aig').read_bytes())!=expected[top]['aig_sha256']:raise ValueError('original')
    run(d,'purge',['yosys','-s','purge.ys'],f"""read_liberty -lib -ignore_miss_func cells.lib
read_verilog {name}_mapped.v
hierarchy -top {top}
clean -purge
check -assert
write_verilog -noattr -noexpr clean.v
""")
    proof(d,'clean',top)
    script=(src/(name+'.tcl')).read_text().replace(name+'_mapped.v','clean.v')
    (d/'route.tcl').write_text(script.split('check_setup')[0]+(here.parent/'parity/route.tcl').read_text())
    with (d/'route.log').open('w') as f:
        subprocess.run(['openroad','-no_init','-threads','1','-exit','route.tcl'],cwd=d,stdout=f,stderr=subprocess.STDOUT,timeout=240,check=True)
    log=(d/'route.log').read_text()
    if re.findall(r'Number of violations = (\d+)',log)[-1]!='0' or (d/'drc.rpt').stat().st_size:raise ValueError('DRC')
    post=script.replace('clean.v','routed.v').replace('check_setup','read_spef routed.spef\ncheck_setup')
    t=run(d,'post',['openroad','-no_init','-threads','1','-exit','post.tcl'],post)
    if 'warning' in t.lower() or 'error' in t.lower() or 'slack (MET)' not in t:raise ValueError('STA')
    slack=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',t)[-1])
    if not 0<=slack<=2:raise ValueError('timing')
    proof(d,'routed',top)
    r=dict(area=int(re.search(r'Design area (\d+) u',log)[1]),slack_ns=slack,cec=True,violations=0,cpu=round(cpu()-start,3))
    (d/'report.json').write_text(json.dumps(r)+'\n')
    print(r)
if __name__=='__main__':route(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],Path(sys.argv[5]))
