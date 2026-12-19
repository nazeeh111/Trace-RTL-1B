"""Measure native and normalized synthesis plus fixed ABC frontends.
Run with PYTHONPATH=<project> and LIB=<nangate45 cells.lib>.
"""
from pathlib import Path
from preprocess import configs,front
from flow import run,setup,measure
import resource,time,shutil,json,re,sys,subprocess,tempfile

methods={
    'normal':'',
    'original':'',
    'lut4':'abc -lut 4',
    'aig':'abc -g AND',
    'resyn2':'abc -g AND -script +strash;balance;rewrite;refactor;balance;rewrite;rewrite,-z;balance;refactor,-z;rewrite,-z;balance;map',
}

def measure_one(root,name,method):
    start=time.monotonic()
    r={'design':name,'method':method,'proof':False}
    out=root/(name+'_'+method)
    out.mkdir()
    for file in ['tech.lef','macro.lef','cells.lib']:
        (out/file).symlink_to((root/file).absolute())
    (out/'raw').symlink_to(Path('raw').resolve(),target_is_directory=True)
    shutil.copyfile(Path('designs',name+'.v'),out/'source.v')
    try:
        if method=='original':
            # Map the actual source directly, keeping the common measurement recipe.
            mapped=run(out,'original',['yosys','-s','original.ys'],f"""{front(name)}
synth -top {name} -noabc
abc -liberty cells.lib
clean
read_liberty -lib -ignore_miss_func cells.lib
check -assert
stat -liberty cells.lib
write_verilog -noattr -noexpr original_mapped.v
""")
            sta=run(out,'original_sta',['openroad','-no_init','-threads','1','-exit','original.tcl'],f"""read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog original_mapped.v
link_design {name}
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 6
report_worst_slack -max -digits 6
""")
            area=float(re.findall(r"Chip area for module .*?: ([\d.]+)",mapped)[-1])
            slack=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',sta)[-1])
            assert 'Warning' not in sta and 'Error' not in sta and 'slack (MET)' in sta and 'Area for cell type' not in mapped
            assert area>0 and 0<=slack<=2
            r.update(area=area,slack_ns=slack,proof=True)
        elif method=='normal':
            r.update(measure(out,'source',name),proof=True)
        else:
            run(out,'rewrite',['yosys','-s','rewrite.ys'],f"""read_verilog source.v
synth -top {name} -noabc
{methods[method]}
clean -purge
check -assert
write_verilog -noattr candidate.v
""")
            log=run(out,'equiv',['yosys','-s','equiv.ys'],f"""read_verilog source.v
rename {name} orig
read_verilog candidate.v
rename {name} modified
proc
miter -equiv -flatten orig modified miter
prep -top miter
sat -timeout 20 -prove trigger 0 -verify
""")
            assert 'SAT proof finished - no model found: SUCCESS!' in log
            r['proof']=True
            r.update(measure(out,'candidate',name))
    except Exception as e:
        r['error']=str(e) or 'verification failure'
    r['seconds']=round(time.monotonic()-start,4)
    return r

def main():
    names=list(configs)
    evidence=json.loads(Path('evidence.json').read_text())
    assert all(n in evidence for n in names)
    out=Path('baselines.json')
    root=Path('results')
    if not root.exists():setup(root)
    jobs=[(root,n,m) for m in methods for n in names]
    rows=[]
    for j in jobs:
        key=j[1]+'_'+j[2]
        done=root/(key+'.json')
        r=json.loads(done.read_text()) if done.is_file() else measure_one(*j)
        rows.append(r)
        print(json.dumps(r),flush=True)
        done.write_text(json.dumps(r))
        out.write_text(json.dumps(rows,indent=2))
    u=resource.getrusage(resource.RUSAGE_CHILDREN)
    print(dict(child_cpu_s=u.ru_utime+u.ru_stime,peak_child_kib=u.ru_maxrss))
if __name__=='__main__':main()
