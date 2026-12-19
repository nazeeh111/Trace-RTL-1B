"""Fast development diagnostics. Does not promote any candidate or sign off timing."""
from pathlib import Path
import sys,json,re,tempfile,subprocess,resource,os,argparse,time
from collect import cpu,sha,areas,run
def yos(d,s):
    return run(d,['yosys','-Q','-T','-p',s])
def diagnostic(gold,candidate,top,measure_sta=True,abc='abc -liberty cells.lib',formal=True):
    if not re.fullmatch('[a-zA-Z_]\\w*',top):raise ValueError('top')
    begin=cpu()
    r={'digest':sha(candidate),'ok':False}
    try:
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            (d/'cells.lib').symlink_to(Path(os.environ['LIB']).resolve())
            (d/'gold.v').write_bytes(gold)
            (d/'candidate.v').write_bytes(candidate)
            if gold!=candidate and formal:
                yos(d,f'''read_verilog gold.v
proc
rename {top} gold
read_verilog candidate.v
proc
rename {top} gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0''')
            result=yos(d,f'''read_verilog candidate.v
synth -top {top} -noabc
{abc}
clean
write_verilog -noattr -noexpr mapped.v
write_json post.json''')
            design=json.loads((d/'post.json').read_text())['modules'][top]
            r['area']=round(sum(areas()[g['type']] for g in design['cells'].values()),6)
            if measure_sta:
                (d/'sta.tcl').write_text(f'''read_liberty cells.lib
read_verilog mapped.v
link_design {top}
create_clock -name virtual -period 2.0
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_worst_slack -max -digits 6
exit
''')
                sta=run(d,['sta','-no_init','-exit','sta.tcl'])
                r['warning']=len(re.findall('Warning:',sta))
                r['slack']=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',sta)[-1])
            r['ok']=formal or gold==candidate
    except (ValueError,KeyError,IndexError,subprocess.SubprocessError) as e:
        r['error']=str(e)[-120:]
    r['cpu']=round(cpu()-begin,4)
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument('dev',type=Path)
    p.add_argument('result',type=Path)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--no-proof',action='store_true')
    p.add_argument('--no-sta',action='store_true')
    args=p.parse_args()
    seen=json.loads(args.result.read_text()) if args.result.exists() else {}
    for f in args.inputs:
        top=re.sub(r'_\d+$','',f.stem)
        gold=Path(args.dev,top+'.v').read_bytes()
        if top not in seen:seen[top]=diagnostic(gold,gold,top,not args.no_sta)
        r=diagnostic(gold,f.read_bytes(),top,not args.no_sta,formal=not args.no_proof)
        seen[f.stem]=r
        args.result.write_text(json.dumps(seen,indent=2))
        print(f.stem,seen[top].get('area'),r.get('area'),r.get('slack'),r.get('error'),flush=True)
if __name__=='__main__':main()
