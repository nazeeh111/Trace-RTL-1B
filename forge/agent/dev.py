"""Local development only. run one named profile against one or more development circuits."""
import concurrent.futures,sys,pathlib,time,subprocess,re,os,tempfile,json,resource,hashlib,datetime,shutil
P=pathlib.Path
HERE=P(__file__).resolve().parent
def command(cmd,d,limit):
    t=time.monotonic()
    p=subprocess.Popen(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        text,_=p.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,9)
        p.wait()
        raise RuntimeError('timeout')
    if p.returncode:
        raise RuntimeError(text.decode(errors='replace')[-350:])
    return text.decode(errors='replace'), time.monotonic()-t
def one(job):
    f,k,verify,eqy=job
    n=f.stem
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_$]*',n):raise ValueError('invalid top')
    row=dict(name=n,variant=k,src=hashlib.sha256(f.read_bytes()).hexdigest())
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            d=P(tmp)
            shutil.copy(f,d/'gold.v')
            lib=P(os.environ['LIB']).resolve()
            def local(a,b):
                try:os.link(a,b)
                except OSError:shutil.copyfile(a,b)
            local(lib,d/'cells.lib')
            for name in ['tech','macro']:
                local(lib.parent/f'NangateOpenCellLibrary.{name}.lef',d/(name+'.lef'))
            if k=='base':shutil.copy(d/'gold.v',d/'gate.v')
            else:
                start=resource.getrusage(resource.RUSAGE_CHILDREN)
                _,row['infer']=command([sys.executable,str(HERE/'rewrite.py'),'gold.v',n,'gate.v','--variant',k],d,31)
                end=resource.getrusage(resource.RUSAGE_CHILDREN)
                row['infer_cpu']=end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime
            row['sha']=hashlib.sha256((d/'gate.v').read_bytes()).hexdigest()
            row['bytes']=(d/'gate.v').stat().st_size
            maplog,row['map']=command(['yosys','-p',f"""read_verilog gate.v
synth -top {n} -noabc
abc -liberty cells.lib
clean
read_liberty -lib -ignore_miss_func cells.lib
check -assert
stat -liberty cells.lib
write_verilog -noexpr -noattr mapped.v"""],d,60)
            if 'Area for cell type' in maplog:raise ValueError('incomplete')
            row['area']=float(re.findall(r"Chip area for module .*?: ([\d.]+)",maplog)[-1])
            (d/'sta.tcl').write_text(f"""read_lef tech.lef
read_lef macro.lef
read_liberty cells.lib
read_verilog mapped.v
link_design {n}
create_clock -name virtual -period 2
set_input_delay -clock virtual 0.1 [all_inputs]
set_output_delay -clock virtual 0.1 [all_outputs]
set_input_transition 0.05 [all_inputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 6
report_worst_slack -max -digits 6
""")
            sta,row['sta']=command(['openroad','-no_init','-threads','1','-exit','sta.tcl'],d,30)
            if 'Error' in sta:raise ValueError(sta[-350:])
            if 'Warning' in sta:row['warnings']=[x.strip() for x in sta.splitlines() if 'Warning' in x][:4]
            row['slack']=float(re.findall(r'worst slack(?: max)?\s+(-?[\d.]+)',sta)[-1])
            if verify and row['src']!=row['sha']:
                proof,row['verify']=command(['yosys','-p',f"""read_verilog gold.v
proc
rename {n} gold
read_verilog gate.v
proc
rename {n} gate
miter -equiv -flatten gold gate miter
prep -top miter
sat -verify -prove trigger 0 -show-inputs -show-outputs"""],d,18)
                if 'SAT proof finished - no model found: SUCCESS!' not in proof:raise ValueError('unverified')
                row['sat']=True
                if eqy:
                    (d/'check.eqy').write_text(f"""[gold]
read_verilog gold.v
prep -top {n}
[gate]
read_verilog gate.v
prep -top {n}
[collect *]
group *
[strategy proof]
use sat
depth 1
""")
                    _,row['eqy_seconds']=command(['eqy','-j','1','-f','check.eqy'],d,24)
                    row['eqy']=(d/'check/PASS').is_file()
                    if not row['eqy']:raise ValueError('missing EQY pass')
    except Exception as e:row['error']='timeout' if str(e)=='timeout' else type(e).__name__
    print(n,k,row.get('area'),row.get('slack'),row.get('error',''),flush=True)
    return row
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('profile')
    ap.add_argument('variants')
    ap.add_argument('names',nargs='*')
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--eqy',action='store_true')
    ap.add_argument('--dir',type=P,action='append')
    args=ap.parse_args()
    dirs=args.dir or [HERE.parent/folder/'designs' for folder in ['cpuset','realbench']]
    files=sorted(f.resolve() for folder in dirs for f in folder.glob('*.v') if not args.names or f.stem in args.names)
    assert files
    todo=[(f,k,args.verify or args.eqy,args.eqy) for k in args.variants.split(',') for f in files]
    start=time.monotonic()
    t0=datetime.datetime.now(datetime.timezone.utc).isoformat()
    with concurrent.futures.ProcessPoolExecutor(2) as pool,(HERE/(args.profile+'.jsonl')).open('w') as out:
        for r in pool.map(one,todo):
            print(json.dumps(r),file=out,flush=True)
    rr=resource.getrusage(resource.RUSAGE_CHILDREN)
    with (HERE/'cost.jsonl').open('a') as g:
        print(json.dumps(dict(profile=args.profile,start=t0,wall=time.monotonic()-start,cpu=rr.ru_stime+rr.ru_utime,peak_kib=rr.ru_maxrss,count=len(todo))),file=g)
if __name__=='__main__':main()
