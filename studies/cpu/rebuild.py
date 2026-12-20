import subprocess,json,re,os,sys
from pathlib import Path
KIT=Path(__file__).resolve().parent
PLAN=json.loads((KIT/'candidates.json').read_text())

def run(args,timeout=120):
    p=subprocess.run(args,capture_output=True,timeout=timeout)
    if p.returncode:
        raise ValueError(p.stderr.decode(errors='replace')[-700:])
    return p.stdout.decode(errors='replace')

def translate(name):
    c=PLAN[name]
    root=Path('raw')/c['repo']
    files=[root/p for p in c['units']]
    if files[-1].suffix=='.v':
        return files
    flags=['-DSYNTHESIS','--top='+c['top']]
    if c['repo']=='scr1':
        flags+=['-DSCR1_CFG_RV32IC_BASE','-I'+str(root/'src/includes')]
    if c['repo']=='rsd':
        flags+=['-DRSD_SYNTHESIS_DESIGN_COMPILER','-I'+str(root/'Processor/Src')]
    if c['repo']=='cvw':
        flags+=['-I'+str(root/'config/shared')]
        cfg=Path('front')/(name+'_config.sv')
        cfg.write_text('package trace_cfg; import cvw::*;\n'+
                       '\n'.join((root/p).read_text() for p in c['deps'][::2])+
                       '\nendpackage\n')
        top=Path('front')/(name+'_top.sv')
        src=files[-1].read_text().replace('parameter cvw_t P','parameter cvw_t P = trace_cfg::P')
        if name=='wally_subwordwrite':src=src.replace('parameter LLEN)','parameter LLEN = trace_cfg::P.LLEN)')
        top.write_text(src)
        files=[files[0],cfg,*files[1:-1],top]
    out=Path('front')/(name+'.v')
    out.write_text(run([os.getenv('SV2V','sv2v'),*flags,*map(str,files)]))
    return [out]

def front(name):
    c=PLAN[name]
    top=c['top']
    files=translate(name)
    inc=''
    if c['repo']=='ao486':inc='-Iraw/ao486/rtl/ao486 '
    if c['repo']=='SimpleCPU':inc='-Iraw/SimpleCPU/mips/mips-pipeline '
    if c['repo']=='e203_hbirdv2':inc='-Iraw/e203_hbirdv2/rtl/e203/core '
    s=f"read_verilog {inc}{' '.join(map(str,files))}\nhierarchy -check -top {top}\n"
    if name!=top:s+=f'rename {top} {name}\n'
    return s

def yosys(script,timeout=120):
    return run(['yosys','-Q','-T','-p',script],timeout)

def build(name):
    base=Path('build')/name
    start=front(name)
    Path('front',name+'.ys').write_text(start)
    raw=start+'proc -norom\nflatten\ncheck -assert\n'
    log=yosys(raw+f"""opt
check -assert
setundef -zero
opt_clean
write_verilog -noattr {base}.v
write_json {base}.json
synth -top {name} -noabc
aigmap
clean
check -assert
write_aiger -symbols {base}.aig
write_aiger -ascii -symbols {base}.aag
""")
    rtl=base.with_suffix('.v').read_text()
    mod=json.loads(base.with_suffix('.json').read_text())['modules'][name]
    for port,desc in mod['ports'].items():
        if (not re.fullmatch(r'[a-zA-Z_]\w*',port) or desc['direction'] not in ['input','output']
            or desc.get('offset') or desc.get('upto') or desc.get('signed')):
            return 'unsupported port'
        if re.fullmatch(r'((i|o)_)?(clk|clock)(_[ion])?',port,re.I):
            return 'clock port'
    lines=base.with_suffix('.aag').read_text().splitlines()
    _,_,i,l,o,a=map(int,['0',*lines[0].split()[1:]])
    if l:return 'state'
    if i>1024 or o>1024 or a<128 or a>24000:return 'size'
    if max(len(p['bits']) for p in mod['ports'].values() if p['direction']=='input')<16:
        return 'narrow inputs'
    if re.search(r"\d+'[bho][01a-fA-F_]*[xXzZ]",rtl):return 'undefined literal'
    for k,n,d in [('i',i,'input'),('o',o,'output')]:
        syms={x.split(' ',1)[0]:x.split(' ',1)[1] for x in lines if x.startswith(k)}
        expected={key+(f'[{j}]' if len(p['bits'])>1 else '') for key,p in mod['ports'].items()
                  if p['direction']==d for j in range(len(p['bits']))}
        if {k+str(j) for j in range(n)}!=set(syms) or set(syms.values())!=expected:
            return 'port symbols'
    try:
        proof=yosys(raw+f"""rename {name} before
read_verilog {base}.v
proc -norom
rename {name} after
miter -equiv -flatten before after miter
hierarchy -top miter
clean
check -assert
sat -enable_undef -set-def-inputs -prove trigger 0 -verify -show-inputs -show-outputs
""",240)
    except ValueError as e:
        if 'proof did fail' in str(e):return 'SAT mismatch or reachable X'
        raise
    if 'SAT proof finished - no model found: SUCCESS!' not in proof:raise RuntimeError(name)
    Path('proofs',name+'.txt').write_text(proof[proof.rindex('Executing SAT pass'):])
    return 'eligible'

from hashlib import sha256
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import argparse
import shutil
if __package__:
    from .fingerprint import fingerprint
else:
    from fingerprint import fingerprint


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def acquire(offline=False, jobs=1):
    spec=json.loads((KIT/'sources.json').read_text())
    tasks=[]
    for repo,c in spec.items():
        for rel,checksum in c['files'].items():
            path=Path('raw',repo,rel)
            url=f"https://raw.githubusercontent.com/{c['origin']}/{c['commit']}/{rel}"
            tasks.append((path,url,checksum))

    def fetch(task):
        path,url,checksum=task
        if not path.is_file() and not offline:
            for attempt in range(3):
                try:
                    with urlopen(url,timeout=30) as response:
                        data=response.read(1024*1024)
                    break
                except OSError:
                    if attempt==2:raise
            if sha256(data).hexdigest()!=checksum:raise ValueError(url)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        if digest(path)!=checksum:raise ValueError(path)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(fetch,tasks))


def classify(reasons):
    """Deduplicate by lineage, included top-level source, signatures and file bytes."""
    accepted={}
    excluded={}
    seen={key:{} for key in ['tree','sim','sha256']}
    for label,rec in json.loads((KIT/'prior.json').read_text()).items():
        for key in seen:
            if key in rec:seen[key][rec[key]]=label
    for n in sorted(PLAN):
        c=PLAN[n]
        if reasons[n]!='eligible':
            excluded[n]=reasons[n]
            continue
        source=c['units'][-1]
        outer=[k for k,v in PLAN.items() if k!=n and c['repo']==v['repo'] and
               source in v['units'][:-1] and reasons[k]=='eligible']
        if outer:
            excluded[n]='nested in '+sorted(outer)[0]
            continue
        base=Path('build')/n
        sig=fingerprint(base.with_suffix('.aag').read_text())
        sig['sha256']=digest(Path('raw',c['repo'],source))
        dup=[f'{key} matches {seen[key][v]}' for key,v in sig.items() if v in seen[key]]
        if dup:
            excluded[n]=dup[0]
            continue
        for key,v in sig.items():seen[key][v]=n
        accepted[n]={'repo':c['repo'],'fingerprint':sig,
                     'files':{ext:digest(base.with_suffix('.'+ext)) for ext in ['v','json','aig','aag']},
                     'front':digest(Path('front',n+'.ys'))}
    return {'accepted':accepted,'excluded':excluded}


def validate_tools():
    if run(['yosys','-V']).strip()!='Yosys 0.33 (git sha1 2584903a060)':
        raise ValueError('Use Yosys 0.33 (git 2584903a060)')
    sv2v=shutil.which(os.getenv('SV2V','sv2v'))
    if not sv2v or digest(Path(sv2v))!='b80a8ac6212aa72a196d9d6129cda35f16dbfa799ec61848c46321f845b6b635':
        raise ValueError('Expected pinned sv2v v0.0.13 Linux binary')


def export(locked):
    out=Path('designs')
    out.mkdir(exist_ok=True)
    if any(f.stem not in locked['accepted'] for f in out.iterdir()):
        raise ValueError('Unexpected file in designs')
    for name in locked['accepted']:
        for ext in ('v','json','aag','aig'):
            shutil.copyfile(Path('build',name+'.'+ext),out/(name+'.'+ext))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Rebuild the fixed combinational CPU cohort in the current directory.')
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--fetch-only',action='store_true')
    parser.add_argument('--jobs',type=int,choices=(1,2),default=1)
    opts=parser.parse_args()
    acquire(opts.offline,opts.jobs)
    if opts.fetch_only:sys.exit(0)
    validate_tools()
    for p in ['front','build','proofs']:Path(p).mkdir(exist_ok=True)
    locked=json.loads((KIT/'lock.json').read_text())
    with ThreadPoolExecutor(opts.jobs) as workers:
        reasons=dict(zip(PLAN,workers.map(build,PLAN)))
    actual=classify(reasons)
    if actual!=locked:
        raise ValueError('Cohort reconstruction mismatch: '+str([n for n in PLAN if any(
            locked[k].get(n)!=actual[k].get(n) for k in actual)]))
    export(locked)
    print(len(locked['accepted']),'locked designs reproduced')
