"""Rebuild the synthetic study using archived per-graph implementation costs.

This re-creates all specifications and training data in an empty scratch
directory, checks BDDs, retrains every model, then reproduces the actions
and numerical summaries. Use the full synthesis instructions in README.md
to re-measure costs. The default reenacts no processor case.
"""
from bundle import Path,require,sha,canonical,feed,verify,argparse
import os
import resource
import subprocess
import sys
import time


S=Path(__file__).resolve().parent


def usage():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime


def run(a):
    bundle=a.bundle.resolve()
    scratch=a.scratch.resolve()
    verify(bundle)
    require(not scratch.exists() or not any(scratch.iterdir()),'use empty scratch')
    scratch.mkdir(parents=True,exist_ok=True)
    bank=a.bank.resolve() if a.bank else scratch/'bank.json.gz'
    folder=scratch/'final'
    pair=scratch/'switch'
    py=sys.executable
    env=dict(os.environ,TMPDIR=str(scratch),TRACE_APPROX=str(scratch/'_approx.so'),
            PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    env['PYTHONPATH']=os.pathsep.join([str(S),str(S.parent/'whole'),env.get('PYTHONPATH','')])
    steps={}
    weights={}
    def execute(key,command):
        wall=time.monotonic()
        before=usage()
        log=scratch/(key+'.log')
        print('starting',key,flush=True)
        with log.open('wb') as f:
            rc=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env)
        require(rc.returncode==0,'step '+key+' failed, inspect '+str(log))
        steps[key]=dict(cpu=round(usage()-before,3),wall=round(time.monotonic()-wall,3))
        print('verified',key,steps[key],flush=True)
    def stage(name):
        execute(name,['bash',S/'reproduce.sh',bank,scratch,name])
    def exact(relative,test):
        path=bundle/relative
        if path.name.endswith('.json.gz'):require(feed(path)==feed(test),'different '+relative)
        else:require(path.read_bytes()==test.read_bytes(),'different '+relative)
    def check_weights(src,dest):
        for file in sorted((bundle/src).glob('*.safetensors')):
            rel=src+'/'+file.name
            exact(rel,dest/file.name)
            weights[file.name]=sha(file.read_bytes())
    for name in ('bank','build','checks'):stage(name)
    ledger=bundle/'ledger.json.gz'
    execute('import',[py,S/'ledger.py','restore',bank,scratch,ledger,'--proof'])
    execute('export',[py,S/'ledger.py','export',bank,scratch,scratch/'roundtrip.json.gz'])
    exact('ledger.json.gz',scratch/'roundtrip.json.gz')
    exact('fixed.json',scratch/'fixed.json')
    for name in ('predict','correlate'):stage(name)
    check_weights('weights',folder)
    if (bundle/'switch').is_dir():
        execute('counterfactual_models',[py,S/'switch_model.py',bank,
                scratch/'train.sqlite',scratch/'dev.sqlite',scratch/'cache.sqlite',folder,pair,
                '--limit','160','--dev-limit','36'])
        check_weights('switch',pair)
    if (bundle/'matched').is_dir():
        matched=scratch/'matched'
        execute('control_checks',[py,S/'control_tests.py'])
        execute('aligned_controls',[py,S/'matched_controls.py',bank,scratch,matched])
        check_weights('matched',matched)
        exact('matched/alignment.json',matched/'alignment.json')
    execute('actions',[py,S/'evidence.py',bank,scratch,scratch/'summary','--fresh'])
    for name in ('analysis.json','evidence.json.gz'):exact(name,scratch/'summary'/name)
    if (bundle/'example').is_dir():
        execute('example',[py,S/'sample_rtl.py',bank,ledger,scratch/'example','--remap'])
        for name in ('proposal.v','reference.v','testbench.sv','specification.json'):
            exact('example/'+name,scratch/'example'/name)
    if a.extended:
        execute('interface',[py,S/'interface_check.py','--bank',bank,'--ledger',ledger,
                         '--weights',folder,'--fixed',scratch/'fixed.json'])
        if (bundle/'dense.json.gz').is_file():
            execute('diagnostic',[py,S/'dense_audit.py',bank,scratch,bundle/'dense.json.gz','--check'])
        if (bundle/'deadlines.json.gz').is_file():
            execute('deadlines',[py,S/'deadlines.py',bank,scratch,bundle/'deadlines.json.gz','--check'])
        if (bundle/'crossed.json.gz').is_file():
            execute('crossed',[py,S/'crossed.py',bank,folder,scratch/'crossed',
                        '--replay',bundle/'crossed.json.gz'])
        if (bundle/'transport.json.gz').is_file():
            execute('transport',[py,S/'transport_trial.py',bank,folder,scratch/'fixed.json',
                        scratch/'transport','--replay',bundle/'transport.json.gz'])
        if (bundle/'hybrid.json.gz').is_file():
            execute('hybrid',[py,S/'hybrid_trial.py',bank,folder,scratch/'fixed.json',
                        scratch/'hybrid','--replay',bundle/'hybrid.json.gz'])
        if (bundle/'completion').is_dir():
            tables=bundle/'completion'
            for name in ('original','hybrid'):
                execute('panels_'+name,[py,S/'complete_panels.py',name,bank,ledger,
                        scratch/'completion','--hybrid',bundle/'hybrid.json.gz',
                        '--replay',tables/(name+'.json.gz')])
            execute('assignment',[py,S/'assignment.py',bank,ledger,bundle/'hybrid.json.gz',
                       folder,matched,tables,tables/'assignment.json.gz','--check'])
            execute('deadline_transfer',[py,S/'deadline_transfer.py',bank,folder,matched,tables,
                       tables/'deadline-transfer.json.gz','--check'])
        if (bundle/'factorial.json.gz').is_file():
            execute('factorial',[py,S/'factorial.py','replay',bank,folder,matched,
                       scratch/'fixed.json',bundle/'factorial.json.gz'])
        if (bundle/'switch').is_dir():
            for study in ('dense','transfer'):
                execute('paired_'+study,[py,S/'pair_trial.py',study,bank,folder,pair,
                         scratch/'fixed.json',scratch/'pair','--database',scratch/'fixed.sqlite',
                         '--replay',bundle/('paired-'+study+'.json.gz')])
    report=dict(steps=steps,weights=weights,ledger=sha(ledger.read_bytes()),extended=a.extended,
             evidence=sha((bundle/'evidence.json.gz').read_bytes()),
             child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (scratch/'cleanroom.json').write_bytes(canonical(report)+b'\n')
    print('verified all',len(weights),'checkpoints',len(steps),'stages',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('scratch',type=Path)
    p.add_argument('--bank',type=Path,help='optional existing training bank')
    p.add_argument('--extended',action='store_true')
    run(p.parse_args())

