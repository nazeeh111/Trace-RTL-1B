"""Reconstruct evaluation inputs locally from authenticated source hashes.

Only revisions and project paths in the committed manifest are supported.
Never put this output directory under source control.
"""
from qualification import (ROOT,Path,require,save,pretty,read,sha,raw,elaborate,tools,
                           argparse,re,time,subprocess,bounds,cpu,MAX_SIZE,IDENT,fingerprint,
                           yosys,os,sys,shutil)
from urllib.request import urlopen
import tempfile

STUDIES=ROOT.parent
ROSTER=read(ROOT/'roster.json')
PATTERN='[a-zA-Z0-9_./+-]+'
URL='https://raw.githubusercontent.com/'
MAX_AUX=2*MAX_SIZE


def checked(rel):
    require(re.fullmatch(PATTERN,rel) and not rel.startswith('/') and
            rel==Path(rel).as_posix() and '..' not in Path(rel).parts,'unsafe path')
    return rel


def acquire(root,spec,online):
    repos={item['project']:item['commit'] for item in ROSTER}
    require(len(repos)==8 and all(repos[x['project']]==x['commit'] for x in ROSTER),'revisions')
    for repo,info in spec.items():
        require(repo in repos and info['review'] and info['license'],'unreviewed source')
        prefix=URL+repo+'/'+repos[repo]+'/'
        for name,h in info['files'].items():
            f=root/'raw'/repo/checked(name)
            require(f.resolve().is_relative_to(root.resolve()) and not f.is_symlink(),'local storage')
            if not f.exists():
                require(online,'missing local source')
                with urlopen(prefix+name,timeout=90) as resp:data=resp.read(MAX_AUX+1)
                require(0<len(data)<=MAX_AUX and sha(data)==h,'unexpected source')
                f.parent.mkdir(parents=True,exist_ok=True)
                with f.open('xb') as out:out.write(data)
            require(f.stat().st_size<=MAX_AUX and sha(f.read_bytes())==h,'local source mismatch')


def name(index,row):
    return 'extra%02d_'%(index+1)+re.sub('[^a-zA-Z0-9_]','_',Path(row['file']).stem)


def front(sv,work,inputs,info,item,config):
    top=config['top']
    require(IDENT.fullmatch(top),'top')
    files=config.get('units',[])+[item['file']]
    includes=config.get('include',[])
    deps=config.get('support',[])
    require(len(set(files+deps))==len(files)+len(deps),'repeated source')
    require(all(checked(path) for path in includes),'includes')
    for rel in files+deps:
        source=inputs/checked(rel)
        require(rel in info['files'] and source.is_file(),'unreviewed dependency')
        data=source.read_bytes()
        require(sha(data)==info['files'][rel],'changed source')
        if rel==item['file']:require(item['bytes']==len(data),'wrong roster size')
        target=work/rel
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(data)
    if config.get('sv',item['file'].endswith('.sv')):
        cmd=[str(sv),'-DSYNTHESIS','--top='+top,*['-I'+p for p in includes],*files]
        try:
            # This GHC build otherwise starts one runtime thread per host
            # core and exhausts the process address-space budget at startup.
            env=dict(os.environ,GHCRTS='-N1 -M1024m')
            proc=subprocess.run(cmd,cwd=work,capture_output=True,timeout=1800,
                                env=env,preexec_fn=bounds)
        except subprocess.TimeoutExpired as exc:raise ValueError('translation wall limit') from exc
        (work/'sv2v.txt').write_bytes(proc.stderr)
        require(proc.returncode==0 and proc.stdout,'translation failed')
        require(len(proc.stdout)<=MAX_AUX,'translation size')
        (work/'fixed.v').write_bytes(proc.stdout)
        unit='fixed.v'
        includes=[]
        evidence=dict(translation=sha(proc.stdout),engine='sv2v')
    else:
        require(len(files)==1,'direct unit')
        unit=item['file']
        evidence=dict(translation=sha((work/unit).read_bytes()),engine='verilog')
    evidence.update(elaborate(work,top,unit,includes))
    return evidence


def prior(root,params):
    # Rebuild fingerprints of the extra locked RTL-OPT default instances.
    # Signatures of the first two panels are already checked in.
    earlier=read(STUDIES/'cpu'/'prior.json')
    seen={}
    for key,ident in earlier.items():
        for k,v in ident.items():seen.setdefault(('raw' if k=='sha256' else k,v),key)
    frozen=read(STUDIES/'cpu'/'lock.json')['accepted']
    for key,rec in frozen.items():
        for k,v in rec['fingerprint'].items():seen.setdefault(('raw' if k=='sha256' else k,v),key)
    for f in ('cpu-cases.json','parameter-cases.json'):
        for case in read(STUDIES/f):
            for k in ('sha256','source_sha256'):
                if k in case:seen.setdefault(('raw',case[k]),case['id'])
    out={}
    for row in read(STUDIES/'parameter-cases.json'):
        top=row['top']
        require(IDENT.fullmatch(top),'top')
        src=params/row['file']
        require(sha(src.read_bytes())==row['sha256'],'rebuild the default parameter panel first')
        folder=root/'prior'/row['id']
        folder.mkdir(exist_ok=True,parents=True)
        (folder/'spec.v').write_bytes(src.read_bytes())
        yosys(folder,'fingerprint',f'''read_verilog -noautowire spec.v
hierarchy -check -top {top}
synth -top {top} -noabc
aigmap
clean
check -assert
write_aiger -ascii -symbols logic.aag
''')
        sig=fingerprint((folder/'logic.aag').read_text())
        for k,v in sig.items():seen.setdefault((k,v),row['id'])
        out[row['id']]=sig
    save(root/'additional.json',out)
    return seen


def identity(index,item,key,info,options):
    cfg=options.get(key)
    files={}
    if cfg and 'exclude' not in cfg:
        for path in [item['file'],*cfg.get('units',[]),*cfg.get('support',[])]:
            files[path]=info[item['project']]['files'][path]
    source=b''.join(p.read_bytes() for p in (Path(__file__),ROOT/'qualification.py',
                    STUDIES/'cpu'/'fingerprint.py'))
    return dict(id=key,index=index,roster=sha(raw(item)),plan=sha((ROOT/'plan.json').read_bytes()),
                recipe=sha(raw([cfg,files])),frontend=sha(source))


def gather(root,sv,info,options,ids):
    for index,item in enumerate(ROSTER):
        key=name(index,item)
        if ids and index not in ids:continue
        folder=root/'screen'/key
        folder.mkdir(exist_ok=True,parents=True)
        stamp=identity(index,item,key,info,options)
        report=folder/'report.json'
        if report.exists():
            require(read(report)['stamp']==stamp,'wrong checkpoint')
            print('resuming',key)
            continue
        start=cpu()
        wall=time.monotonic()
        if item['bytes']>MAX_SIZE:
            result=dict(reason='source size')
        else:
            cfg=options[key]
            if 'exclude' in cfg:
                result=dict(reason=cfg['exclude'])
            else:
                repo=item['project']
                inputs=root/'raw'/repo
                try:
                    first=front(sv,folder,inputs,info[repo],item,cfg)
                    with tempfile.TemporaryDirectory(dir=folder) as path:
                        second=front(sv,Path(path),inputs,info[repo],item,cfg)
                    require(first==second,'front-end disagreement')
                    result=dict(proof=first)
                except ValueError as exc:
                    result=dict(reason=str(exc))
        cost=dict(cpu=cpu()-start,wall=time.monotonic()-wall)
        save(report,dict(stamp=stamp,result=result,cost=cost))
        print('screened',key,result.get('reason','proof'),round(cost['cpu'],3),flush=True)


def summarize(root,seen,info,options):
    table=[]
    cases=[]
    destination=root/'inputs'
    destination.mkdir(exist_ok=True)
    for index,item in enumerate(ROSTER):
        key=name(index,item)
        folder=root/'screen'/key
        record=read(folder/'report.json')
        stamp=identity(index,item,key,info,options)
        require(stamp==record['stamp'],'wrong cohort')
        result=record['result']
        rec=dict(stamp=stamp,**result)
        if 'proof' in result:
            ev=result['proof']
            repo=item['project']
            source=info[repo]['files'][item['file']]
            keys=[('raw',source),('raw',ev['translation']),('raw',ev['sha256']),*ev['signature'].items()]
            common={k:seen[k,v] for k,v in keys if (k,v) in seen}
            src=(folder/'shell.v').read_bytes()
            require(ev['sha256']==sha(src) and ev['sat'] and ev['defined'],'invalid shell')
            if common:
                rec.update(reason='duplicate screen',matches=common)
            else:
                target=destination/(key+'.v')
                if not target.is_file():target.write_bytes(src)
                require(target.read_bytes()==src,'conflicting input')
                cases.append(dict(id=key,benchmark=True,family=Path(item['file']).stem,
                                  repository=repo,group=item['group'],file='inputs/'+target.name,
                                  source_sha256=source,**{k:ev[k] for k in
                                  ('top','sha256','input_bits','output_bits','aig_and')}))
            for k,v in keys:seen.setdefault(('raw' if k=='sha256' else k,v),key)
        table.append(rec)
    save(root/'cases.json',cases)
    save(root/'eligibility.json',table)
    print('eligible',len(cases),'of',len(table))
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--sv2v',default='sv2v')
    parser.add_argument('--params',type=Path)
    parser.add_argument('--only',nargs='+',type=int)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args()
    root=args.root.resolve()
    require(not root.is_relative_to(STUDIES.parent),'use a private output directory')
    root.mkdir(exist_ok=True,parents=True)
    sv=tools(shutil.which(args.sv2v) or args.sv2v)
    require((ROOT/'plan.json').is_file(),'missing comparison plan')
    info=read(ROOT/'sources.json')
    options=read(ROOT/'units.json')
    require(set(options)=={name(j,r) for j,r in enumerate(ROSTER) if r['bytes']<=MAX_SIZE},
            'unaccounted candidate')
    require(not(args.summarize and args.only),'summarize the full panel')
    require(all(checked(repo)==repo and repo in {row['project'] for row in ROSTER} for repo in info),'repository')
    acquire(root,info,args.fetch)
    if args.prepare:return
    gather(root,sv,info,options,args.only)
    if args.summarize:
        require(args.params,'parameterized RTL-OPT controls')
        seen=prior(root,args.params)
        summarize(root,seen,info,options)
        for filename in ('additional.json','eligibility.json','cases.json'):
            if (ROOT/filename).exists():
                require(read(ROOT/filename)==read(root/filename),'screening changed '+filename)


if __name__=='__main__':main()
