"""Assemble only checked, named safetensors and public machine-readable records.

Use the frozen processor store as the deployment inventory. A second,
independent check reopens the two training runs, checks optimizer progress
and recomputes both integer models before copying any bytes. No checkpoint,
raw task, process log, library, source RTL or executable is distributed.
"""
from pathlib import Path
from functools import reduce
from operator import mul
import argparse,hashlib,json,math,re


def check(v,message):
    if not v:raise ValueError(message)


def sha(b):return hashlib.sha256(b).hexdigest()


def raw(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def data(path):
    check(path.is_file() and not path.is_symlink(),'expected ordinary file')
    return path.read_bytes()


FILES={
    'mapper':('quotient_models','decoded','initial',15585,1024,768),
    'editor':('dwriters','late','editor_init',153276,4963,624)}
POLICIES=['mapper','initial','editor','editor_init','cut','greedy','size',
          'flow','global','baseline','nearest','phase']
INPUTS=('closed_offer.py','closed_packet_test.py','closed_packet.py','closed_rank.py','closed_template.py','closed_mount.py',
        'closed_tree.py','closed_control.py','closed_flow.cpp','closed_writer.py',
        'closed_terminal.py','closed_quotient.py','closed_potential.py','closed_draw.py',
        'closed_constructor.py','closed_assignment.py','closed_rebind.py','closed_provider.py',
        'closed_modelcheck.py','closed_release.py','closed_train.sh','closed_PACKET.md')
EXPECTED={'manifest.json','library.json'}|{
    f for k,(_,_,initial,*_) in FILES.items()
    for f in (k+'.safetensors',initial+'.safetensors',k+'.fp32.safetensors',k+'.training.json')}


def check_strings(value):
    if isinstance(value,(list,tuple)):
        for v in value:check_strings(v)
    elif isinstance(value,dict):
        for k,v in value.items():
            check_strings(k)
            check_strings(v)
    elif isinstance(value,str):
        check('/' not in value and '\\' not in value and '@' not in value and
              '\n' not in value and '\0' not in value,'unexpected metadata')
    elif isinstance(value,float):check(math.isfinite(value),'nonfinite metadata')
    else:check(value is None or type(value) in (bool,int),'invalid metadata')


def inspect_tensor(b):
    # Independent, read-only shape check. Tensor contents are loaded with
    # safetensors by the training and deployment checks.
    n=int.from_bytes(b[:8],'little')
    check(16<n<=min(512000,len(b)-8),'invalid tensor header')
    header=json.loads(b[8:8+n])
    meta=header.pop('__metadata__')
    check(set(meta)=={'description'},'unrecognized metadata')
    description=json.loads(meta['description'])
    check_strings(description)
    total=0
    ranges=[]
    for key,t in header.items():
        check(re.fullmatch(r'[A-Za-z0-9_.]+',key) and
              set(t)=={'shape','dtype','data_offsets'},'invalid tensor name or layout')
        shape=t['shape']
        check(all(type(x) is int and 0<=x<=500000 for x in shape),'shape')
        number=reduce(mul,shape,1)
        unit={'F32':4,'I8':1,'I64':8,'I32':4,'BOOL':1}[t['dtype']]
        left,right=t['data_offsets']
        check(right-left==unit*number,'payload length')
        ranges.append((left,right))
        total+=number
    offset=0
    for left,right in sorted(ranges):
        check(offset==left,'unaccounted payload')
        offset=right
    check(8+n+offset==len(b),'changed tensor payload')
    return description,total


def verify_files(files):
    check(set(files)==EXPECTED,'unexpected inventory')
    manifest=json.loads(files['manifest.json'])
    check_strings(manifest)
    check(manifest['format']=='closed-word-1' and manifest['modes']==POLICIES and
          set(manifest['models'])=={'editor','editor_init','mapper','initial'},'deployment modes')
    library=files['library.json']
    check(sha(library)==manifest['library'],'library mismatch')
    bank=json.loads(library)
    check_strings(bank)
    check(bank['source']==manifest['source'] and bank['parents']==1024 and
          bank['hand']==3 and 3<=len(bank['entries'])<=1024,'template identity')
    summaries={}
    for k,(_,mode,init,params,examples,steps) in FILES.items():
        run=json.loads(files[k+'.training.json'])
        check_strings(run)
        config=run['config']
        check(config['mode']==mode and config['epochs']==12 and config['seed']==manifest['seed'] and
              config['examples']==examples and run['trace']['updates']==steps,'training recipe')
        check(set(run['files'])=={'initial.safetensors','net.safetensors','net.int8.safetensors'},
              'launch artifacts')
        for source,name,epoch,fmt in (
            ('initial',init,0,'fp32'),('net',k+'.fp32',12,'fp32'),('net.int8',k,12,'int8')):
            b=files[name+'.safetensors']
            header,count=inspect_tensor(b)
            check(sha(b)==run['files'][source+'.safetensors'] and
                  header['config']==config and header['epoch']==epoch and
                  header['format']==fmt,'weight identity')
            if name in manifest['models']:check(sha(b)==manifest['models'][name],'deployment digest')
            if fmt=='fp32':check(count==params,'parameter count')
        summaries[k]=dict(parameters=params,examples=examples,mode=mode,updates=steps)
    return summaries


def inputs():
    return {k:sha(data(Path(__file__).with_name(k))) for k in INPUTS}


def inspect_store(out,expected=None):
    check(out.is_dir() and not out.is_symlink() and
          {p.name for p in out.iterdir()}==EXPECTED|{'release.json'},'unlisted file in release')
    files={k:data(out/k) for k in EXPECTED}
    summary=verify_files(files)
    payload=data(out/'release.json')
    record=json.loads(payload)
    check(expected is None or sha(payload)==expected,'different release')
    check(record['files']=={k:sha(b) for k,b in files.items()} and
          record['models']==summary and record['source']==inputs(),'broken release link')
    check_strings(record)
    print('release',sha(payload),'manifest',sha(files['manifest.json']),
          'bytes',sum(map(len,files.values()))+len(payload),'files',len(files)+1,flush=True)
    return sha(payload)


def build(a):
    import closed_rank as worker
    import closed_modelcheck as audit
    audit.freeze()
    store=a.store
    files={k:data(store/k) for k in ('manifest.json','library.json')}
    manifest=json.loads(files['manifest.json'])
    check(sha(files['manifest.json'])==a.manifest and manifest['core']==worker.code(),
          'unchecked training engine')
    evidence={}
    seed=manifest['seed']
    for k,(group,mode,init,params,examples,steps) in FILES.items():
        path=a.training/group/(mode+'-'+str(seed))
        _,proof=audit.one(path)
        check(proof['verified_layers']>0 and proof['seed']==seed and proof['updates']==steps and
              proof['parents_or_states']==examples,'incomplete checkpoint')
        evidence[k]=proof
        for key in (k,init):
            f=key+'.safetensors'
            files[f]=data(store/f)
        files[k+'.fp32.safetensors']=data(path/'net.safetensors')
        files[k+'.training.json']=data(path/'training.json')
        print('verified',k,params,steps,proof['verified_layers'],flush=True)
    summary=verify_files(files)
    record=dict(format='closed-functions-public-1',models=summary,verified=evidence,
                files={k:sha(b) for k,b in files.items()},source=inputs(),seed=seed,
                evidence_scope='synthetic development and processor proposal only')
    check_strings(record)
    files['release.json']=raw(record)+b'\n'
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    check(not out.is_symlink() and all(f.name in files for f in out.iterdir()),'non-release content')
    for k,b in files.items():
        f=out/k
        if f.exists():check(data(f)==b,'release already frozen')
        else:
            with f.open('xb') as g:g.write(b)
    inspect_store(out,sha(files['release.json']))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--training',type=Path)
    ap.add_argument('--store',type=Path)
    ap.add_argument('--manifest')
    ap.add_argument('--check')
    a=ap.parse_args()
    if a.check:
        check(not (a.training or a.store or a.manifest),'choose one operation')
        inspect_store(a.out,a.check)
    else:
        check(a.training and a.store and a.manifest,'supply training, store and manifest')
        build(a)

