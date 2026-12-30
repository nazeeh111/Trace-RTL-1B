"""Verify or install the compressed V4 updates. They require the V3 weights.

Hugging Face serves individual safetensor shards. GitHub serves the same
bytes in one deterministic ZIP per treatment. Verify before installation.
"""
import argparse,hashlib,json,os,re,shutil,tempfile,urllib.request,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
REPO='nazeeh111/Trace-RTL-1B'
TAG='trace-sparse-v4'
HF='https://huggingface.co/'+REPO+'/resolve/main/studies/outcomes/results/'
GH='https://github.com/'+REPO+'/releases/download/'+TAG+'/'
TREATMENTS={'full87':'consequence','sft87':'behavior','scr87':'shuffle',
            'cex87':'counterexample','imp87':'implementation'}
PARENT='8a9604d5eaaf0affbb2d86981c2a1242a41ff3886372aecec47a765ab1bb83f5'
BASE='dadc8b794627955e872513d7e9f51dfc2ce68d1325876f3c7908390e3013ed7d'
PARAMETERS=dict(experts=1216,per_expert=822400,shared=486606,active=1309006,
                  trainable=1000038400,total=1000525006)
MAX=16777216


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(data):return hashlib.sha256(data).hexdigest()


def raw(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def checksum(path):
    require(not path.is_symlink() and path.is_file(),'expected regular file')
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def inventory(root,arm):
    require(arm in TREATMENTS,'unknown treatment')
    folder=root/arm
    path=folder/'index.json'
    require(not root.is_symlink() and not folder.is_symlink() and not path.is_symlink()
       and 0<path.stat().st_size<1048576,'unsafe index')
    payload=path.read_bytes()
    obj=json.loads(payload)
    cfg=obj['settings']
    coverage=json.loads((folder/'coverage.json').read_bytes())
    counts=coverage['counts']
    job=json.loads((folder/'job.json').read_bytes())
    require(payload==raw(obj)+b'\n' and obj['kind']=='routed-postmap-delta-1' and
            obj['job']==sha(raw(cfg))==coverage['job'] and job==cfg and
            coverage['index']==sha(payload) and cfg['arm']==TREATMENTS[arm]
            and cfg['parent']==PARENT and cfg['base']==BASE and cfg['rank']==12 and
            obj['parameters']==PARAMETERS and cfg['epochs']==3,'wrong continuation')
    parts={}
    visits=[]
    for i,r in enumerate(obj['shards']):
        slots=r['experts']
        key=f'experts-{i:04d}.safetensors'
        require(r['part']==i and sorted(set(slots))==slots and
                all(type(u)==int and u//32==i for u in slots) and
                re.fullmatch('[0-9a-f]{64}',r['sha']),'noncanonical part')
        parts[key]=r['sha']
        visits+=slots
    require(len(parts)==38 and len(visits)==counts['adapted'] and
            counts['inherited']+counts['adapted']==1216 and
            counts['changed']==obj['updated'] and
            0<obj['updated']<=822400*len(visits) and
            0<obj['compressed_bytes']<128<<20,'shape or count')
    return parts,obj['compressed_bytes']


def pack(root,arm,output):
    """Recreate the GitHub ZIP byte for byte from installed inference data."""
    parts,size=inventory(root,arm)
    require(not output.is_symlink() and not output.exists(),'refuse to overwrite an archive')
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        tmp=Path(d)/output.name
        n=0
        with zipfile.ZipFile(tmp,mode='x',compression=zipfile.ZIP_STORED) as z:
            for name,h in parts.items():
                path=root/arm/name
                require(0<path.stat().st_size<MAX and checksum(path)==h,'incorrect input')
                b=path.read_bytes()
                require(sha(b)==h,'input changed')
                n+=len(b)
                info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
                info.create_system=3
                info.external_attr=0o100644<<16
                z.writestr(info,b)
        require(n==size,'wrong total size')
        os.link(tmp,output)
    return dict(index=checksum(root/arm/'index.json'),sha256=checksum(output),bytes=output.stat().st_size)



def contract(root,arm):
    table=json.loads((root/'archives.json').read_bytes())
    require(set(table)==set(TREATMENTS),'incomplete archive manifest')
    rec=table[arm]
    require(rec['index']==checksum(root/arm/'index.json') and
          re.fullmatch('[a-f0-9]{64}',rec['sha256']) and 0<rec['bytes']<129<<20,
          'release identity')
    return rec


def copy_checked(f,out,expected,cap):
    require(not out.is_symlink() and not out.exists(),'unsafe destination')
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        temp=Path(d)/'part'
        with temp.open('xb') as dst:
            while block:=f.read(1<<19):
                require(dst.tell()+len(block)<=cap,'unexpected length')
                dst.write(block)
        require(checksum(temp)==expected,'weight checksum')
        os.link(temp,out)


def download(url,path,h,cap):
    with urllib.request.urlopen(url,timeout=120) as f:copy_checked(f,path,h,cap)


def unpack(folder,archive,record,parts):
    require(archive.stat().st_size==record['bytes'] and checksum(archive)==record['sha256'],
              'incorrect GitHub archive')
    with zipfile.ZipFile(archive) as z:
        require(z.namelist()==list(parts),'extra or missing part')
        for name,h in parts.items():
            item=z.getinfo(name)
            target=folder/name
            require(item.compress_type==zipfile.ZIP_STORED and 0<item.file_size<MAX and
                not target.is_symlink(),'unexpected ZIP entry')
            if target.exists():require(checksum(target)==h,'incorrect existing part')
            else:
                with z.open(item) as f:copy_checked(f,target,h,MAX)


def install(root=STORE,arm='full87',*,source='hf',local=None,check=False):
    parts,n=inventory(root,arm)
    record=contract(root,arm)
    target=root/arm
    missing=[]
    for name,h in parts.items():
        path=target/name
        require(not path.is_symlink(),'linked model file')
        if path.exists():require(checksum(path)==h,'unexpected existing file '+name)
        else:missing.append(name)
    if not missing:
        require(n==sum((target/f).stat().st_size for f in parts),'wrong delta size')
        return len(parts)
    require(not check,'missing continuation '+missing[0])
    require(source in ('github','hf'),'source')
    overhead=record['bytes'] if not local and source=='github' else 0
    require(shutil.disk_usage(target).free>=overhead+n+(1<<20),'insufficient storage')
    if source=='github':
        with tempfile.TemporaryDirectory(dir=target) as d:
            name=arm+'.zip'
            f=(local or Path(d))/name
            if not local:download(GH+name,f,record['sha256'],record['bytes'])
            unpack(target,f,record,parts)
    else:
        for name in missing:
            if local:
                path=local/arm/name
                require(not path.is_symlink() and path.is_file(),'invalid local file')
                with path.open('rb') as f:copy_checked(f,target/name,parts[name],MAX)
            else:download(HF+arm+'/'+name,target/name,parts[name],MAX)
    return install(root,arm,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['all',*TREATMENTS],default='full87')
    p.add_argument('--source',choices=('hf','github'),default='hf')
    p.add_argument('--local',type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    for name in (TREATMENTS if a.arm=='all' else [a.arm]):
        count=install(arm=name,source=a.source,local=a.local,check=a.check)
        print(name,count,'verified parts')

