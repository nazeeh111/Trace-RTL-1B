"""Install only the conditional model's pinned, named tensor shards."""
from pathlib import Path
import argparse,hashlib,json,re,os,shutil,tempfile,urllib.request,contextlib

ROOT=Path(__file__).resolve().parent
NAME='switch-1b'
GH='https://github.com/nazeeh111/Trace-RTL-1B/releases/download/trace-sparse-v1/'
HF='https://huggingface.co/nazeeh111/Trace-RTL-1B/resolve/main/forge/weights/'
LIMIT=32<<20

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def index(directory,name):
    with (directory/(name+'.safetensors')).open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 0<n<1<<20:raise ValueError('index size')
        a=json.loads(json.loads(f.read(n))['__metadata__']['trace'])
    if a['kind']!='conditional-ffn-operand-v1':raise ValueError('index kind')
    if sha(directory/'wide-scratch-327.safetensors')!=a['base']:raise ValueError('scratch trunk mismatch')
    k=0
    files={}
    for j,part in enumerate(a['shards']):
        if part['lo']!=k or not k<part['hi']<=min(k+32,4096):raise ValueError('index ranges')
        if not re.fullmatch('[a-f0-9]{64}',part['sha']):raise ValueError('digest')
        files[f'experts-{j:04}.safetensors']=part['sha']
        k=part['hi']
    if not k or k!=a['parameters']['experts']:raise ValueError('coverage')
    return files

def install(directory=ROOT,name=NAME,*,source='hf',local=None,link=False,check=False):
    files=index(directory,name)
    target=directory/name
    if target.is_symlink():raise ValueError('output must be a directory')
    if not check:target.mkdir(exist_ok=True)
    todo=[]
    for file,key in files.items():
        dest=target/file
        if dest.is_symlink():raise ValueError('output must be a regular file')
        if dest.exists():
            if sha(dest)!=key:raise ValueError('existing file does not match index '+file)
        else:todo.append((file,key))
    if check and todo:raise ValueError('missing shard '+todo[0][0])
    if not link and shutil.disk_usage(directory).free<len(todo)*LIMIT:
        raise OSError('insufficient disk space')
    for file,key in todo:
        dest=target/file
        if link:
            if local is None or not (local/file).is_file() or (local/file).is_symlink():
                raise ValueError('local shard required')
            if sha(local/file)!=key:raise ValueError('different export '+file)
            os.link(local/file,dest)
        else:
            url=(HF+name+'/' if source=='hf' else GH)+file
            handle=(local/file).open('rb') if local else urllib.request.urlopen(url,timeout=90)
            with contextlib.closing(handle),tempfile.TemporaryDirectory(dir=target) as tmp:
                scratch=Path(tmp)/file
                with scratch.open('wb') as out:
                    while data:=handle.read(1<<20):
                        if out.tell()+len(data)>LIMIT:raise ValueError('unexpected shard length')
                        out.write(data)
                if sha(scratch)!=key:raise ValueError('download checksum '+file)
                os.link(scratch,dest)
        print('verified',file,key,flush=True)
    return files

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['hf','github'],default='hf')
    p.add_argument('--local',type=Path)
    p.add_argument('--check',action='store_true')
    files=install(**vars(p.parse_args()))
    print(len(files),'expert shards verified')
