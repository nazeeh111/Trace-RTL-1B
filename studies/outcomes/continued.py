"""Read a frozen, compressed expert continuation into the V3 decoder.

The extension is a storage codec, not an extra FFN. Each routed weight
is reconstructed once before quantization. Empty expert rows inherit
their V3 values verbatim. All file names derive from bounded integers.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experts import (sha,raw,code as trainer,check,part_name,file_sha,FORMAT,
     torch,expand,recover,json,freeze,argparse,ARMS,Counter,cpu,weights)
from policy import safe_open,contents
from proposals import model,accelerated,search
from types import MethodType
import expanded


def code():return sha(Path(__file__).read_bytes()+(expanded.code()+trainer()).encode())


def stamp(path):
    s=path.stat()
    return path,s.st_mtime_ns,s.st_size


def slice_at(stamped,j):
    path,m,s=stamped
    check(stamp(path)==stamped,'stripe changed')
    with safe_open(str(path),framework='pt',device='cpu') as f:
        return {k:f.get_slice(k)[j:j+1][0] for k in f.keys()}


def attach(actor,root,*,scale=1.,expected=None,shift=False):
    net=actor.model
    check(net.mode in ('current','permuted') and not net.cache and not net.visits and
          'continuation' not in net.metadata and type(shift)==bool and
          scale in (0.,.5,1.,1.5,-1.),'bad expert extension')
    path=Path(root)/'index.json'
    check(path.is_file() and not path.is_symlink() and path.stat().st_size<1048576,'index')
    data=path.read_bytes()
    h=sha(data)
    check(expected is None or h==expected,'changed continuation')
    info=json.loads(data)
    cfg=info['settings']
    job=info['job']
    check(data==raw(info)+b'\n' and job==sha(raw(cfg)) and info['kind']==FORMAT and
          cfg['code']==trainer() and cfg['arm'] in ARMS and cfg['base']==net.metadata['base'] and
          cfg['parent']==net.metadata['index'] and info['parameters']==net.metadata['parameters'] and
          8<=cfg['end']<=1024 and 1<=cfg['rank']<=32 and cfg['epochs']>0 and
          0<info['updated']<=info['parameters']['trainable'] and
          len(info['shards'])==len(net.files)==38,'incompatible continuation')
    total=0
    address={}
    for i,b in enumerate(info['shards']):
        ids=b['experts']
        delta=path.parent/part_name(i)
        check(delta.is_file() and not delta.is_symlink() and delta.stat().st_size<16777216 and
              b['part']==i and b['sha']==file_sha(delta) and sorted(set(ids))==ids and
              all(type(j)==int and j//32==i for j in ids),'bad expert shard')
        total+=delta.stat().st_size
        header,tensors=weights(delta)
        check(header==dict(job=job,format=FORMAT,experts=ids,part=i) and
              bool(ids)==bool(tensors) and all(len(q)==len(ids) for q in tensors.values()),
              'expert span')
        for j,k in enumerate(ids):address[k]=(stamp(delta),j)
    check(total==info['compressed_bytes'] and address,'delta coverage')
    if shift:
        # Only rotate within the updated set. Inheritance and coverage
        # remain identical even when a large fraction of routes is cold.
        keys=list(address)
        address={k:address[keys[(j+max(1,len(keys)//3))%len(keys)]] for j,k in enumerate(keys)}
    stats=Counter()
    def expert(self,r):
        if r in self.cache:
            self.cache.move_to_end(r)
            return self.cache[r]
        row=slice_at(self.files[r//32],r%32)
        params=expand(row,self.anchor)
        if r in address:
            params=recover(slice_at(*address[r]),params,scale)
            stats['updated']+=1
        else:stats['inherited']+=1
        q=contents(params,self.precision)
        if self.capacity:
            self.cache[r]=q
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return q
    net.expert=MethodType(expert,net)
    net.metadata['continuation']=dict(index=h,trainer=cfg['code'],job=job,arm=cfg['arm'],
          scale=scale,shift=shift,updated=len(address),changed=info['updated'],end=cfg['end'])
    net.delta_stats=stats
    return actor


def run(a):
    freeze()
    t=cpu()
    actor=attach(model(a.parts,a.mode),a.root,scale=a.scale,shift=a.shift,expected=a.expected)
    meta=actor.model.metadata
    print('prepared',meta['continuation'],round(cpu()-t,4),flush=True)
    def solve(pairs):
        with accelerated():out,_,stats=search(pairs,actor,a.beam,a.extra)
        return out,dict(stats)
    expanded.run(a,code(),dict(model=meta,beam=a.beam,extra=a.extra),solve)
    print('decompressed',dict(actor.model.delta_stats),'routes',len(actor.model.visits),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run')
    for key in ('source','parts','root','out'):q.add_argument(key,type=Path)
    for key,v in dict(seed=6703,take=16,beam=3,extra=0,scale=1.).items():
        q.add_argument('--'+key,type=type(v),default=v)
    q.add_argument('--mode',choices=('current','permuted'),default='current')
    q.add_argument('--expected')
    q.add_argument('--shift',action='store_true')
    q=sub.add_parser('compare')
    q.add_argument('paths',type=Path,nargs='+')
    q.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.command=='compare':expanded.report(a.paths,a.output,(code(),))
    else:
        check(1<=a.beam<=10 and a.extra in (0,1),'decoder')
        run(a)
