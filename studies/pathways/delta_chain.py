"""Reconstruct the three generations of a frozen sparse gate writer."""
import credit
from credit import (sha,raw,check,BASE,Path,json,weights,file_sha,Counter,torch)
import continued
import experts as e
from continued import slice_at,stamp,contents,MethodType

V4='84ed4b10603b2150e3b5ed37bd48156412428d2aed2402ff82107bb7ee218c3c'
PARENT=BASE.parents[2]/'outcomes'/'results'/'full87'
FORMAT='conditional-contrast-1'
ARMS=('contrast','imitate','shuffle','minimum','single','price','refute','absolute','intact')


def code():
    return sha(Path(__file__).read_bytes()+(credit.code()+continued.code()).encode())


def book(root,expected,header,kind):
    path=Path(root)/'index.json'
    check(path.is_file() and not path.is_symlink() and path.stat().st_size<1048576,'index')
    data=path.read_bytes()
    h=sha(data)
    info=json.loads(data)
    cfg=info['settings']
    job=info['job']
    check(h==expected and data==raw(info)+b'\n' and job==sha(raw(cfg)) and info['kind']==kind and
          cfg['base']==header['base'] and cfg['parent']==header['index'] and
          info['parameters']==header['parameters'] and 1<=cfg['rank']<=32 and cfg['epochs']>0 and
          0<info['updated']<=info['parameters']['trainable'] and len(info['shards'])==38,
          'incompatible checkpoint')
    if kind==FORMAT:
        from contrast import trainer
        check(cfg['code']==trainer() and cfg['arm'] in ARMS and cfg['v4']==V4,'different training plan')
    else:check(kind==e.FORMAT and h==V4 and cfg['code']==e.code(),'wrong V4 trainer')
    total=0
    address={}
    for i,row in enumerate(info['shards']):
        ids=row['experts']
        delta=path.parent/e.part_name(i)
        check(delta.is_file() and not delta.is_symlink() and delta.stat().st_size<16777216 and
              row['part']==i and row['sha']==file_sha(delta) and sorted(set(ids))==ids and
              all(type(j)==int and j//32==i for j in ids),'bad expert shard')
        total+=delta.stat().st_size
        meta,tensors=weights(delta)
        check(meta==dict(job=job,format=e.FORMAT,experts=ids,part=i) and
              bool(ids)==bool(tensors) and all(len(q)==len(ids) for q in tensors.values()),
              'expert range')
        for j,k in enumerate(ids):address[k]=(stamp(delta),j)
    check(total==info['compressed_bytes'] and address,'incomplete delta')
    return info,address


def extend(row,k,index,scale=1.):
    if k not in index:return row
    return e.recover(slice_at(*index[k]),row,scale)


def attach(actor,root,expected,v4root=PARENT,scale=1.,shift=False):
    net=actor.model
    check(net.mode=='current' and not net.cache and not net.visits and
          'continuation' not in net.metadata and type(shift)==bool and
          scale in (0.,.5,1.,1.5,-1.) and len(net.files)==38,'dirty decoder')
    _,v4=book(v4root,V4,net.metadata,e.FORMAT)
    info,address=book(root,expected,net.metadata,FORMAT)
    if shift:
        keys=list(address)
        address={k:address[keys[(j+max(1,len(keys)//3))%len(keys)]] for j,k in enumerate(keys)}
    stats=Counter()
    def expert(self,k):
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        row=slice_at(self.files[k//32],k%32)
        params=extend(e.expand(row,self.anchor),k,v4)
        q=contents(extend(params,k,address,scale),self.precision)
        stats['updated' if k in address else 'inherited']+=1
        if self.capacity:
            self.cache[k]=q
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return q
    net.expert=MethodType(expert,net)
    cfg=info['settings']
    net.metadata['continuation']=dict(index=expected,trainer=cfg['code'],job=info['job'],arm=cfg['arm'],
          scale=scale,shift=shift,updated=len(address),changed=info['updated'],v4=V4)
    net.delta_stats=stats
    return actor
