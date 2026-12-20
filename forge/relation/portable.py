"""Store and load the scratch Transformer with signed int8 matrix weights."""
from pathlib import Path
import argparse
from operand import Operands,Policy,Empty,PURE,KIND,fingerprint,torch,nn
from package import store,read,quantized,dynamic,replace,sha
FORMAT='operand-int8-v1'

def save(source,path):
    if Path(path).resolve()==Path(source).resolve():raise ValueError('distinct exports required')
    header,_=read(source)
    if header['kind']!=KIND or header.get('decoder') or header['config']['mode']!='scratch':
        raise ValueError('scratch checkpoint required')
    original=Policy(source)
    row=original.net.state_dict()
    for key,op in original.net.named_modules():
        if isinstance(op,nn.Linear):
            q,s=quantized(row.pop(key+'.weight'))
            row[key+'.int8']=q
            row[key+'.scale']=s
    meta=dict(header,kind=FORMAT,float_sha=sha(source))
    return store(path,row,meta)

class Portable(Policy):
    def __init__(self,path):
        meta,row=read(path)
        if (meta['kind']!=FORMAT or meta['code']!=fingerprint() or meta['decoder']
                or meta['config']['mode']!='scratch'):raise ValueError('incompatible int8')
        model=Operands(**meta['config'])
        shape=model.state_dict()
        matrices=[]
        for name,layer in model.named_modules():
            if not isinstance(layer,nn.Linear):continue
            q=row.pop(name+'.int8')
            s=row.pop(name+'.scale')
            if q.shape!=layer.weight.shape or s.shape!=(layer.out_features,) or s.dtype!=torch.float32:
                raise ValueError('matrix shape')
            if not torch.all(torch.isfinite(s)):raise ValueError('invalid scale')
            matrices.append((name,q,s))
            row[name+'.weight']=torch.zeros_like(layer.weight)
        if set(shape)!=set(row) or any(row[k].dtype!=t.dtype or not torch.isfinite(row[k]).all()
                                     for k,t in shape.items()):raise ValueError('tensor mismatch')
        model.load_state_dict(row)
        if model.columns.tolist()!=PURE:raise ValueError('unexpected projection')
        for key,q,s in matrices:
            b=model.get_submodule(key).bias
            replace(model,key,dynamic(q,s,b.detach() if b is not None else None))
        self.net=model.eval()
        self.decoder=Empty()
        self.ablate=False

def verify(source,path):
    torch.set_num_threads(1)
    full=Policy(source,q8=True)
    compact=Portable(path)
    meta,_=read(path)
    if sha(source)!=meta['float_sha']:raise ValueError('checkpoint mismatch')
    rng=torch.Generator().manual_seed(629)
    with torch.inference_mode():
        for n in (2,3,4,5,6,7,8,12):
            x=torch.randn(24,n*(n-1)*5//2,53,generator=rng)
            if not torch.equal(compact.net(x,n),full.net(x,n)):raise ArithmeticError('int8 mismatch')
    return dict(bytes=Path(path).stat().st_size,original_bytes=Path(source).stat().st_size,
                sha=sha(path),original=meta['float_sha'],equal_states=192)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    save(a.source,a.out)
    print(verify(a.source,a.out))
