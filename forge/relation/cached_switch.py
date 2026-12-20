"""CPU runtime for the exact issued expert weights.

Only the eight expert projections need different parameters. Keep shared
attention and normalization intact and unpack just those projections on
a cold visit. The reference Policy is retained for training and audits.
"""
from switch_model import Policy as Reference,torch,np,moments,OrderedDict,safe_open
from package import dynamic,quantized
import copy

class Policy(Reference):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # The serving shell is private. No tensor in either reference
        # model is ever overwritten, including under an exception.
        self.shell=copy.deepcopy(self.offline)
        self.layers=[]
        for key in self.base:
            if key.endswith('.weight'):
                prefix=key[:-7]
                block,i=prefix.rsplit('.',1)
                self.layers.append((prefix,self.shell.get_submodule(block),int(i)))
        if len(self.layers)!=8:raise ValueError('unexpected trunk')
        self.loads=0
        self.stamps=[(f.stat().st_ino,f.stat().st_ctime_ns) for f,_,_ in self.files]
    def selected(self,i):
        stripe,offset=self.paths[i]
        path,mtime,size=self.files[stripe]
        s=path.stat()
        if ((s.st_mtime_ns,s.st_size)!=(mtime,size) or
                (s.st_ino,s.st_ctime_ns)!=self.stamps[stripe]):
            raise ValueError('expert changed')
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        rows=[]
        with safe_open(str(path),framework='pt',device='cpu') as reader:
            def view(name):return reader.get_slice(name)[offset:offset+1][0]
            for name,_,_ in self.layers:
                ref=self.base[name+'.weight']
                delta=view(name+'.weight')
                scale=view(name+'.weight.scale')
                shift=view(name+'.bias')
                if (delta.shape!=ref.shape or delta.dtype!=torch.int8 or scale.dtype!=torch.float32
                    or shift.dtype!=torch.float32 or scale.shape!=(len(ref),) or shift.shape!=scale.shape
                    or not torch.all(scale>0)):raise ValueError('expert layout')
                # Preserve the reference order of rounding, including for
                # a fractional residual. A fused multiply-add can differ.
                w=delta.float().mul_(scale[:,None]).mul_(self.scale).add_(ref)
                b=self.base[name+'.bias']+self.scale*shift
                if not np.isfinite(w.numpy()).all() or not np.isfinite(b.numpy()).all():
                    raise ArithmeticError('nonfinite projection')
                if self.int8:rows.append(dynamic(*quantized(w),b))
                else:rows.append((w,b))
        if self.capacity:
            self.cache[i]=rows
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        self.loads+=1
        return rows
    @torch.inference_mode()
    def logits(self,x,n):
        if self.mode=='off':return self.offline(x,n)
        with self.lock:
            ids=self.tree(moments(x))
            if self.mode=='shuffle':ids=(ids+max(1,self.tree.k//3))%self.tree.k
            self.visits.update(map(int,ids))
            out=torch.empty(x.shape[:2])
            for key in np.unique(ids):
                batch=torch.from_numpy(np.flatnonzero(ids==key))
                for (_,seq,i),layer in zip(self.layers,self.selected(int(key)),strict=True):
                    if self.int8:seq[i]=layer
                    else:
                        # Replace storage in a private shell outside autograd.
                        # The next call always installs all projections.
                        seq[i].weight.set_(layer[0])
                        seq[i].bias.set_(layer[1])
                out[batch]=self.shell(x[batch],n)
            if not torch.isfinite(out).all():raise ArithmeticError('invalid logits')
            return out
