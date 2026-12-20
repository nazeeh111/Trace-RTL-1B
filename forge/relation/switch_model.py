"""One shared operand Transformer with conditional feed-forward layers.

The trunk and attention are shared. Every linear layer inside a feed-forward
block is specialized using the tree route for the current decision.
Shards hold signed int8 residual matrices relative to the scratch trunk,
plus scales and bias updates. Load only the selected experts into RAM.
"""
from operand import Policy as Base, Empty, address, encode, fingerprint
from switch_live import Tree,version,moments,digest
from package import sha,read,quantized,quantize_model
from safetensors import safe_open
from pathlib import Path
from collections import OrderedDict,Counter
import threading,torch,numpy as np,copy
KIND='conditional-ffn-operand-v1'

def signature():
    return digest(Path(__file__).read_bytes()+version().encode())

def parameters(model):
    return {k:v for k,v in model.named_parameters() if '.mlp.1.' in k or '.mlp.3.' in k}

def sizes(net,count):
    base=sum(p.numel() for p in net.parameters())
    ffn=sum(p.numel() for p in parameters(net).values())
    return dict(active=base,per_expert=ffn,shared=base-ffn,total=base+(count-1)*ffn,
                trainable=count*ffn,experts=count)

def snapshot(net):
    return {k:v.detach().clone() for k,v in parameters(net).items()}

def compress(current,base):
    if set(current)!=set(base):raise ValueError('parameter keys')
    result={}
    for k,t in current.items():
        d=t.detach()-base[k]
        if not torch.isfinite(d).all():raise ArithmeticError('nonfinite export')
        if t.ndim==1:result[k]=d
        else:
            result[k],result[k+'.scale']=quantized(d)
    return result

def expand(contents,base,strength=1.):
    if not 0<=strength<=2.:raise ValueError('expert scale')
    result={}
    for k,v in base.items():
        d=contents[k]
        if v.shape!=d.shape:raise ValueError('expert shape')
        if v.ndim==2:
            scale=contents[k+'.scale']
            if scale.shape!=(len(d),) or d.dtype!=torch.int8 or torch.any(scale<=0):raise ValueError('expert encoding')
            d=scale[:,None]*d.float()
        if d.dtype!=torch.float32 or not torch.isfinite(d).all():raise ValueError('expert delta')
        result[k]=v+strength*d
    return result

def part_name(idx):
    return 'experts-%04d.safetensors'%idx

class Policy:
    def __init__(self,index,base_path,*,parts=None,int8=False,ablation='',scale=1.,capacity=12):
        if ablation not in ('','off','shuffle') or not 0<=capacity<=192:raise ValueError('mode')
        index=Path(index)
        meta,tensors=read(index)
        if meta.get('kind')!=KIND or meta.get('code')!=signature():raise ValueError('model identity')
        if sha(base_path)!=meta['base']:raise ValueError('required scratch base')
        self.net=Base(base_path).net.eval()
        self.base=snapshot(self.net)
        self.int8=int8
        self.offline=quantize_model(self.net) if int8 else self.net
        count=meta['parameters']['experts']
        self.tree=Tree(tensors['routing'],count)
        if sizes(self.net,count)!=meta['parameters']:raise ValueError('model size')
        self.mode=ablation
        self.scale=scale
        self.capacity=capacity
        self.cache=OrderedDict()
        self.lock=threading.RLock()
        self.visits=Counter()
        self.paths=[]
        self.files=[]
        self.parts=Path(parts) if parts else index.with_suffix('')
        for idx,part in enumerate(meta['shards']):
            if part['lo']!=len(self.paths) or not part['lo']<part['hi']<=count:raise ValueError('index')
            path=self.parts/part_name(idx)
            if sha(path)!=part['sha']:raise ValueError('expert hash mismatch')
            self.files.append((path,path.stat().st_mtime_ns,path.stat().st_size))
            self.paths.extend((idx,j-part['lo']) for j in range(part['lo'],part['hi']))
        if len(self.paths)!=count:raise ValueError('incomplete experts')
        self.meta=meta

    def expert(self,i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        stripe,offset=self.paths[i]
        path,mtime,size=self.files[stripe]
        s=path.stat()
        if (s.st_mtime_ns,s.st_size)!=(mtime,size):raise ValueError('expert changed')
        with safe_open(str(path),framework='pt',device='cpu') as reader:
            row={k:reader.get_slice(k)[offset:offset+1][0] for k in reader.keys()}
            weights=expand(row,self.base,self.scale)
        result=weights
        if self.int8:
            adapted=copy.deepcopy(self.net)
            block=parameters(adapted)
            for k,v in weights.items():block[k].data.copy_(v)
            result=quantize_model(adapted)
        if self.capacity:
            self.cache[i]=result
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return result

    @torch.inference_mode()
    def logits(self,x,n):
        if self.mode=='off':return self.offline(x,n)
        with self.lock:
            route=self.tree(moments(x))
            if self.mode=='shuffle':route=(route+max(1,self.tree.k//3))%self.tree.k
            scores=torch.empty(x.shape[:2])
            self.visits.update(map(int,route))
            for i in np.unique(route):
                ids=torch.from_numpy(np.flatnonzero(route==i))
                chosen=self.expert(int(i))
                if self.int8:z=chosen(x[ids],n)
                else:z=torch.func.functional_call(self.net,chosen,(x[ids],n))
                scores[ids]=z
            if not torch.isfinite(scores).all():raise ArithmeticError('invalid logits')
            return scores

    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        x=torch.from_numpy(encode(batch,Empty()))
        out=torch.full((len(x),5*n*n),-1.e4)
        out[:,address(n)]=self.logits(x,n)
        return out.log_softmax(1).numpy()
