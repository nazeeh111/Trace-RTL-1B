"""Joint conditional inference, including strict per-vector int8 products."""
from adapt import (Path,torch,load,parameters,raw,sha,json,file_sha,check,Counter,BASE,INDEX,
                  snapshot,weights,Tree,part_name,SPARSE,signature,KIND,code as trainer,sizes,moments,PURE,expand)
from decision import replace,quantized,version
from routing_data import observe,retention,np,task
from fusion import WIDTH
from safetensors import safe_open
from collections import OrderedDict
from torch import nn
import threading,copy


def code():return sha(Path(__file__).read_bytes()+(trainer()+version()).encode())


class Signed(nn.Module):
    """Symmetric row-wise weights, per-vector activation scale, int32 sum."""
    def __init__(self,m):
        super().__init__()
        q,s=quantized(m.weight.detach())
        check(q.shape[1]<=65536 and (s>0).all() and torch.isfinite(s).all(),'signed product width')
        self.register_buffer('q',q)
        self.register_buffer('s',s)
        self.register_buffer('b',m.bias.detach() if m.bias is not None else None)

    def forward(self,x):
        step=x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127
        y=(x/step).round().clamp_(-127,127).to(torch.int8)
        a=y.reshape(-1,y.shape[-1]).contiguous()
        q=self.q
        ans=torch._int_mm(a,q.T) if hasattr(torch,'_int_mm') else a.int()@q.T.int()
        y=ans.view(*x.shape[:-1],len(self.s)).float()*(self.s*step)
        return y+self.b if self.b is not None else y


def bytes_model(net):
    net=copy.deepcopy(net)
    for k,m in list(net.named_modules()):
        if isinstance(m,nn.Linear):replace(net,k,Signed(m))
    return net.eval()


def contents(q,mode):
    if mode=='float':return q
    params={}
    for key,w in q.items():
        k=key.rsplit('.',1)[0]
        if key.endswith('.weight'):
            t,s=quantized(w)
            if mode=='bytes':params[key]=t.float()*s[:,None]
            else:
                params[k+'.q']=t
                params[k+'.s']=s
        else:params[key if mode=='bytes' else k+'.b']=w
    return params


class Conditional:
    """The old and updated experts share identical input features and routes."""
    def __init__(self,base,*,index=None,parts=None,mode='current',precision='float',capacity=96):
        check(mode in ('off','current','parent','permuted') and precision in ('float','bytes','int8')
              and type(capacity)==int and 0<=capacity<=256,'policy parameters')
        net,header=load(base)
        check(header['precision']=='float32','full-precision anchor required')
        self.anchor=snapshot(net)
        self.mode=mode
        self.precision=precision
        self.capacity=capacity
        self.lock=threading.RLock()
        self.cache=OrderedDict()
        self.visits=Counter()
        self.net=net
        if precision=='int8':self.net=bytes_model(net)
        elif precision=='bytes':
            with torch.no_grad():
                for m in self.net.modules():
                    if isinstance(m,nn.Linear):
                        q,s=quantized(m.weight)
                        m.weight.copy_(q.float()*s[:,None])
        self.metadata=dict(base=file_sha(base),mode=mode,version=code(),precision=precision)
        if mode=='off':return
        path=INDEX if mode=='parent' else Path(index)
        info,table=weights(path)
        if mode=='parent':
            check(info['kind']==SPARSE and info['code']==signature() and
                 file_sha(BASE/'base.safetensors')==info['base'],'V2 header')
            from routing_data import restore
            old=snapshot(restore(BASE/'base.safetensors')[0])
            check(all(torch.equal(t,self.anchor[k]) for k,t in old.items()),'different expert origin')
        else:
            check(info['kind']==KIND and info['code']==trainer() and info['base']==file_sha(base)
                  and not info['config']['trial'],'updated experts require their exact anchor')
        count=info['parameters']['experts']
        measurement=sizes(load(base)[0],count)
        if mode!='parent':check(info['parameters']==measurement,'parameter count')
        self.metadata.update(index=file_sha(path),parameters=measurement)
        self.tree=Tree(table['routing'],count)
        self.files=[]
        root=Path(parts) if parts else path.with_suffix('')
        for i,record in enumerate(info['shards']):
            p=root/part_name(i)
            check(record['lo']==32*i and record['hi']==32*(i+1) and
                    record['sha']==file_sha(p),'expert stripe hash')
            st=p.stat()
            self.files.append((p,st.st_mtime_ns,st.st_size))
        check(count==1216==32*len(self.files),'missing experts')

    def expert(self,r):
        if r in self.cache:
            self.cache.move_to_end(r)
            return self.cache[r]
        p,m,s=self.files[r//32]
        t=p.stat()
        check((m,s)==(t.st_mtime_ns,t.st_size),'stripe changed')
        start=r%32
        with safe_open(str(p),framework='pt',device='cpu') as f:
            row={k:f.get_slice(k)[start:start+1][0] for k in f.keys()}
            params=contents(expand(row,self.anchor),self.precision)
        if self.capacity:
            self.cache[r]=params
            if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return params

    @torch.inference_mode()
    def apply(self,x,n,r):
        y=x[:,:,[*PURE,*range(53,53+WIDTH)]].half()
        r=r.half()
        with self.lock:
            if self.mode=='off':return self.net(y,n,r)
            path=self.tree(moments(x))
            if self.mode=='permuted':path=(path+self.tree.k//3)%self.tree.k
            self.visits.update(map(int,path))
            b,m=y.shape[:2]
            result=[torch.empty(b,m),torch.empty(b,m,4),torch.empty(b,2)]
            for j in np.unique(path):
                ids=torch.from_numpy(np.flatnonzero(path==j))
                out=torch.func.functional_call(self.net,self.expert(int(j)),(y[ids],n,r[ids]))
                for v,w in zip(result,out,strict=True):v[ids]=w
            return result


class Advisor:
    def __init__(self,*args,**kwargs):
        self.model=Conditional(*args,**kwargs)
        self.stats=Counter()

    @torch.inference_mode()
    def score(self,batch):
        n=len(batch[0][0])
        x=observe(batch)
        _,r=retention(batch)
        gate,keep,price=self.model.apply(x,n,r)
        legal=r[...,0].bool()
        use=keep.masked_fill(~legal,-1.e4).log_softmax(2)
        check(all(torch.isfinite(v).all() for v in (gate,keep,price,use)),'bad prediction')
        self.stats.update(batches=1,frontiers=len(batch),scores=4*gate.numel())
        return gate.numpy(),use.numpy(),legal.numpy()


def test_math():
    torch.manual_seed(572)
    torch.set_num_threads(1)
    for width,out in [(40,40),(160,160),(160,640),(640,160),(16,40),(40,1),(42,40)]:
        a=Signed(nn.Linear(width,out))
        y=torch.randn(47,width)
        step=y.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127
        u=(y/step).round().clamp_(-127,127).to(torch.int32)
        ref=(u@a.q.int().T).float()*(a.s*step)+a.b
        check(torch.equal(a(y),ref) and torch.equal(a(y[:1]),ref[:1]),'integer dot')
    print('verified signed linear products and single-row packing')


if __name__=='__main__':test_math()
