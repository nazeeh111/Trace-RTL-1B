"""Condition an operand Transformer on exact information lost by a gate.

Compute the support spectra of every legal action before the first
attention layer. A feature-wise affine transformation modulates the
pretrained local gate embedding, with identity initialization. The
original input schema remains available to the frozen expert router.
"""
from spectrum import (PURE,WIDTH,CHANNELS,direct,Empty,encode,address,indices,
                      Path,torch,np,nn,sha,check,code as support_code)
from operand import Operands
from switch_model import (Policy as Interpreter,sizes,snapshot,Tree,
                          part_name,signature as format_signature)
from package import read,store,sha as file_sha,quantize_model
from collections import OrderedDict,Counter
import threading

KIND='signed-support-operand-v1'
SPARSE='signed-support-conditional-v1'


def signature():
    return sha(Path(__file__).read_bytes()+(support_code()+format_signature()).encode())


class Transformer(Operands):
    def __init__(self,config,mode='full'):
        super().__init__(**config)
        check(self.mode=='scratch' and mode in ('full','blind','unsigned','sign'),'conditioning')
        self.support=mode
        width=config['edge']
        mask=torch.ones(WIDTH)
        if mode=='blind':mask.zero_()
        if mode=='unsigned':mask[-10:]=0
        if mode=='sign':mask[:-10]=0
        self.register_buffer('mask',mask)
        self.register_buffer('center',torch.zeros(WIDTH))
        self.register_buffer('scale',torch.ones(WIDTH))
        self.project=nn.Sequential(nn.Linear(WIDTH,width),nn.SiLU(),nn.Linear(width,width*2))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self,x,n,mask_context=False):
        check(x.shape[1]==5*n*(n-1)//2 and x.shape[2] in (CHANNELS,53+WIDTH),'policy view')
        raw=x.float()
        q=raw[:,:,:len(PURE)] if raw.shape[-1]==CHANNELS else raw.index_select(2,self.columns)
        local=self.local(((q-self.mu)/self.sigma).clamp(-8,8))
        aux=((raw[:,:,-WIDTH:]-self.center)/self.scale).clamp(-8,8)
        slope,offset=self.project(aux*self.mask).chunk(2,2)
        e=local*(1+torch.tanh(slope))+offset
        left,right,parity,idx=indices(n,x.device)
        group=e[:,idx,:]
        literal=torch.cat([group.mean(2),group.amax(2)],-1)
        opposite=literal.reshape(len(x),n,2,-1).flip(2).reshape_as(literal)
        state=self.input(torch.cat([literal,opposite],-1))
        z=self.context(self.body(state))
        if mask_context:z=torch.zeros_like(z)
        def gather(keys):
            a=z[:,keys]
            return torch.where(parity[None,:,None],.5*(a+z[:,keys^1]),a)
        left,right=gather(left),gather(right)
        h=torch.cat([e,.5*(left+right),(left-right).abs(),left*right],-1)
        return self.output(h).squeeze(-1).float()


def initialize(path,mode):
    meta,values=read(path)
    check(meta['kind']=='operand-attention-v1','scratch checkpoint')
    net=Transformer(meta['config'],mode)
    state=net.state_dict()
    check(set(values)=={k for k in state if k not in ('center','scale','mask') and
                        not k.startswith('project.')},'backbone schema')
    net.load_state_dict(dict(state,**values),strict=True)
    check(net.columns.tolist()==list(PURE),'column selection')
    return net,meta['config']


def save(net,config,path,**training):
    header=dict(kind=KIND,signature=signature(),config=config,mode=net.support,training=training)
    return store(path,net.state_dict(),header)


def restore(path):
    info,values=read(path)
    check(info['kind']==KIND and info['signature']==signature(),'bad base type')
    net=Transformer(info['config'],info['mode'])
    check(torch.equal(net.mask,values['mask']) and values['columns'].tolist()==list(PURE),'input schema')
    check(all(torch.isfinite(v).all() for v in values.values()) and bool((values['sigma']>0).all())
          and bool((values['scale']>0).all()),'corrupt or nonfinite transformer')
    net.load_state_dict(values,strict=True)
    return net.eval(),info


def observe(batch):
    n=len(batch[0][0])
    check(2<=n<=12 and 0<len(batch)<=512 and all(len(x)==n for x,p in batch),'arity')
    x=encode(batch,Empty()).astype(np.float16)
    aux=direct(batch)
    return torch.from_numpy(np.concatenate((x,aux),axis=2)).float()


class Policy(Interpreter):
    """Use the same tree traversal and int8 delta interpreter as the frozen model."""
    def __init__(self,base,index=None,*,parts=None,int8=False,ablation='',scale=1.,capacity=12,
                 fallback=None):
        check(ablation in ('','off','shuffle') and 0<=scale<=2 and 0<=capacity<=192,'mode')
        self.net,info=restore(base)
        self.base=snapshot(self.net)
        self.int8=int8
        self.offline=quantize_model(self.net) if int8 else self.net
        self.mode=ablation if index is not None else 'off'
        self.scale=scale
        self.capacity=capacity
        self.cache=OrderedDict()
        self.lock=threading.RLock()
        self.visits=Counter()
        self.paths=[]
        self.files=[]
        self.fallback=fallback
        self.fallbacks=0
        self.meta=info
        if index is None:return
        index=Path(index)
        meta,values=read(index)
        check(meta['kind']==SPARSE and meta['code']==signature() and meta['base']==file_sha(base),
              'sparse policy identity')
        k=meta['parameters']['experts']
        self.tree=Tree(values['routing'],k)
        check(sizes(self.net,k)==meta['parameters'],'wrong parameter count')
        self.parts=Path(parts) if parts else index.with_suffix('')
        for i,part in enumerate(meta['shards']):
            check(len(self.paths)==part['lo'] and part['lo']<part['hi']<=k,'index range')
            file=self.parts/part_name(i)
            check(file_sha(file)==part['sha'],'shard checksum')
            st=file.stat()
            self.files.append((file,st.st_mtime_ns,st.st_size))
            self.paths.extend((i,j-part['lo']) for j in range(part['lo'],part['hi']))
        check(len(self.paths)==k,'missing experts')
        self.meta=meta

    @torch.inference_mode()
    def predict(self,batch):
        n=len(batch[0][0])
        if n>12 or any(p.mask.bit_length()>256 for _,p in batch):
            self.fallbacks+=len(batch)
            check(self.fallback is not None,'unsupported input dimensions')
            return self.fallback.predict(batch)
        x=observe(batch)
        z=self.logits(x,n)
        check(bool(torch.isfinite(z).all()),'bad prediction')
        scores=torch.full((len(batch),5*n*n),-1.e4)
        scores[:,address(n)]=z
        return scores.log_softmax(1).numpy()
