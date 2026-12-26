"""A neural decoder for binary instructions and operand last uses.

The same head handles both operands. Exchanging the operands also
exchanges the two possible one-wire retention decisions. Pool locally
within an operand pair, at each live wire, and over the entire frontier.
"""
from live import (code as feature_code,observe,check,moves,np,sha,HERE,Path,lru_cache,
                  WIDTH,AUX,LIMIT,Counter,json,time)
from package import store,read,quantized,dynamic,replace
import torch
from torch import nn
from torch.nn import functional as F


KIND='frontier-policy-v1'


def code():
    return sha(Path(__file__).read_bytes()+feature_code().encode())


@lru_cache(None)
@torch.inference_mode(False)
def wiring(n):
    endpoints=torch.tensor([(a,b) for a in range(n) for b in range(a+1,n)])
    incident=torch.tensor([torch.where((endpoints==j).any(1))[0].tolist() for j in range(n)])
    return incident,endpoints[:,0],endpoints[:,1]


def tensor(batch):
    x,r=observe(batch)
    return torch.from_numpy(x),torch.from_numpy(r)


class Model(nn.Module):
    def __init__(self,width=32,mode='wire'):
        super().__init__()
        check(8<=width<=128 and mode in ('local','wire'),'model')
        self.width,self.mode=width,mode
        self.register_buffer('mu',torch.zeros(WIDTH))
        self.register_buffer('sd',torch.ones(WIDTH))
        self.first=nn.Linear(WIDTH,width)
        self.merge=nn.Linear(AUX,width)
        self.pair=nn.Linear(width,width,bias=False)
        self.incident=nn.Linear(width,width,bias=False)
        self.whole=nn.Linear(width,width,bias=False)
        self.next=nn.Linear(width,width)
        self.dist=nn.Linear(width,13)
        self.op=nn.Linear(width,1)
        self.retire=nn.Linear(AUX,width)
        self.wire=nn.Linear(width,width,bias=False)
        self.context=nn.Linear(width,width)
        self.bias=nn.Linear(width,1)

    def forward(self,n,x,r):
        b,u,_=x.shape
        pairs=u//5
        incident,i,j=wiring(n)
        z=(self.first((x-self.mu)/self.sd)+self.merge(r[:,:,0])).relu()
        block=z.reshape(b,pairs,5,-1)
        local=block.amax(dim=2)
        h=self.next(block)+self.pair(local)[:,:,None]+self.whole(local.amax(dim=1))[:,None,None]
        sides=None
        if self.mode=='wire':
            wires=local[:,incident].amax(2)
            v=self.incident(wires)
            h=h+.5*(v[:,i]+v[:,j])[:,:,None]
            y=self.wire(wires)
            # Little-endian retention bits, low for the first operand.
            a=y[:,i]
            c=y[:,j]
            sides=torch.stack((torch.zeros_like(a),a,c,a+c),dim=2)
        live=h.reshape(b,u,-1).relu()
        logits=self.op(live).squeeze(-1)
        stop=self.dist(live.amax(1))
        uses=self.context(live)[:,:,None]+self.retire(r)
        if sides is not None:
            uses=(uses.reshape(b,pairs,5,4,-1)+sides[:,:,None]).reshape(b,u,4,-1)
        keep=self.bias(uses.relu()).squeeze(-1)
        return logits,keep,stop


def save(path,net,meta,int8=False):
    params={k:t.detach().cpu().contiguous() for k,t in net.state_dict().items()}
    if int8:
        for key,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q,s=quantized(params.pop(key+'.weight'))
                params[key+'.int8']=q
                params[key+'.scale']=s
    return store(path,params,dict(kind=KIND,version=code(),width=net.width,mode=net.mode,
                      precision='int8' if int8 else 'float32',meta=meta))


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['version']==code(),'model version')
    net=Model(info['width'],info['mode'])
    check((state['sd']>0).all() and all(torch.isfinite(v).all() for v in state.values()),'weights')
    updates={}
    if info['precision']=='int8':
        for k,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                q=state.pop(k+'.int8')
                s=state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                updates[k]=dynamic(q,s,state.get(k+'.bias'))
    else:check(info['precision']=='float32','unknown format')
    net.load_state_dict(state,strict=True)
    for k,m in updates.items():replace(net,k,m)
    return net.eval(),info


@torch.inference_mode()
def infer(net,batch):
    n=len(batch[0][0])
    x,r=tensor(batch)
    z,h,d=net(n,x,r)
    check(torch.isfinite(z).all() and torch.isfinite(h).all() and torch.isfinite(d).all(),'invalid prediction')
    return (z.log_softmax(1).numpy(),h.masked_fill(r[:,:,:,0]==0,-1.e4).log_softmax(2).numpy(),
            d.log_softmax(1).numpy(),r[:,:,:,0].numpy().astype(bool))

