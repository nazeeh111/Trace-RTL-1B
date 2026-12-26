"""A cofactor policy predicting first instructions and solution length.

Only the joint relation is an input. Competition within a pair and
global competition pool over unordered sets. The length classifier is
trained alongside the policy, without supplying a known length to it.
"""
from cofactor import features,WIDTH,code as feature_code,sha,check,np,Path
from operand import address
from package import store,read,quantized,dynamic,replace
import torch
from torch import nn


KIND='cofactor-search-v1'


def code():
    return sha(Path(__file__).read_bytes()+feature_code().encode())


class Network(nn.Module):
    def __init__(self,width=32,mode='all'):
        super().__init__()
        check(8<=width<=128 and mode in ('all','point','local','joint','marginal'),'configuration')
        self.width=width
        self.mode=mode
        support=torch.ones(WIDTH)
        if mode=='joint':support[16:64]=0;support[67:]=0
        if mode=='marginal':support[:16]=0;support[48:64]=0;support[71]=0
        if mode=='local':
            for i in (0,16,32,48):support[i+10:i+14]=0
        self.register_buffer('used',support)
        self.register_buffer('mu',torch.zeros(WIDTH))
        self.register_buffer('sd',torch.ones(WIDTH))
        self.lift=nn.Linear(WIDTH,width)
        self.center=nn.Linear(width,width)
        self.pair=nn.Linear(width,width,bias=False)
        self.global_map=nn.Linear(width,width,bias=False)
        self.preference=nn.Linear(width,1)
        self.length=nn.Linear(width,8)

    def forward(self,x):
        n,t,c=x.shape
        z=self.lift((x-self.mu)*(self.used/self.sd)).relu()
        u=self.center(z)
        if self.mode!='point':
            neighbourhood=z.reshape(n,t//5,5,-1).amax(2)
            a=self.pair(neighbourhood)
            b=self.global_map(neighbourhood.amax(1))
            u=(u.reshape(n,t//5,5,-1)+(a+b[:,None,:])[:,:,None,:]).reshape(n,t,-1)
        h=u.relu()
        return self.preference(h).squeeze(-1),self.length(h.amax(1))


def save(path,net,meta,q8=False):
    params=dict(net.state_dict())
    if q8:
        for name,module in net.named_modules():
            if isinstance(module,nn.Linear):
                q,s=quantized(params.pop(name+'.weight'))
                params[name+'.int8']=q
                params[name+'.scale']=s
    header=dict(kind=KIND,code=code(),width=net.width,mode=net.mode,meta=meta,
                precision='int8' if q8 else 'float32')
    return store(path,params,header)


def restore(path):
    info,state=read(path)
    check(info['kind']==KIND and info['code']==code(),'architecture identity')
    net=Network(info['width'],info['mode'])
    check(torch.equal(net.used,state['used']) and (state['sd']>0).all() and
          all(torch.isfinite(x).all() for x in state.values()),'invalid model')
    replacements={}
    if info['precision']=='int8':
        for name,module in net.named_modules():
            if isinstance(module,nn.Linear):
                q=state.pop(name+'.int8')
                s=state.pop(name+'.scale')
                state[name+'.weight']=q.float()*s[:,None]
                replacements[name]=dynamic(q,s,state.get(name+'.bias'))
    else:check(info['precision']=='float32','bad precision')
    net.load_state_dict(state)
    for name,layer in replacements.items():replace(net,name,layer)
    return net.eval(),info


class Policy:
    def __init__(self,path):
        self.net,self.config=restore(path)

    @torch.inference_mode()
    def predict(self,batch):
        check(all(p.inputs==x for x,p in batch),'root observations only')
        n=len(batch[0][0])
        z,d=self.net(torch.from_numpy(features([p for x,p in batch])))
        scores=np.full((len(batch),5*n*n),-1.e4,dtype=np.float32)
        scores[:,address(n)]=z.numpy()
        return scores
