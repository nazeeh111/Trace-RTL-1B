"""Estimate changes in area and worst path directly from gate neighborhoods.

The first two outputs model mapping. A second pair models the shift
from mapping to a common-die placed and routed implementation. The last
two heads use mapped predictions as inputs, never measured targets.
"""
from observations import (np,require,raw,sha,Path,features,code as corpus)
from gauge import torch,nn,F,store,read,quantized,dynamic,replace


def code():return sha(Path(__file__).read_bytes()+corpus().encode())


class Charges(nn.Module):
    def __init__(self,width=32,depth=2,context=True):
        super().__init__()
        self.config=dict(width=width,depth=depth,context=context)
        self.context=context
        self.embed=nn.Sequential(nn.Linear(48,width),nn.SiLU(),
                       *(nn.Sequential(nn.Linear(width,width),nn.SiLU()) for i in range(depth-1)))
        self.key=nn.Linear(width,12)
        self.fuse=nn.Sequential(nn.Linear(26,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                    nn.Linear(width,2))
        self.layout=nn.Sequential(nn.Linear(28,width),nn.SiLU(),nn.Linear(width,2))
        scale=torch.ones(48)
        for i in (10,11,12,13,14,15,16,17,18,19,21,22,23,24,25,26,27,28,29,30,37,38,39,45,46,47):
            scale[i]=.1
        if not context:
            # Node-local ablation retains type and terminal information.
            scale[6:]=0
        self.register_buffer('scale',scale)

    def forward(self,x,count,levels):
        # One graph is a bag of directed input, use and reconvergence
        # patterns. The number of occurrences of a pattern is relevant.
        z=self.key(self.embed(x.float()*self.scale))
        gates=count.float().clamp_min(1.)
        mean=torch.segment_reduce(z,'sum',lengths=count)/gates[:,None]
        peak=torch.segment_reduce(z,'max',lengths=count)
        context=torch.cat([mean,peak,gates.log().unsqueeze(1)*.15,levels.log1p().unsqueeze(1)*.25],-1)
        rates=self.fuse(context)+mean[:,:2]
        area=gates*torch.exp(rates[:,0].clamp(-1.2,1.2))
        delay=.16+.021*levels*torch.exp(rates[:,1].clamp(-2.,2.))
        # Do not send small-sample physical gradients back through the
        # mapped predictor. Adjust the log-ratio using actual route data.
        estimates=torch.stack((area,delay),1)
        ratio=self.layout(torch.cat([context.detach(),rates.detach()],1))
        factor=(ratio+rates.new_tensor([[.24,.04]])).clamp(-.5,.75).exp()
        return torch.cat((estimates,estimates.detach()*factor),-1)


def export(net,path,cfg,int8=False):
    state={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if int8:
        for k,m in net.named_modules():
            if isinstance(m,nn.Linear):
                q,s=quantized(state.pop(k+'.weight'))
                state[k+'.int8']=q
                state[k+'.scale']=s
    return store(path,state,dict(kind='paired-expenditure',config=net.config,meta=cfg,
                     version=code(),precision='int8' if int8 else 'float32'))


def restore(path):
    rec,state=read(path)
    require(rec['kind']=='paired-expenditure' and rec['version']==code(),'different representation')
    model=Charges(**rec['config'])
    layers={}
    if rec['precision']=='int8':
        for k,m in model.named_modules():
            if isinstance(m,nn.Linear):
                q=state.pop(k+'.int8')
                s=state.pop(k+'.scale')
                state[k+'.weight']=q.float()*s[:,None]
                layers[k]=dynamic(q,s,state.get(k+'.bias'))
    else:require(rec['precision']=='float32','precision')
    model.load_state_dict(state)
    for k,m in layers.items():replace(model,k,m)
    return model.eval(),rec


@torch.no_grad()
def predict(model,graphs):
    count=torch.tensor([len(g.gates)-1-g.n for g in graphs])
    levels=torch.tensor([g.score()[1] for g in graphs],dtype=torch.float32)
    require(len(count)>0 and count.min()>0,'needs internal nodes')
    pairs=model(torch.from_numpy(np.concatenate([features(g) for g in graphs])),count,levels)
    require(torch.isfinite(pairs).all().item(),'nonfinite score')
    return pairs.tolist()
