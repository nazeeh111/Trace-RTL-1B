"""Learn composable timing and area operators for legal prefix programs.

One local program gives a family of max-plus maps. Their parameters
are shared across positions. The fitted maps can therefore be composed
and inverted by dynamic programming without mapping a single proposal.
All area parameters are positive and all delay paths monotone. A second,
optional output learns corrections to these operators after layout.
"""
from chunks import (require,sha,raw,Path,assign,unpack,restore,validate,Counter,
                     code as trajectory)
from matrix import Graph,Control,semantic,parts
from gauge import (torch,nn,F,np,store,read,replace,dynamic,quantized,code as codec)
from functools import lru_cache
import math


def code():return sha(Path(__file__).read_bytes()+(trajectory()+codec()).encode())


def features(width,modes,expr):
    """Describe the input relation and two copies of the given local logic."""
    validate(modes,expr)
    m=(len(modes)-1).bit_length()
    t=[q.rule for q in modes]
    ones=lambda x:sum(map(bool,x))/len(t)
    xs=[width/24.,m/4.,len(set(t))/10.,ones(v.flag for v in t),ones(v.origin for v in t),
        ones(v.transition for v in t),ones(v.emit>>4!=v.emit&15 for v in t),
        float(any(y.flag for y in t)),float(all(y.transition for y in t))]
    g=Graph(m+4)
    c=Control(g,[i*2 for i in range(1,m+1)])
    wires=c.column(expr,([2*m+2,2*m+4],[2*m+6,2*m+8]))
    masks=[c.signal(v) for v in [[z.origin for z in t],[z.flag for z in t],
                            [z.emit>>4!=z.emit&15 for z in t]]]
    xs.extend(g.level[v//2]/8. for v in masks)
    for i,y in enumerate(expr):
        table=semantic(y,2,m)
        h=Counter(table)
        xs.extend([g.level[wires[i][0]//2]/8.,len(h)/8.,len(set(parts(y)))/12.,
                   (h[0]+h[15])/len(t),(h[6]+h[9])/len(t),
                   sum(h[j] for j in (3,5,10,12))/len(t),max(h.values())/len(t)])
    g.out=list(masks)
    for w in wires:g.out.append(w[0])
    first=g.prune().score()[0]
    for w in wires:g.out.append(w[1])
    second=g.prune().score()[0]
    xs.extend([(second-first)/12.,(first*2-second)/80.,
               float(wires[0][0]//2==wires[2][0]//2)])
    require(len(xs)==36,'context length')
    return np.array(xs,np.float32)


class Residue(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.layer=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))

    def forward(self,x):return x+self.layer(x)*.35


class Arrival(nn.Module):
    def __init__(self,width=48,depth=2):
        super().__init__()
        self.config=dict(width=width,depth=depth)
        self.core=nn.Sequential(nn.Linear(36,width),nn.SiLU(),*[Residue(width) for _ in range(depth)])
        self.static=nn.Linear(width,9)
        self.action=nn.Sequential(nn.Linear(width+4,width),nn.SiLU(),nn.Linear(width,7))

    def tensor(self,x):
        h=self.core(x)
        f=F.softplus(self.static(h))/.7
        # The basis separates incident state, repeated join, scalar and
        # data costs. No learned parameter is tied to a training width.
        start,local,read,extra,gate,global_,produce,emit,pin=f.unbind(-1)
        state=torch.stack((start*.52,local*.62,read*.13,extra*.095,gate*.64,
                           global_*15.,produce*4.,emit*6.,pin*1.5),-1)
        codes=x.new_tensor([[i&1,(i>>1)&1,1.-(i&1),1.-((i>>1)&1)] for i in range(4)])
        z=torch.cat((h[:,None,:].expand(-1,4,-1),codes[None].expand(len(h),-1,-1)),2)
        # Flatten the leading dimensions to use the same kernel on CPU
        # for the FP32 and dynamically quantized copies.
        a=F.softplus(self.action(z.flatten(0,1)).view(len(h),4,7))/.7
        step,fan,setup,inner,load,fold,join=a.unbind(-1)
        tx=torch.stack((.046*step,.006*fan,.054*setup,.055*inner,
                        .07*load,1.65*fold,1.9*join),-1)
        return state,tx

    def forward(self,x,plan):
        state,op=self.tensor(x)
        return interpret(state,op,plan,x[:,7])


def coordinates(actions):
    """Cell form, position inside block, block width and end marker."""
    return [[role,i,w,int(i==w-1)] for w,role in actions for i in range(w)]


def interpret(state,op,plan,flags):
    # All sections use a fresh local chain. Only a terminal cell of a
    # section can receive values from an earlier local chain.
    b,p,n,_=plan.shape
    roles,offset,width,boundary=plan.long().unbind(-1)
    boundary=boundary.bool()
    mode=op[torch.arange(b)[:,None,None],roles]
    step,fan,setup,inner,load,fold,join=mode.unbind(-1)
    start,local,read,extra,gate,global_,produce,emit,pin=state[:,:,None,None].unbind(1)
    delta=step+fan*torch.log2(width.float())
    base=local+setup+inner*offset+load*(offset>0)
    # y_i = max(y_prev + delta_i, base_i). Unroll with a running
    # maximum over boundary resets, without treating siblings as parents.
    inc=delta*boundary
    before=inc.cumsum(-1)-inc
    residual=torch.where(boundary,base-before-delta,-100.)
    sent=torch.cat((start.expand(b,p,1),residual[:,:,:-1]),-1)
    old=before+torch.cummax(sent,dim=2).values
    carry=torch.maximum(old+delta,base)
    output=torch.maximum(carry+read,gate)
    last=flags[:,None,None]
    head=torch.maximum(start+read,gate).expand(b,p,1)
    head=torch.maximum(head,last*(carry[:,:,-1:]+read+extra))
    times=torch.cat((head,output),-1)
    # Allocate each estimated cell to its downstream outputs. An
    # intermediate external join that has no reader beyond its own
    # output is charged locally. The optional comparison uses the
    # final state too, and replaces output 0 under that control.
    reach=last+torch.arange(n,0,-1)[None,None,:]
    shared=(fold*(offset>0)+produce+join*boundary)/reach
    fixed=global_/(n+1)+emit+pin/(n+1)
    cost=shared.cumsum(-1)+join*(~boundary)+fixed
    hcost=fixed+last*shared.sum(-1,keepdim=True)
    return torch.cat((hcost,cost),-1),times


def save(net,path,cfg,quant=False):
    weights={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    if quant:
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(weights.pop(k+'.weight'))
                weights[k+'.int8']=q
                weights[k+'.scale']=s
    return store(path,weights,dict(kind='arrival',version=code(),config=net.config,meta=cfg,
                                  precision='int8' if quant else 'float32'))


def read_policy(path):
    h,w=read(path)
    require(h['kind']=='arrival' and h['version']==code(),'operator mismatch')
    net=Arrival(**h['config'])
    dynamic_ops={}
    if h['precision']=='int8':
        for k,op in net.named_modules():
            if isinstance(op,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                dynamic_ops[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(h['precision']=='float32','precision')
    net.load_state_dict(w)
    for k,op in dynamic_ops.items():replace(net,k,op)
    return net.eval(),h
