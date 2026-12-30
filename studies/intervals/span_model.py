"""Learn what prefix reuse and each arrival path cost on the target flow.

There is no optimizer identifier, donor name, source hash, opcode name or
topology label at input. The inputs are a ripple wiring trace and the
candidate decisions. Edges get directed charges. A second cost network
takes the unanchored interval endpoints. Its charge is paid once even
when many carry outputs demand that interval.
"""
from expectation import (Path,torch,sha,raw,require,Bypass,dataclass,np,json,math,
    time,random,Counter,defaultdict,lru_cache,menu,Price,metric,round_plan,code as theory)
from architect import Quantized,code as signed
from package import read,store,replace,quantized
from torch import nn
from torch.nn import functional as F


def code():return sha(Path(__file__).read_bytes()+(theory()+signed()).encode())


def features(r):
    pins=r['pins']
    n=len(pins)-1
    nodes,depth=r['score']
    case=[math.log2(n+1)/6,r['controls']/8,nodes/(n+1)/24,
       math.log2(max(1,nodes))/10,depth/(n+1)/3,float(pins[0][2])/120,
       *[float(r['encoding']==k) for k in range(3)]]
    points=[]
    for j,(t,load,y,load2,flip) in enumerate(pins):
        d=t-pins[max(0,j-1)][0]
        points.append([j/n,float(j==0),float(j==n),float(t<0),t/100,math.log1p(load)/3,
                       y/100,math.log1p(load2)/3,flip,max(-1.,min(1.,d/6)),
                       max(-1.,min(1.,(y-t)/8)),math.log2(1+(j&-j))/6])
    return case,points,float(nodes)


def pack(records):
    inputs=[features(r) for r in records]
    return tuple(map(torch.tensor,zip(*inputs)))


def net(a,h,d):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,d))


def links(z,edges):
    start,end=edges.T
    return torch.cat([z[:,start],z[:,end]],2)


class Charges(nn.Module):
    """One task representation and two implementation instruments."""
    def __init__(self,width=32,heads=2):
        super().__init__()
        require(12<=width<=96 and 1<=heads<=2,'architecture')
        self.cfg=dict(width=width,heads=heads)
        self.heads=heads
        self.cell=net(12,width,width)
        self.body=nn.Sequential(nn.Linear(9+width*2,width),nn.LayerNorm(width),nn.SiLU(),
                                nn.Linear(width,width),nn.SiLU())
        self.fuse=net(width*2,width,width)
        self.edge=nn.Sequential(nn.Linear(width*2+16+4,width),nn.SiLU(),
                    nn.Linear(width,width),nn.SiLU(),nn.Linear(width,3*heads))
        self.peripheral=net(width,width,heads)
        self.global_=net(width,width,2*heads)
        self.unit=net(width*2+16+4,width,heads)

    def forward(self,h,data,index=0):
        x,v,size=data
        k=len(x)
        q=self.cell(v)
        sites=h.ends
        r=self.body(torch.cat((x,q.mean(1),q.amax(1)),1))
        z=self.fuse(torch.cat([q,r[:,None].expand(-1,v.size(1),-1)],2))
        desc=torch.cat([h.x,F.one_hot(torch.tensor(h.shape),4).float().expand(len(sites),-1)],1)
        u=torch.cat([links(z,sites),desc[None].expand(k,-1,-1)],2)
        actions=self.edge(u).view(k,len(sites),self.heads,3)[:,:,index]
        # Each internal node is also the high interval of an anchored
        # decision. Address the matching descriptor by triangular index.
        i,j=h.resources.T
        seq=(j*(j-1))//2+i
        unit=self.unit(u[:,seq])[:,:,index]
        overhead,arrival=self.global_(r).view(k,self.heads,2)[:,index].unbind(1)
        taps=self.peripheral(z)[:,:,index]
        arc,carry,entry=actions.unbind(2)
        # Conversion is bounded to keep exponential path sums finite
        # in binary64 at 64 bits. These scales are in ns and area units.
        payment=h.stagger(2.3*torch.tanh(arc)*h.x[:,0])
        through=h.stagger(.009+.105*torch.sigmoid(carry))
        start=h.stagger(.04+1.6*torch.sigmoid(entry))
        return Price(.035+3.*torch.sigmoid(unit),payment,
                      size*(.24+.78*torch.sigmoid(overhead)),through,start,
                      .008+.45*torch.sigmoid(taps),.025+.86*torch.sigmoid(arrival))


def analytic(h,data):
    x,v,size=data
    k=len(x)
    n=h.n
    mask=h.mask.float()[None].expand(k,-1,-1)
    ready=h.stagger((.46+.096*h.x[:,7]*6)[None].expand(k,-1))
    return Price(torch.full((k,h.r),1.65),mask*0.,size*.62,mask*.055,ready,
        torch.full((k,n+1),.13),torch.full((k,),.3))


def save(path,m,report,signed=False):
    weights=m.state_dict()
    if signed:
        for k,op in m.named_modules():
            if isinstance(op,nn.Linear):
                q,s=quantized(weights.pop(k+'.weight'))
                weights[k+'.q']=q
                weights[k+'.scale']=s
    return store(path,weights,dict(engine=code(),kind='interval-union',cfg=m.cfg,
             training=report,precision='int8' if signed else 'float32'))


def load(path):
    meta,weights=read(path)
    require(meta['kind']=='interval-union' and meta['engine']==code(),'changed model')
    m=Charges(**meta['cfg'])
    sub={}
    if meta['precision']=='int8':
        for k,op in m.named_modules():
            if not isinstance(op,nn.Linear):continue
            q=weights.pop(k+'.q')
            s=weights.pop(k+'.scale')
            require(q.dtype==torch.int8 and torch.isfinite(s).all() and (s>0).all(),'invalid bytes')
            weights[k+'.weight']=q.float()*s[:,None]
            sub[k]=Quantized(q,s,weights[k+'.bias'])
    else:require(meta['precision']=='float32','precision')
    require(all(torch.isfinite(v).all() for v in weights.values()),'weight error')
    m.load_state_dict(weights,strict=True)
    for k,v in sub.items():replace(m,k,v)
    return m.eval(),meta
