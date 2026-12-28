"""Predict the consequences of extending a partially built program.

Allow the policy to query the same terminal solver as the classical
beam. It observes no compiled AIG. Estimate both the current cost and
the attainable reduction after additional edits. Mapping and timing are
separate predictions because the exact closure ignores wires, fanout,
the technology library and control. A timing miss is a training label
and the optimizer still rejects a real timing miss.
"""
from signature import (Task,Relation,library,load,restore,profile,code as features,
      raw,sha,Path,random,require,source,fetch,db_open,resource,zlib,np,STYLES,
      options,cpu,time,Counter,settings,base64,json,argparse)
from consequence import protocol
from gauge import torch,nn,F,store,read,quantized,dynamic,replace
from dataclasses import dataclass
from audit import write
import math


def code():return sha(Path(__file__).read_bytes()+features().encode())


def encode(n,h):return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,h))


class Power(nn.Module):
    """Reuse weights for the three terminals and condition their costs jointly."""
    def __init__(self,width=64,repeats=2,kind='full'):
        super().__init__()
        self.cfg=dict(width=width,repeats=repeats,kind=kind)
        self.kind=kind
        self.column=encode(80,width)
        self.transition=encode(160,width)
        self.couple=nn.Sequential(nn.Linear(75+width*4,width*2),nn.SiLU(),nn.Linear(width*2,width))
        self.deep=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),encode(width,width)) for _ in range(repeats))
        self.price=nn.Linear(width,2)
        self.fit=nn.Linear(width,2)
        self.gain=nn.Linear(width,1)
        self.register_buffer('unit',torch.tensor([.42,.26]))

    def forward(self,x):
        # First 75 features describe the obligation. The two ordered
        # arrays of three 40-vectors are the completed inputs and the
        # functions produced by the suffix. The rest describe the edits.
        a=x[:,75:195].reshape(len(x),3,40)
        b=x[:,195:315].reshape(len(x),3,40)
        s=x[:,:75]
        t=x[:,315:]
        if self.kind=='unpriced':
            s=torch.cat((s[:,:11],torch.zeros_like(s[:,11:23]),s[:,23:]),1)
        if self.kind=='local':
            s=F.pad(s[:,:39],(0,36))
            a=torch.zeros_like(a)
            b=torch.zeros_like(b)
            t=torch.zeros_like(t)
        if self.kind=='template':
            a=torch.zeros_like(a)
            b=torch.zeros_like(b)
            s=F.pad(s[:,:11],(0,64))
            t=F.pad(t[:,32:],(32,0))
        u=self.column(torch.cat((a,b),2)).flatten(1)
        q=self.couple(torch.cat((s,u,self.transition(t)),1))
        for layer in self.deep:q=q+layer(q)
        forecast=self.price(q)
        # Price is in local-library units. Learn the remaining effect in
        # log-space. The delay head has no hand-derived timing prior.
        if self.kind in ('full','local'):
            forecast=forecast+s[:,11:12]*40.*self.unit
        immediate=forecast[:,:1]
        later=immediate-F.softplus(self.gain(q))
        mapped=forecast+self.fit(q)
        return torch.cat((immediate,later,mapped),1)


@dataclass
class Lesson:
    inputs:object
    labels:object
    mask:object
    name:str


def label(info,hardware):
    paths=info['paths']
    keys=[tuple(v['gates']) for v in paths]
    lookup={v:i for i,v in enumerate(keys)}
    q=np.zeros((len(paths),4),np.float32)
    for j,v in enumerate(paths):
        q[j,:2]=float(v['score'][0])
    for j in reversed(range(1,len(paths))):
        parent=lookup[keys[j][:-1]]
        require(parent<j,'causal path')
        q[parent,1]=min(q[parent,1],q[j,1])
    mask=np.zeros(len(q),bool)
    if hardware:
        for k,e in hardware['data']['actions'].items():
            if k=='classic':continue
            z=hardware['metrics'][e['graph']]
            if 'area' not in z:continue
            pos=lookup[tuple(e['path'])]
            q[pos,2:]=z['area'],2.-z['slack']
            mask[pos]=True
    return q,mask


def examples(a):
    b=load(a.book)
    cfg,d=source(b,a.traces)
    prepared=db_open(a.signals)
    require(json.loads(prepared.execute('select config from header where idx=0').fetchone()[0])
                  ==settings(cfg),'signal version')
    m=None
    if a.measured:
        m=db_open(a.feedback)
        require(json.loads(m.execute('select config from header where idx=0').fetchone()[0])
                     ==protocol(cfg,'bk'),'measurement settings')
    rows=[[],[]]
    timeline=[]
    y=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        key=(r['digest'],'train',i)
        v=fetch(d,key)
        z=fetch(prepared,key)
        require(v and z and v['seal']==z['seal']==sha(raw(v['data'])) and
                v['data']['parent']==r['digest'],'source '+str(i))
        bits=base64.b64decode(z['features'],validate=True)
        x=np.frombuffer(bits,'<f2').reshape(z['rows'],475)
        h=None
        if i<a.measured:
            h=fetch(m,key)
            require(h and h['parent']==key[0] and h['source']==z['seal'] and
                    sha(raw(h['data']))==h['seal'],'feedback '+str(i))
        q,mask=label(v['data'],h)
        require(len(x)==len(q) and np.isfinite(x).all() and np.isfinite(q).all(),'observations')
        held=int(r['digest'][:10],16)%11==0
        timeline.append([key[0],v['seal'],sha(bits),sha(q.tobytes()),held])
        if a.method=='shuffled' and not held:
            rng=random.Random(str(a.seed)+key[0])
            order=list(range(len(x)))
            rng.shuffle(order)
            q,mask=q[order],mask[order]
        if not held:y.update(parents=1,visited=len(x),mapped=int(mask.sum()))
        rows[held].append(Lesson(torch.from_numpy(x.astype(np.float32)),
                 torch.from_numpy(q),torch.from_numpy(mask),key[0]))
    require(len(timeline)==a.end and all(rows),'split')
    return *rows,sha(raw(timeline)),dict(y)


def save(model,path,info,q8=False):
    state={k:x.detach().contiguous() for k,x in model.state_dict().items()}
    if q8:
        for k,t in model.named_modules():
            if isinstance(t,nn.Linear):
                state[k+'.int8'],state[k+'.scale']=quantized(state.pop(k+'.weight'))
    return store(path,state,dict(kind='partial-gate-value',config=model.cfg,engine=code(),
                   meta=info,precision='int8' if q8 else 'float32'))


def recover(path):
    info,w=read(path)
    require(info['kind']=='partial-gate-value' and info['engine']==code(),'wrong field')
    cfg=info['config']
    require(4<=cfg['width']<=1024 and 0<=cfg['repeats']<=12 and
               cfg['kind'] in ('full','unpriced','local','template'),'configuration')
    net=Power(**cfg)
    modules={}
    if info['precision']=='int8':
        for k,t in net.named_modules():
            if isinstance(t,nn.Linear):
                q=w.pop(k+'.int8')
                s=w.pop(k+'.scale')
                modules[k]=dynamic(q,s,w.get(k+'.bias'))
                w[k+'.weight']=q.float()*s[:,None]
    else:require(info['precision']=='float32','weights')
    net.load_state_dict(w)
    for k,module in modules.items():replace(net,k,module)
    return net.eval(),info

