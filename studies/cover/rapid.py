"""Two passes over signed cell alternatives, with a shared demand bottleneck.

A production reads one port embedding per input and one per output.
Aggregate supply offers and consumption requests independently. Only the
signed-signal state sees both polarities before a second gate emission.
The restricted width and operations also admit a single-thread SIMD path.
"""
from fit import torch, Path, check, HERE, digest, np, json, load_file
from generative import KINDS, D, R, sum_at, opposite, nn, F
from safetensors import safe_open
import argparse


class Rapid(nn.Module):
    def __init__(self,h=16,steps=1,model='rapid'):
        super().__init__()
        check(steps==1 and h in (8,16,32) and model in ('rapid','no-cost','isolated'),'architecture')
        self.mode=model
        self.h=h
        self.port=nn.Linear(R,2*h)
        self.instruction=nn.Linear(D,h)
        self.cell=nn.Embedding(len(KINDS),h)
        self.dual=nn.Linear(5*h,2*h)
        self.second=nn.Linear(h,h)
        self.score=nn.Linear(2*h,1)
        self.aux=nn.Linear(2*h,1)

    def pins(self,g,state):
        source,dest=state.chunk(2,1)
        inputs=sum_at(source[g.pin],g.edge,len(g.x))*g.arity
        return inputs+dest[g.dst]

    def forward(self,g):
        state=F.relu(self.port(g.v))
        independent=self.instruction(g.x)+self.cell(g.gid)
        proposals=F.relu(independent+self.pins(g,state))
        offers=sum_at(proposals,g.dst,len(state))*g.nin
        requests=sum_at(proposals[g.edge],g.pin,len(state))*g.nout
        graph=torch.cat((offers,opposite(offers),requests),1)
        if self.mode=='isolated':graph=torch.zeros_like(graph)
        message=F.relu(self.dual(torch.cat((state,graph),1)))
        change=F.relu(self.second(proposals)+self.pins(g,message))
        return self.score(torch.cat((proposals,change),1))[:,0],self.aux(message)[:,0]


def read(path):
    with safe_open(str(path),framework='pt') as fp:
        config=json.loads(fp.metadata()['config'])
    net=Rapid(**config['arch'])
    net.load_state_dict(load_file(path),strict=True)
    check(all(torch.isfinite(x).all() for x in net.parameters()),'nonfinite policy')
    return net.eval()


def train(a):
    import learn
    import paths
    import pins
    old=(learn.Policy,learn.read_model,learn.identity,learn.price,learn.corpus)
    try:
        learn.Policy=Rapid
        learn.read_model=read
        keys=['rapid.py','pins.py','paths.py','paths.cpp']
        learn.identity=lambda:dict(old[2](),**{k:digest(HERE/k) for k in keys})
        learn.price=lambda z,items,temp:paths.expected(z,items,temp,a.paths,a.phase)
        learn.corpus=pins.checked_corpus
        learn.run(a)
    finally:
        learn.Policy,learn.read_model,learn.identity,learn.price,learn.corpus=old


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','out'):p.add_argument(k,type=Path)
    p.add_argument('--objective',choices=('imitation','area','mixed'),default='mixed')
    p.add_argument('--model',choices=('rapid','no-cost','isolated'),default='rapid')
    for name,value in dict(seed=643,width=16,steps=1,epochs=12,batch=20000,pause=-1,stop=1200,
                           ratio=3.,temp=.55,alpha=10.,lr=.005,paths=2,phase=61).items():
        p.add_argument('--'+name,type=type(value),default=value)
    p.add_argument('--static',action='store_true')
    train(p.parse_args())
