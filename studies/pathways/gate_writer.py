"""Generate a pair of locations, then write a shared wire and both users.

The recurrent cell consumes a proposed expression before predicting the
next one. Its pointer vocabulary consists of live inputs, upstream gates
and a new temporary register. The value head sees the *predicted edits*
and the old program, never the implementation of either. Inference may
query the formal join at the predicted locations only.
"""
import torch
from torch import nn
from torch.nn import functional as F
from program_state import (Path,check,np,N,PAIR,NODE,OPS,PAIRS,FORMAL_NODE,FORMAL_PAIR,
                           hashlib)
import program_state


def code():return hashlib.sha256(Path(__file__).read_bytes()+program_state.code().encode()).hexdigest()


TREATMENTS=('late','now','blind','imitate','permute','unit','links','formal_only')
NEG=-10000.


class Communicate(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.update=nn.Sequential(nn.Linear(7*width,width*2),nn.SiLU(),
                                  nn.Linear(width*2,width))
        self.norm=nn.LayerNorm(width)
    def forward(self,x,adj):
        # Positive, negative, XOR, each in both directions.
        edges=adj.flatten(1,2)@x
        messages=edges.view(len(x),6,N,-1).transpose(1,2).flatten(2)
        return self.norm(x+self.update(torch.cat((x,messages),dim=-1)))


def take(rows,index):
    """Gather from axis 1, including repeated labels in one example."""
    return rows.gather(1,index.clamp_min(0).unsqueeze(-1).expand(-1,-1,rows.size(-1)))


def pointer(states,indices):
    b,m,n,d=states.shape
    codes=indices.clamp_min(0).unsqueeze(-1).unsqueeze(-1).expand(b,m,1,d)
    return states.gather(2,codes).squeeze(2)*(indices>=0).unsqueeze(-1)


class GateWriter(nn.Module):
    def __init__(self,width=48,layers=2,mode='late'):
        super().__init__()
        check(mode in TREATMENTS and 16<=width<=128 and 1<=layers<=5,'model shape')
        self.spec=dict(width=width,layers=layers,mode=mode)
        d=width
        self.encode=nn.Sequential(nn.Linear(NODE,d),nn.SiLU(),nn.LayerNorm(d))
        self.steps=nn.ModuleList(Communicate(d) for j in range(layers))
        self.interact=nn.Sequential(nn.Linear(4*d+PAIR,d*2),nn.SiLU(),nn.Linear(d*2,d),
                                    nn.LayerNorm(d))
        self.locate=nn.Linear(d,1)
        self.slot=nn.Parameter(torch.randn(3,d)*.1)
        self.op=nn.Embedding(OPS,d)
        self.phase=nn.Embedding(3,d)
        self.cell=nn.Sequential(nn.Linear(4*d,d*2),nn.SiLU(),nn.Linear(d*2,d),nn.LayerNorm(d))
        self.history=nn.Sequential(nn.Linear(2*d,d*2),nn.SiLU(),nn.Linear(d*2,d))
        self.state_norm=nn.LayerNorm(d)
        self.reader=nn.Linear(d,OPS+2)
        self.key=nn.Linear(d,d,bias=False)
        self.query=nn.Linear(d,2*d)
        self.payoff=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,1))
        self.scale=d**-.5

    def observe(self,nodes,link,holes,pair,access):
        mode=self.spec['mode']
        if mode in ('blind','links','imitate','unit'):
            nodes=nodes.clone()
            nodes[:,:,FORMAL_NODE:]=0.
            pair=pair.clone()
            pair[:,:,FORMAL_PAIR:]=0.
        if mode=='links':
            nodes[:,:,18:32]=0.
            pair[:,:,8:12]=0.
        live=nodes[:,:,:1]
        x=self.encode(nodes)*live
        adj=torch.cat([link,link.transpose(2,3)],1)
        adj=adj/adj.sum(-1,keepdim=True).clamp_min(1.)
        for layer in self.steps:x=layer(x,adj)*live
        g=x.sum(1)/live.sum(1).clamp_min(1)
        a=take(x,holes[:,:,0])
        b=take(x,holes[:,:,1])
        h=self.interact(torch.cat([a,b,a*b,g[:,None,:].expand_as(a),pair],-1))
        valid=holes[:,:,0]>=0
        pref=self.locate(h).squeeze(-1).masked_fill(~valid,NEG)
        return x,h,access,pref

    def context(self,encoded,where):
        x,h,access,pref=encoded
        q=take(h,where)
        bank=x[:,None].expand(-1,q.size(1),-1,-1)
        available=take(access,where).bool()
        return q,bank,available,pref.gather(1,where.clamp_min(0))

    def predict(self,q,bank,available,slot):
        z=F.silu(q+self.slot[slot])
        logits=self.reader(z)
        queries=self.query(z).unflatten(-1,(2,-1))
        ptr=(queries@self.key(bank).transpose(-1,-2))*self.scale
        ptr=ptr.masked_fill(~available[:,:,:bank.size(2)].unsqueeze(-2),NEG)
        return logits[:,:,:OPS],logits[:,:,OPS:],ptr[:,:,0],ptr[:,:,1]

    def consume(self,q,bank,tokens):
        k,s,a,b=tokens.unbind(-1)
        z=self.cell(torch.cat([self.op(k.clamp_min(0)),self.phase(s+1),
                               pointer(bank,a),pointer(bank,b)],-1))
        nxt=self.state_norm(q+self.history(torch.cat([q,z],-1)))
        return nxt,z

    def forward(self,nodes,link,holes,pair,access,labels,steps):
        enc=self.observe(nodes,link,holes,pair,access)
        return self.replay(enc,labels,steps)

    def replay(self,encoded,labels,steps):
        q,bank,available,selected=self.context(encoded,labels)
        start=q
        out=[]
        for j in range(3):
            out.append(self.predict(q,bank,available,j))
            tokens=steps[:,:,j]
            q,signal=self.consume(q,bank,tokens)
            if j==0:
                bank=torch.cat((bank,signal.unsqueeze(2)),2)
                available=available.clone()
                available[:,:,N]=tokens[:,:,0]>0
        score=self.payoff(torch.cat([q,start],-1)).squeeze(-1)
        return encoded[-1],out,score


def target(u,base,valid,mode,shuffled=None):
    """Do not use measured costs for either imitation control.

    Under late credit the first edit gets the best outcome including
    itself. Under immediate credit it gets only its own cost. All second
    edits have the same label under both. The permutation control moves
    the costs across eligible siblings while preserving the parent.
    """
    if mode in ('imitate','formal_only','unit'):
        c=u[:,:,3 if mode=='unit' else 2]
        anchor=c.masked_fill(~valid,0.).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
    else:
        c=u[:,:,0 if mode=='now' else 1]
        anchor=base[:,None]
        c=torch.where(c>=0,c,anchor*1.25+1.)
        if mode=='permute':
            check(shuffled is not None,'permutation')
            c=c.gather(1,shuffled)
    gain=(anchor-c)/anchor.clamp_min(.266)
    return gain.clamp(-.6,.6).masked_fill(~valid,-2.)


def likelihood(prediction,labels,steps):
    where,seq,value=prediction
    location=F.log_softmax(where,dim=-1).gather(1,labels.clamp_min(0))
    cost=torch.zeros_like(location)
    count=torch.zeros_like(location)
    correct=torch.ones_like(location,dtype=torch.bool)
    for j,group in enumerate(seq):
        for k,v in enumerate(group):
            answer=steps[:,:,j,k]
            mask=answer>=0
            lp=F.log_softmax(v,dim=-1).gather(2,answer.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            cost=cost+lp*mask
            count=count+mask
            correct&=(~mask)|(v.argmax(-1)==answer)
    return location,cost/count.clamp_min(1),value,correct


def action_score(pred,labels,steps,scale=1.):
    loc,edit,value,_=likelihood(pred,labels,steps)
    return (loc+3*edit+scale*value).masked_fill(labels<0,NEG)


def loss(pred,labels,steps,u,base,mode,shuffled=None):
    valid=labels>=0
    gain=target(u,base,valid,mode,shuffled)
    location,parts,value,correct=likelihood(pred,labels,steps)
    # Tie targets share probability. The relative cost treatment gives a
    # 10-point advantage 7.4 times the weight of an equal-area sibling.
    target_weight=(gain*20).masked_fill(~valid,NEG).softmax(dim=1)
    logp=location+3*parts
    merit=logp+value
    objective=-((logp*target_weight).sum(1))
    rank=F.log_softmax(merit.masked_fill(~valid,NEG),dim=1)
    objective=objective-.7*(target_weight*rank).sum(1)
    fit=F.smooth_l1_loss(value,gain*10,reduction='none')
    objective=objective+.75*((fit*valid).sum(1)/valid.sum(1).clamp_min(1))
    with torch.no_grad():
        chosen=merit.masked_fill(~valid,NEG).argmax(1,keepdim=True)
        immediate=target(u,base,valid,'now')
        late=target(u,base,valid,'late')
        def selected(g):return g.gather(1,chosen).squeeze(1)
        place=pred[0].argmax(1,keepdim=True)
        top=(late==late.amax(1,keepdim=True))&valid
        found=((labels==place)&top)
        ties=valid&(late!=late.amax(1,keepdim=True))
        summary=torch.stack([torch.ones_like(base),objective.detach(),
                selected(immediate),selected(late),immediate.amax(1),late.amax(1),
                found.any(1).float(),(found&correct).any(1).float(),
                ties.any(1).float(),(ties.any(1)&(selected(late)==late.amax(1))).float(),
                selected(late).clamp_min(0),late.amax(1).clamp_min(0)],dim=1)
    return objective.mean(),summary

