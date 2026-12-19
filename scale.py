"""Causal Transformer scaling check. The large shape is counted on meta only."""
import os,time,resource,json
import torch
from torch import nn
from torch.nn import functional as F
from bench import designs,candidates,Path

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads=heads
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.norm1=nn.LayerNorm(d)
        self.norm2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).view(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(att.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(self.norm2(x))

class Decoder(nn.Module):
    def __init__(self,d,heads,layers,length):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.pos=nn.Embedding(length,d)
        self.blocks=nn.Sequential(*(Block(d,heads) for _ in range(layers)),nn.LayerNorm(d))
        self.head=nn.Linear(d,256,bias=False)
    def forward(self,x):
        return self.head(self.blocks(self.emb(x)+self.pos(torch.arange(x.size(1),device=x.device))))

def count(model):
    return sum(p.numel() for p in model.parameters())

def main():
    Path('runs').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(11)
    with torch.device('meta'):
        large=count(Decoder(2048,16,20,2048))
    def build():
        m=Decoder(64,4,2,96)
        return m,torch.optim.AdamW(m.parameters(),lr=.003)
    m,opt=build()
    data=torch.tensor([list(candidates(n,o)[0].encode()) for n,o in designs('train')])
    def update(m,opt):
        opt.zero_grad()
        logits=m(data[:,:-1])
        loss=F.cross_entropy(logits.flatten(0,1),data[:,1:].flatten())
        loss.backward()
        opt.step()
        return loss.item()
    t=time.monotonic()
    losses=[]
    for i in range(40):
        losses.append(update(m,opt))
        if i==19:
            torch.save(dict(step=i+1,model=m.state_dict(),optimizer=opt.state_dict()),'weights/recovery.tmp')
            os.replace('weights/recovery.tmp','weights/pilot-step20.pt')
    seconds=time.monotonic()-t
    state=torch.load('weights/pilot-step20.pt',weights_only=True)
    restored,optim=build()
    restored.load_state_dict(state['model'])
    optim.load_state_dict(state['optimizer'])
    for i in range(state['step'],40):update(restored,optim)
    assert all(torch.equal(a,b) for a,b in zip(m.parameters(),restored.parameters()))
    m.eval()
    torch.save(m.state_dict(),'weights/pilot-decoder.pt')
    quant=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
    with torch.no_grad():
        traced=torch.jit.trace(quant,data[:1,:-1])
        traced.save('runs/pilot-decoder-int8.ts')
        z=torch.jit.load('runs/pilot-decoder-int8.ts')(data[:,:-1])
        assert torch.isfinite(z).all()
        agree=(z.argmax(-1)==m(data[:,:-1]).argmax(-1)).float().mean().item()
    r=resource.getrusage(resource.RUSAGE_SELF)
    stats=dict(meta_only_parameters=large,pilot_parameters=count(m),seconds=seconds,
        tokens_s=40*data[:,:-1].numel()/seconds,loss=losses,recovery=True,
        train_top1_agreement=agree,peak_kib=r.ru_maxrss,cpu_s=r.ru_utime+r.ru_stime)
    Path('results/decoder.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
