"""Check batched attention, gate symmetries and gradient flow."""
from pins import Pins, torch, KINDS, competition, checked_corpus, read, np, Path
from generative import recover, prepare, cat, objective
from fit import checkpoint_weights, check
from types import SimpleNamespace
import tempfile
import sys


def fixture(inputs,kind):
    g=SimpleNamespace(size=7,v=torch.randn(14,14),x=torch.randn(1,13),
                      edge=torch.zeros(len(inputs),dtype=torch.long),pin=torch.tensor(inputs),
                      owner=torch.tensor([6]),dst=torch.tensor([12]),gid=torch.tensor([KINDS.index(kind+'_X1')]),
                      nout=torch.ones(14,1),arity=torch.ones(1,1))
    return g


def test(path):
    torch.set_num_threads(1)
    torch.manual_seed(41)
    g=torch.tensor([1,1,1,2,3,3,9,9])
    x=torch.randn(len(g),requires_grad=True)
    y=competition(x,g,11)
    slow=torch.cat([v.softmax(dim=0) for v in x.split([3,1,2,2])])
    torch.testing.assert_close(y[:,0],slow)
    y.abs().square().sum().backward()
    grad=x.grad.clone()
    x.grad=None
    slow.square().sum().backward()
    torch.testing.assert_close(x.grad,grad)
    for mode in ['roles','flat','unpriced']:
        net=Pins(model=mode).eval()
        for kind,equiv,other in [('AOI22',[1,0,3,2],[0,2,1,3]),
                                 ('OAI33',[5,4,3,2,1,0],[0,1,3,2,4,5]),
                                 ('AOI211',[1,0,3,2],[0,2,1,3]),
                                 ('MUX2',[0,1,2],[1,0,2]),
                                 ('MUX2',[0,1,2],[2,1,0])]:
            a=fixture(range(len(equiv)),kind)
            before=net(a)
            a.pin=torch.tensor(equiv)
            torch.testing.assert_close(before,net(a))
            a.pin=torch.tensor(other)
            after=net(a)
            if mode=='flat':torch.testing.assert_close(before,after)
            else:check((before[0]-after[0]).abs().max().item()>1.e-6,'missing pin roles')
        src=checked_corpus(path,'fit')[0][:8]
        parts=[]
        for _,_,blob in src:
            s=recover(blob)
            parts.append(prepare(s,s.seed,True,net.mode!='no-cost')[0])
        graph=cat(parts,True)
        scores,aux=net(graph)
        separate=[net(cat([item],True)) for item in parts]
        for product,ref in zip((scores,aux),zip(*separate)):
            torch.testing.assert_close(product,torch.cat(ref),atol=2.e-6,rtol=1.e-5)
        loss,_=objective(scores,aux,graph)
        loss.backward()
        check(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None),
              'invalid gradient')
        if mode!='flat':
            check(all(layer.term.weight.grad.norm().item()>0 and layer.pins.weight.grad.norm().item()>0
                      for layer in net.layers),'disconnected roles')
        with tempfile.TemporaryDirectory() as temp:
            target=Path(temp)/'net.safetensors'
            checkpoint_weights(net,target,dict(arch=dict(h=32,steps=3,model=mode)))
            torch.testing.assert_close(net(graph),read(target)(graph),rtol=0.,atol=0.)
        print(mode,len(scores),len(aux),'OK')


if __name__=='__main__':test(Path(sys.argv[1]))
