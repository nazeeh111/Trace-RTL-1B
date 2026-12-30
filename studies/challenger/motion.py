"""Place the shifter at a selected term of the readout basis.

One mask may be the first operand or its complement. In this case, run
the movement stages through that term alone. Other masks and the carry
use the original inputs. Suppress all other terms in a movement mode,
and select the sign of the injected term through the response pulse.

A second variation gates the shifted word either at the input or at
the output of the movement network. A gated word becomes one new
disjunct before, or after, the final XOR.
"""
from response_basis import (Basis,Factored,Site,Graph,Control,require,sha,raw,Path,dataclass,
    replace,methods,combine,mask,read,argparse,reference,cpu,resource,library,
    torch,tree_of,code as factoring)
from splice_bus import code as stages


def code():return sha(Path(__file__).read_bytes()+(stages()+factoring()).encode())


def component(block,d,kind):
    require(kind in ('term','before','after','late'),'shift position')
    q=block.choice
    moves=mask(bool(m) for m in d.moves)
    positions=[i for i,v in enumerate(block.terms) if v in ((3,12) if q.axis else (5,10))]
    pos=-2 if kind=='late' else -1
    packed=[v&~moves for v in block.packed]
    inverse=block.invert_y
    if kind=='term' and positions:
        pos=positions[0]
        t=block.terms[pos]
        polarity=int(t in (3,5))^(0 if q.axis else q.neg)
        packed[pos]|=moves
        if q.axis:inverse&=~moves
        if polarity:
            packed[4]|=moves
            packed[5]|=moves
    return replace(block,packed=tuple(packed),invert_y=inverse),pos


@dataclass
class Inject:
    d:object
    block:object
    tree:object
    position:int
    gate_input:bool

    def insert(self,g,ctrl,words,net,order):
        require(not order,'direct injection')
        move=ctrl.signal(self.d.moves)
        stage=tuple(words[0])
        direct=self.position>=0
        if not direct and self.gate_input:
            stage=tuple(g.AND(move,v) for v in stage)
        for f in net.layers(g,ctrl,words,self.d,serial=direct):stage=f(stage)
        if not direct and not self.gate_input:
            stage=tuple(g.AND(move,v) for v in stage)
        return self.block.wires(ctrl,words,self.tree,feed=(stage,self.position))[0]

    def graph(self,net):
        a,b,c=self.d.axes()
        g=Graph(self.d.m+2*self.d.w)
        ctrl=Control(g,tuple(i*2 for i in c))
        words=tuple(tuple(i*2 for i in row) for row in (a,b))
        g.out=list(self.insert(g,ctrl,words,net,()))
        return g.prune()


def create(site,q,t,placement,network=None):
    d=site.d
    require(d and not site.taps,'motion integration')
    block=Factored.construct(d.specification(False),q)
    core,i=component(block,d,placement)
    assembly=Inject(d,core,tree_of(site.w,t),i,placement=='before')
    name=network or 'rotate1.'+str((d.k+1)//2)
    net=dict(methods(d.k))[name]
    if site.rec:return combine(site.rec,assembly,net,())[0]
    return assembly.graph(net)


def test(a):
    rows=read(a.book)['parts']['train']
    ts=cpu()
    count=0
    for i,row in enumerate(rows[:3200]):
        if row['family'] not in ('arith','logic','compare'):continue
        site=Site.synthetic(row,True)
        trials=[]
        for j in range(a.count):
            q=Basis(j%2,j//2%2,j%3,j%2,0,j//3%3,(j//4)%3,(j//2)%3,j%2)
            tree=('linear','early','bk')[j%3]
            kind=('term','term','before','after','late')[j%5]
            net='reverse0' if j%2 else None
            g=create(site,q,tree,kind,net)
            trials.append((g,dict(graph=sha(g.binary()))))
        result=site.evaluate(trials)
        count+=1
        print(i,site.w,row['family'],result,len(trials),round(cpu()-ts,2),resource.getrusage(0).ru_maxrss,
              flush=True)
        if count>=a.stop:break


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--stop',type=int,default=2)
    p.add_argument('--count',type=int,default=5)
    torch.set_num_threads(1)
    test(p.parse_args())

