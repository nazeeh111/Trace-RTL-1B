"""Compare compressed and original scalar problems at every care row."""
from scalar_bridge import lift,lower,Guard,axes,verify,supported
from build import Task
from operand import Policy,Path,torch
import random

def main():
    torch.set_num_threads(1)
    rng=random.Random(883)
    probes=[]
    for n in range(3,13):
        full,x=axes(n)
        for i in range(5):
            h=rng.randrange(n)
            mask=full if not i else rng.getrandbits(1<<n)
            a,b,c=rng.sample(range(n),3)
            y=(x[a]&x[b])^x[c]
            t=Task(x,y,mask,5)
            if not i:probes.append(t)
            for code in ('free','copy','zero'):
                if n>8:assert not supported(x[:h]+x[h+1:],full,x[h])
                p,order=lift(t,code)
                assert p.mask.bit_length()<=256
                for bit in range(1<<n):
                    if not (mask>>bit)&1:continue
                    row=sum(((bit>>j)&1)<<k for k,j in enumerate(order))
                    target=(y>>bit)&1
                    codes={s for s,w in enumerate(p.allowed) if (w>>row)&1}
                    assert codes and {s&1 for s in codes}=={target}
    base=Path(__file__).resolve().parents[1]/'weights'/'operand-early.safetensors'
    for code in ('free','copy','zero'):
        net=Guard(Policy(base),coding=code)
        programs,cost=net.separate(probes,4,47)
        assert cost>0 and any(programs)
        for item,t in zip(programs,probes):
            if item:assert verify(t,item)
        repeat,new=net.separate(probes,4,47)
        assert repeat==programs and new==0
    m,cols=axes(10)
    y=0
    for v in cols:y^=v
    assert lift(Task(cols,y,m,6),'free') is None
    print('150 projected relations and three scalar encoding replays passed')

if __name__=='__main__':main()
