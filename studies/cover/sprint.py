"""Independent CPU runtime for compact signed message passing.

No JIT, OpenMP, graph conversion to Torch, or inference subprocess.
The exact single-edit repricing pass remains in both implementations.
"""
from rapid import (Rapid,read,HERE,Path,check,torch,np,KINDS,R,D)
from generative import infer as reference,decode_scores,recover
from actions import cpu
from functools import lru_cache
import ctypes as C
import json
import argparse


@lru_cache(None)
def native():
    dll=C.CDLL(str(HERE/'_rapid.so'))
    f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    j=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
    dll.infer_rapid.argtypes=[C.c_int]*6+[i]*7+[C.c_int,j,f,C.c_int,f,f]
    dll.infer_rapid.restype=C.c_int
    return dll


def packed(model):
    check(isinstance(model,Rapid) and (D,R)==(13,14),'model type')
    parts=[]
    def linear(m):
        parts.extend((m.weight.detach().T,m.bias.detach()))
    linear(model.port)
    linear(model.instruction)
    parts.append(model.cell.weight.detach())
    linear(model.dual)
    linear(model.second)
    linear(model.score)
    linear(model.aux)
    v=torch.cat([a.reshape(-1) for a in parts]).numpy()
    check(np.isfinite(v).all() and v.size==sum(p.numel() for p in model.parameters()),'model parameters')
    return v.copy()


class Runtime:
    def __init__(self,model):
        self.parameters=packed(model)
        self.mode=model.mode
        self.width=model.h
    def infer(self,s,sel):
        _,_,delta,refs=s.update(sel)
        current=s.pack(sel)
        seed=s.pack(s.seed)
        n,m=s.a.n,s.a.count
        logits=np.empty(m,np.float32)
        occupancy=np.empty(2*n,np.float32)
        check(s.offset.shape==(n+1,) and s.ops.shape==(m,9) and refs.shape==(2*n,)
              and s.gid.shape==(m,) and delta.shape==(m,) and s.out.ndim==1,'encoded circuit')
        ok=native().infer_rapid(self.width,n,m,len(KINDS),self.mode=='isolated',self.mode!='no-cost',
                  s.offset,s.ops,current,seed,delta,refs,s.out,len(s.out),s.gid,self.parameters,
                  self.parameters.size,logits,occupancy)
        check(ok==1 and np.isfinite(logits).all() and np.isfinite(occupancy).all(),'inference failed')
        return decode_scores(s,logits),logits,occupancy


def infer(model,s,sel):
    if isinstance(model,Runtime):return model.infer(s,sel)
    return reference(model,s,sel)


def test(data,size,model=None):
    from compare import corpus
    torch.set_num_threads(1)
    torch.manual_seed(188)
    start=cpu()
    rows,_=corpus(data,'dev')
    rows=rows[:size]
    check(len(rows)==size,'no data')
    configs=[('rapid',8),('rapid',16),('rapid',32),('no-cost',16),('isolated',8)]
    tests=[Rapid(w,1,m).eval() for m,w in configs] if model is None else [read(model)]
    packed=[Runtime(net) for net in tests]
    seen=0
    maximum=0.
    disagree=0
    changed=0
    runs=0
    totals=np.zeros(2)
    for i,(_,_,blob) in enumerate(rows):
        s=recover(blob)
        for net,serving in zip(tests,packed):
            for plan in [s.seed,s.goal]:
                t=cpu()
                pred,x,v=reference(net,s,plan)
                t1=cpu()
                other,b,z=serving.infer(s,plan)
                t2=cpu()
                if i:totals+=[t1-t,t2-t1]
                error=max(abs(x-b).max(),abs(v-z).max())
                maximum=max(maximum,float(error))
                check(np.allclose(b,x,atol=3.e-5,rtol=1.e-5) and np.allclose(v,z,atol=3.e-5,rtol=1.e-5),
                      'runtime divergence '+str(error))
                seen+=len(x)
                disagree+=int((pred!=other).sum())
                changed+=int(s.update(pred)[0]!=s.update(other)[0])
                runs+=1
    print(json.dumps(dict(circuits=len(rows),trials=runs,actions=seen,cpu=cpu()-start,
                          max_error=maximum,changed_actions=disagree,changed_price=changed,
                          tensor_cpu=totals[0],native_cpu=totals[1])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--size',type=int,default=12)
    a=p.parse_args()
    test(a.data,a.size,a.model)
