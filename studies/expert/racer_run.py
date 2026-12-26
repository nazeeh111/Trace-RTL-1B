"""Evaluate compact cofactor policies with a native or PyTorch backend."""
import steer
from steer import check,torch,Path,time,np,sha,actions,address
from racer import features,restore,Network,Policy,code as signature
from cofactor import HERE,C,lru_cache,WIDTH
from package import sha as file_sha
import json
import sys


def code():
    return sha(b''.join((HERE/k).read_bytes() for k in ('racer_run.py','racer_native.cpp'))+
               (steer.code()+signature()).encode())


@lru_cache(None)
def native():
    api=C.CDLL(str(HERE/'_racer_native.so'))
    f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    api.infer_cofactor.argtypes=[C.c_int]*5+[f]*4
    api.infer_cofactor.restype=C.c_int
    return api


class Runtime:
    def __init__(self,net):
        check(isinstance(net,Network) and isinstance(net.lift,torch.nn.Linear),'native requires FP32')
        self.mode=net.mode
        self.width=net.width
        parts=[net.mu,net.used/net.sd]
        for layer in (net.lift,net.center,net.pair,net.global_map,net.preference,net.length):
            parts.append(layer.weight.T)
            if layer.bias is not None:parts.append(layer.bias)
        self.weights=torch.cat([x.detach().reshape(-1) for x in parts]).numpy().copy()
        check(np.isfinite(self.weights).all(),'nonfinite weights')

    def run(self,n,x):
        b=len(x)
        count=n*(n-1)*5//2
        check(x.shape==(b,count,WIDTH),'shape')
        logits=np.empty((b,count),np.float32)
        lengths=np.empty((b,8),np.float32)
        ok=native().infer_cofactor(b,n,self.width,int(self.mode=='point'),self.weights.size,
                                   self.weights,x,logits,lengths)
        check(ok and np.isfinite(logits).all() and np.isfinite(lengths).all(),'inference')
        return logits,lengths

    def predict(self,batch):
        check(all(p.inputs==x for x,p in batch),'ordered inputs required')
        n=len(batch[0][0])
        raw,_=self.run(n,features([p for x,p in batch]))
        result=np.full((len(batch),n*n*5),-1.e4,dtype=np.float32)
        result[:,address(n)]=raw
        return result


def factory(name,path):
    if name=='cpu':return Runtime(restore(path)[0]),dict(fast=file_sha(path))
    if name=='torch':return Policy(path),dict(torch=file_sha(path))
    return steer.policy(name,path)


@torch.inference_mode()
def test(path=None):
    from twins import example
    torch.set_num_threads(1)
    torch.manual_seed(563)
    variants=[Network(width=w,mode=m) for w,m in ((8,'point'),(17,'joint'),(32,'all'),(64,'local'))]
    if path:variants.append(restore(Path(path))[0])
    counts=changed=0
    measure=[]
    for net in variants:
        data=[]
        for n in range(2,9):
            batch=[example(n,j%6+1,j*13+28,j%2==0) for j in range(13)]
            data.append((n,features(batch*3)))
        api=Runtime(net)
        delta=0
        for n,x in data:
            pred=api.run(n,x)
            target=net(torch.from_numpy(x))
            for left,right in zip(pred,target,strict=True):
                y=right.numpy()
                check(np.allclose(left,y,rtol=1.e-5,atol=5.e-5),'backend mismatch')
                delta=max(delta,float(np.abs(left-y).max()))
                changed+=int((left.argmax(1)!=y.argmax(1)).sum())
                counts+=y.size
        t=time.process_time()
        for _ in range(8):
            for n,x in data:net(torch.from_numpy(x))
        s=time.process_time()
        for _ in range(8):
            for n,x in data:api.run(n,x)
        u=time.process_time()
        measure.append(dict(width=net.width,delta=delta,tensor=s-t,native=u-s))
    print(json.dumps(dict(outputs=counts,top_changed=changed,stats=measure)))


if __name__=='__main__':
    if sys.argv[1:2]==['--test']:test(*sys.argv[2:])
    else:steer.run(steer.flags(),factory,code)
