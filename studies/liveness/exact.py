"""An exact AVX2-hosted path for quantized decisions.

Both operands are still signed int8. For at most 1024 terms even
128*128*n fits in the consecutive-integer range of IEEE binary32.
Every product, partial sum and sum is exact, in any reduction order.
The subsequent dequantization uses the original scales. Use this
implementation only with highest-precision CPU matrix multiplication.
"""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import time,argparse,resource
from policy import Signed,torch,nn,sha,raw,check,json
import server


def code():return sha(Path(__file__).read_bytes()+server.code().encode())


def dot(a,b):
    check(a.device.type==b.device.type=='cpu' and a.dtype==b.dtype==torch.int8 and
          a.ndim==b.ndim==2 and a.size(1)==b.size(0) and 0<a.size(1)<=1024,'dot contract')
    check(not torch.is_autocast_enabled('cpu') and torch.get_float32_matmul_precision()=='highest',
          'strict binary32 required')
    return a.float()@b.float()


def forward(self,x):
    step=x.abs().amax(-1,keepdim=True).clamp_min(1.e-9)/127.
    a=(x/step).round().clamp_(-127,127).to(torch.int8).reshape(-1,x.shape[-1])
    y=dot(a,self.q.T).view(*x.shape[:-1],len(self.s))*(self.s*step)
    return y+self.b if self.b is not None else y


@contextmanager
def accelerated():
    with patch.object(Signed,'forward',forward):yield


def test(a):
    torch.manual_seed(584)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lo=0.
    hi=0.
    products=0
    elements=0
    with torch.inference_mode():
        for count in (1,32,211):
            for width,out in [(1,1),(40,40),(160,160),(160,640),(640,160),(16,40),(40,1),
                              (42,40),(48,2),(32,1),(1024,13),(1001,91)]:
                x=torch.randint(-128,128,(count,width),dtype=torch.int8)
                y=torch.randint(-128,128,(out,width),dtype=torch.int8)
                x[0].fill_(-128)
                y[0].fill_(-128)
                if out>1:y[1].fill_(127)
                got=dot(x,y.T)
                exact=(x.int()@y.int().T).float()
                check(torch.equal(exact,got),'incorrect integer reduction')
                products+=count*width*out
                elements+=count*out
                linear=Signed(nn.Linear(width,out))
                state=torch.randn(count,width)
                start=time.process_time()
                for _ in range(a.repeat):old=linear(state)
                lo+=time.process_time()-start
                with accelerated():
                    start=time.process_time()
                    for _ in range(a.repeat):new=linear(state)
                    hi+=time.process_time()-start
                check(torch.equal(new,old),'linear mismatch')
        for width in [0,1025]:
            try:dot(torch.zeros((1,width),dtype=torch.int8),torch.zeros((width,1),dtype=torch.int8))
            except ValueError:pass
            else:raise AssertionError('precision guard')
        print(dict(products=products,outputs=elements,comparisons=36,
                   reference_cpu=lo,exact_cpu=hi,repeat=a.repeat,peak=resource.getrusage(0).ru_maxrss))


def run(a):
    if a.test:
        test(a)
        return
    check(a.precision=='int8','expected a signed checkpoint runtime')
    digest=code()
    with accelerated(),patch.object(server,'code',lambda:digest):server.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('writer',nargs='?')
    p.add_argument('--file',type=Path)
    p.add_argument('--shards',type=Path)
    p.add_argument('--precision',default='int8')
    p.add_argument('--test',action='store_true')
    for k,v in dict(beam=3,limit=10,extra=0,cache=96,repeat=3).items():
        p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

