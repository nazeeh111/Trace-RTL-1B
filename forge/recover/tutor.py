"""Generate paired exact and partially observed minibatches for feedback experiments."""
from functools import cache
from pathlib import Path
import numpy as np
import ctypes as c
import stream

@cache
def native():
    so=c.CDLL(str(Path(__file__).resolve().with_name('libtutor.so')))
    so.tutorial.argtypes=[c.c_uint64]+[c.c_int]*4+[c.c_void_p]*5
    so.tutorial.restype=c.c_int
    return so

def draw(seed,b=128,domain=1,width=32,cex=False):
    if not (0<b<=8192 and domain in (0,1,2) and 4<=width<=256):raise ValueError('batch shape')
    x=np.empty((b,8,4),np.uint64)
    y=np.empty((b,4),np.uint64)
    care=np.empty_like(y)
    label=np.zeros((b,8,8,5),np.float32)
    meta=np.empty((b,3),np.int32)
    arr=x,y,care,label,meta
    count=native().tutorial(seed,b,domain,width,int(cex),*(z.ctypes.data for z in arr))
    if count!=b:raise ValueError('empty sample')
    return arr

def paired(seed,b,domain,width,cex,f=16):
    x,y,care,label,meta=draw(seed,b,domain,width,cex)
    return stream.features(x,y,care,f),label,meta
if __name__=='__main__':
    for j in range(3):
        random=draw(12,2048,j,32)
        exact=draw(12,2048,j,256)
        cases=draw(12,2048,j,32,True)
        assert np.allclose(cases[3].sum((1,2,3)),1)
        for arm in (random,cases):
            assert not (arm[2]&~exact[2]).any()
            assert (arm[4][:,2]==32).all()
            for ix in (0,1,3):
                assert np.array_equal(arm[ix],exact[ix])
        print(j,cases[4].mean(0),np.bincount(cases[4][:,0]))
