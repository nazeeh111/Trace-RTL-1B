"""Bit-parallel input traces and unordered program supervision."""
from pathlib import Path
from functools import cache
import numpy as np
import ctypes as c

@cache
def lib():
    so=c.CDLL(str(Path(__file__).resolve().with_name('sample.so')))
    so.generate.argtypes=[c.c_uint64]+[c.c_int]*5+[c.c_void_p]*5
    so.generate.restype=c.c_int
    so.features.argtypes=[c.c_int]*3+[c.c_void_p]*4+[c.c_int]
    so.features.restype=None
    return so

@cache
def cofactor():
    so=c.CDLL(str(Path(__file__).resolve().with_name('libcofactor.so')))
    so.derivatives.argtypes=[c.c_int]*3+[c.c_void_p]*4
    so.derivatives.restype=None
    return so

def features(x,y,care,f=16):
    x=np.ascontiguousarray(x,np.uint64)
    y=np.ascontiguousarray(y,np.uint64)
    care=np.ascontiguousarray(care,np.uint64)
    b,n,l=x.shape
    if not 1<=n<=24 or not 1<=l<=256 or y.shape!=care.shape or y.shape!=(b,l) or f not in [8,16,40]:raise ValueError('trace shape')
    if f==40:
        core=features(x,y,care,16)
        extra=np.empty((b,n,n,24),np.float32)
        cofactor().derivatives(b,n,l,x.ctypes.data,y.ctypes.data,care.ctypes.data,extra.ctypes.data)
        return np.concatenate([core,extra],-1)
    feat=np.empty((b,n,n,f),np.float32)
    lib().features(b,n,l,x.ctypes.data,y.ctypes.data,care.ctypes.data,feat.ctypes.data,f)
    return feat

def batch(seed,b=256,n=8,lo=2,hi=6,mode=1,f=16):
    if not 3<=n<=24 or not 1<=lo<=hi<=min(18,n-1) or not 1<=b<=100000:raise ValueError('grammar shape')
    x=np.empty((b,n,1),np.uint64)
    y=np.empty((b,1),np.uint64)
    care=np.empty_like(y)
    labels=np.zeros((b,n,n,5),np.float32)
    sizes=np.empty(b,np.int32)
    count=lib().generate(seed,b,n,lo,hi,mode,x.ctypes.data,y.ctypes.data,care.ctypes.data,labels.ctypes.data,sizes.ctypes.data)
    if count!=b:raise ValueError('generation failed')
    return features(x,y,care,f),labels,sizes
