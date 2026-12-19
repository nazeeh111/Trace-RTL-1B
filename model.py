"""Tiny byte next-token model. No external pretrained inputs."""
import numpy as np
from pathlib import Path
CTX=32
def context(s):
    return list(s[-CTX:].rjust(CTX,b'\0'))

def forward(p,x):
    e,w,b,v,c=p
    flat=e[x].reshape(len(x),-1)
    h=np.tanh(flat@w+b)
    return flat,h,h@v+c

def export(path,p):
    q={}
    for i,a in enumerate(p):
        scale=max(float(np.abs(a).max()),1e-8)/127
        q[f's{i}']=np.float32(scale)
        q[f'q{i}']=np.rint(a/scale).clip(-127,127).astype('int8')
    np.savez(path,**q)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f'q{i}']*f[f's{i}'] for i in range(5)]

def rank(p,src):
    logits=forward(p,np.array([context(src)]))[2][0,49:52]
    if not np.isfinite(logits).all(): raise ValueError('invalid logits')
    return (np.argsort(-logits)+1).tolist()
