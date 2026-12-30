"""Choose a speculative question by the predicted upside of its answer.

One inexpensive controller decides which rival suffixes deserve construction.
A fixed or learned physical forecast then admits profitable edits. The final
graph can combine edits taken from different provisional continuations.
"""
from pathlib import Path
import json
import numpy as np
from contrasts import WIDTH
from domain import sha,checked

ARCH = (WIDTH*2,24,12,4)


def paired(rows):
    x = np.asarray(rows,np.float32)
    return np.concatenate([x[...,1:,:],x[...,1:,:]-x[...,:1,:]],axis=-1)


def decode(z):
    odds = z[...,::2].clip(-8.,8.)
    scale = z[...,1::2].clip(-2.5,2.)
    return np.exp(scale)/(1.+np.exp(-odds))


class Opportunity:
    def __init__(self,path):
        self.key = sha(Path(path).read_bytes())
        with np.load(path,allow_pickle=False) as data:
            self.meta = json.loads(data['header'].tobytes())
            self.norm = data['norm']
            self.layers = [(data[f'w{k}'],data[f'b{k}']) for k in range(3)]
        checked(self.norm.shape==(2,ARCH[0]),'query scaling')
        for (w,b),n,m in zip(self.layers,ARCH[:-1],ARCH[1:],strict=True):
            checked(w.shape==(n,m) and b.shape==(m,),'query dimensions')

    def forward(self,x):
        z = (x-self.norm[0])*self.norm[1]
        for j,(w,b) in enumerate(self.layers):
            z = z@w+b
            if j<2:
                np.maximum(z,0.,out=z)
        return decode(z)

    def __call__(self,rows):
        return self.forward(paired(rows))
