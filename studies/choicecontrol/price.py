"""Inference uses only small NumPy matrices. No tools are invoked."""
from pathlib import Path
import json
import numpy as np
from domain import checked, raw, sha
from responses import BASE, SIZE

ARCH = (SIZE,64,32,2)
BOUNDS = (-1.70,.80)
BIAS = (-.18,-.25)


class Price:
    def __init__(self,path):
        self.path = Path(path)
        self.key = sha(self.path.read_bytes())
        with np.load(self.path,allow_pickle=False) as d:
            self.meta = json.loads(d['header'].tobytes())
            self.norm = d['norm']
            self.banks = [(d[f'w{j}'],d[f'b{j}']) for j in range(len(ARCH)-1)]
        checked(self.norm.shape==(2,SIZE),'normalization')
        for (w,b),n,m in zip(self.banks,ARCH[:-1],ARCH[1:],strict=True):
            checked(w.shape==(n,m) and b.shape==(m,),'weights')
        checked(all(np.isfinite(v).all() for v in [self.norm,*sum(
            ([w,b] for w,b in self.banks),[])]),'nonfinite weights')

    def __call__(self,data):
        x = (np.asarray(data,np.float32)-self.norm[0])*self.norm[1]
        for j,(w,b) in enumerate(self.banks):
            x = x@w+b
            if j<len(self.banks)-1:
                np.maximum(x,0.,out=x)
        x += np.asarray(BIAS,np.float32)
        return np.exp(np.clip(x,*BOUNDS))
