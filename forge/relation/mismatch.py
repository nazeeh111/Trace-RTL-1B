"""Distances to partial Boolean decoders, computed without the teacher."""
from search import np,ct,lru_cache,Path,pack
from prior import address,encode
from operand import Empty,PURE,torch,fingerprint
import hashlib

def signature():
    p=Path(__file__)
    return hashlib.sha256(p.read_bytes()+p.with_suffix('.cpp').read_bytes()+fingerprint().encode()).hexdigest()

@lru_cache(None)
def native():
    m=ct.CDLL(str(Path(__file__).with_name('libmismatch.so').resolve()))
    m.mismatches.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    m.mismatches.restype=ct.c_int
    return m

def distance(batch):
    n=len(batch[0][0])
    length=max((p.mask.bit_length()+63)//64 for _,p in batch)
    if not 2<=n<=20 or length>4 or any(len(x)!=n for x,p in batch):raise ValueError('arity')
    data=pack((v for x,p in batch for v in (*p.allowed,*x)),length)
    if data.shape!=(len(batch)*(n+4),length) or not data.flags.c_contiguous:raise ValueError('layout')
    z=np.empty((len(batch),len(address(n)),28),np.float32)
    if native().mismatches(len(batch),n,length,data.ctypes.data,z.ctypes.data)!=1:raise ArithmeticError('score')
    if not np.isfinite(z).all() or z.min()<0 or z.max()>1:raise ArithmeticError('distance')
    return z

def guess(d):
    # Compare to fixed use of exactly the same signals. Prefer closing the
    # relation with one more gate, then favor low-cost encodings.
    return -(9*d[...,18]+4*d[...,23]+3*d[...,0]+2*d[...,6]+2*d[...,12]+d[...,26])

class Rule:
    def __init__(self,model=None,strength=1.):
        self.model=model
        self.strength=strength
    def predict(self,batch):
        n=len(batch[0][0])
        a=self.model.predict(batch) if self.model is not None else np.full((len(batch),5*n*n),-1.e4,np.float32)
        idx=address(n)
        if self.model is None:a[:,idx]=0.
        a[:,idx]+=self.strength*guess(distance(batch))
        return a
