"""All optimal first gates with a two- or three-instruction horizon."""
from search import ct,pack,lru_cache,np,Path
from prior import address

@lru_cache(None)
def native():
    api=ct.CDLL(str(Path(__file__).with_name('suffix.so').resolve()))
    api.complete_suffix.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
    api.complete_suffix.restype=ct.c_int
    return api

def optimal(batch,horizon=3):
    n=len(batch[0][0])
    length=max((p.mask.bit_length()+63)//64 for x,p in batch)
    if not 2<=n<=12 or not 2<=horizon<=3 or not 1<=length<=4:raise ValueError('completion budget')
    if any(len(x)!=n or any(v<0 or v&~p.mask for v in x) for x,p in batch):raise ValueError('column')
    values=pack((item for x,p in batch for item in (*p.allowed,*x)),length)
    if values.shape!=(len(batch)*(n+4),length) or values.dtype!=np.uint64 or not values.flags.c_contiguous:
        raise ValueError('completion input')
    costs=np.empty(len(batch),np.int32)
    labels=np.empty((len(batch),len(address(n))),np.uint8)
    if native().complete_suffix(len(batch),n,length,horizon,values.ctypes.data,
                   costs.ctypes.data,labels.ctypes.data)!=1:raise ArithmeticError('oracle error')
    if ((costs>=2)!=(labels.min(1)<255)).any():raise ArithmeticError('empty oracle target')
    return costs,labels
