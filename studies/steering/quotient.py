"""Synthesize shared internal control predicates from a routing table.

An encoded word is assigned to each distinct row within an output block.
The original controls compute its word, then the word selects data. Words
that cannot occur are private intermediate values. Every setting of the
original controls is always specified and independently checked.
"""
from routing import (Path,Graph,Table,selector,render,join,check,verify,
                     sha,np,version,raw,uniform,bitlist)
from itertools import combinations
from collections import defaultdict
from dataclasses import dataclass


def revision():
    return sha(Path(__file__).read_bytes()+version().encode())


def restricted(t,lanes):
    """Exactly project irrelevant controls, preserving the live order."""
    rows=t.data[:,lanes]
    x=np.arange(len(rows))
    live=tuple(i for i in range(t.selectors) if np.any(rows!=rows[x^(1<<i)]))
    mask=sum(1<<i for i in live)
    sel=x[(x&mask)==x]
    return live,rows[sel].copy()


def histogram(matrix):
    """Equality classes numbered by the first member in original order."""
    _,first,indices=np.unique(matrix,axis=0,return_index=True,return_inverse=True)
    order=first.argsort()
    return first[order],order.argsort()[indices.reshape(-1)]


def support(rows):
    ind=np.arange(len(rows))
    return np.stack([(rows!=rows[ind^(1<<i)]).any(0)
                  for i in range(len(rows).bit_length()-1)]).T


def buckets(t,method):
    """Each method partitions the entire output, including constant lanes."""
    d=t.data
    all_ids=tuple(range(t.width))
    if method=='together':return (all_ids,)
    if method=='support':keys=[tuple(r) for r in support(d)]
    elif method=='sharing':
        keys=[histogram(col[:,None])[1].tobytes() for col in d.T]
    elif method=='variety':
        keys=[(len(set(col))-1).bit_length() for col in d.T.tolist()]
    elif method=='economy':
        keys=[0 if len(set(col))>3 else 1 for col in d.T.tolist()]
    else:raise ValueError('partition')
    groups=defaultdict(list)
    for key,i in zip(keys,all_ids):groups[key].append(i)
    return tuple(tuple(g) for g in groups.values())


def truth(array):
    return int.from_bytes(np.packbits(array,bitorder='little').tobytes(),'little')


def pack(x,axes):
    result=np.zeros_like(x)
    for j,i in enumerate(axes):result|=((x>>i)&1)<<j
    return result


def projected(first,k):
    """Choose dense codes that preserve as many address bits as possible.

    A coordinate may be reused for free only if it is constant on each
    class. The actual predicates are generated from the full code table.
    """
    n=(len(first)-1).bit_length()
    if n==k:return first.copy()
    _,axes=max((len(set(pack(first,cols).tolist())),cols)
                for cols in combinations(range(k),n))
    codes=pack(first,axes)
    free=set(range(1<<n))
    duplicate=[]
    for i,v in enumerate(codes):
        if v not in free:duplicate.append(i)
        else:free.remove(v)
    for i in duplicate:
        v=int(codes[i])
        codes[i]=min(free,key=lambda w:((w^v).bit_count(),w))
        free.remove(codes[i])
    return codes


def geometric(rows):
    """Order unique rows by recurring signed data displacements.

    Positions are inferred from equal literals in different lanes. In
    particular no arithmetic meaning is attached to a wire identifier.
    """
    total=len(rows)
    # Use the relative offsets to a row with many distinct data literals.
    width=rows.shape[1]
    selected=max(range(total),key=lambda m:len(set(rows[m].tolist())-{0,1}))
    inverse=defaultdict(list)
    for i,v in enumerate(rows[selected]):
        if v>1:inverse[int(v)].append(i)
    def place(j):
        shifts=defaultdict(int)
        for i,v in enumerate(rows[j]):
            loc=inverse.get(int(v))
            if not loc or len(loc)>8:continue
            for pos in loc:shifts[pos-i]+=1
        if not shifts:return width+j,0,j
        offset=min(shifts,key=lambda v:(-shifts[v],abs(v),v))
        return offset,-shifts[offset],j
    return np.argsort(sorted(range(total),key=place))


@dataclass
class Word:
    lanes:tuple
    live:tuple
    decode:tuple
    data:np.ndarray
    kind:str

    @property
    def bits(self):return len(self.decode)


def word(t,lanes,encoding):
    live,d=restricted(t,lanes)
    n=len(live)
    if not n:return Word(lanes,live,(),d,'constant')
    if encoding in ('wire','explicit'):
        return Word(lanes,live,tuple(truth((np.arange(len(d))>>i)&1) for i in range(n)),d,encoding)
    first,classes=histogram(d)
    values=d[first]
    count=len(first)
    width=(count-1).bit_length()
    if encoding=='project':code=projected(first,n)
    elif encoding=='dense':code=np.arange(count)
    elif encoding=='spatial':code=geometric(values)
    else:raise ValueError('unknown encoding')
    check(len(set(code))==count and min(code)>=0 and max(code)<1<<width,'code collision')
    # Fill unused internal words by folding the highest address bit.
    coded=np.full(1<<width,-1,np.int32)
    coded[code]=np.arange(count)
    for i in np.flatnonzero(coded<0):
        for j in range(width-1,-1,-1):
            other=i^(1<<j)
            if coded[other]>=0:break
        coded[i]=max(0,coded[other])
    chosen=code[classes]
    result=values[coded]
    check(np.array_equal(d,result[chosen]),'bad recoding')
    return Word(lanes,live,tuple(truth((chosen>>i)&1) for i in range(width)),result,encoding)


def paint(g,t,w,moves,cache):
    if not w.bits:
        check(not moves,'constant program')
        return w.data[0].tolist()
    keys=tuple(2*(i+t.inputs+1) for i in w.live)
    if w.kind=='explicit':
        check(not moves,'explicit program')
        memo={}
        return [join(g,keys,tuple(row),memo,cache) for row in w.data.T.tolist()]
    signals=tuple(selector(g,keys,x,cache) for x in w.decode)
    return render(g,signals,w.data,moves)


def emit(t,program):
    g=Graph(t.selectors+t.inputs)
    g.out=[None]*t.width
    cache={}
    for lanes,mode,plan in program:
        ids=tuple(lanes)
        check(len(ids)>0 and len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<t.width,'lanes')
        w=word(t,ids,mode)
        values=paint(g,t,w,plan,cache)
        for i,val in zip(ids,values,strict=True):
            check(g.out[i] is None,'lane written twice')
            g.out[i]=val
    check(all(v is not None for v in g.out),'missing lane')
    return verify(t,g.prune())


def guide(w,inputs,method='axial',net=None,index=0):
    if w.bits==0 or w.kind=='explicit':return (),0
    if w.bits==1:return ((1,0),),1
    if method=='axial':
        from oracle import DP
        dp=DP(w.data)
        return sorted(dp.options)[index][1],dp.work
    if method=='choice':
        from chooser import decode
        _,plan,n=decode(net,Table(w.bits,inputs,w.data),True,index)
        return plan,n
    if method=='greedy':
        from oracle import greedy
        return greedy(w.data)[1],0
    if method=='binary':return uniform(w.bits),w.bits
    raise ValueError('guide')


def compose(t,method,encoding,base='axial',net=None,index=0):
    groups=buckets(t,method)
    result=[]
    work=0
    for lanes in groups:
        w=word(t,lanes,encoding)
        plan,expanded=guide(w,t.inputs,base,net,index)
        work+=expanded
        result.append((lanes,encoding,plan))
    return result,work


if __name__=='__main__':
    from tablegen import create,FAMILIES
    import time
    n=0
    start=time.process_time()
    for family in FAMILIES['train']:
        for j in range(5):
            t=create(family,j)
            if t is None:continue
            for encoding in ['wire','explicit','dense','project','spatial']:
                for method in ['together','support','sharing','variety','economy']:
                    p,steps=compose(t,method,encoding,'binary')
                    net=emit(t,p)
                    n+=1
    print('verified',n,'programs',round(time.process_time()-start,3))
