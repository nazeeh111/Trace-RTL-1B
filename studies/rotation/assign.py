"""One control decomposition, 2^k different switch cut tables.

For an output y and an m-bit displacement d, execute the chosen subset
of additions in any order. The current intermediate wire is y+(d&S)
modulo the word length. Hence pull back the padding by this same map.
We count distinct Shannon nodes under a fixed decode order, and
price each as a unit. This proxy ignores partial sharing inside muxes,
technology mapping and logic removed beyond a constant fill.
"""
from windows import (Motion,Path,load,restore,shifts,code as corpus,sha,raw,
       np,require,cpu,time,Counter,resource,argparse,json,random,replace)
from circuit import (basis,cof,Plan,emit,build,prove,Graph,packed,db_open,
       zlib,lru_cache,compile)


def code():return sha(Path(__file__).read_bytes()+corpus().encode())


def plan(k,subset,order=0,reverse=False):
    # Selected layers always act on output paths before the mask.
    # The set is a vector of decisions, one for each shift distance.
    s=list(range(k))
    if not reverse:s.reverse()
    q=tuple(sorted(s,key=lambda i:not ((subset>>i)&1)))
    return Plan(q,(1,)*k,subset.bit_count(),decode=tuple(order) if order else ())


def mask_family(s):
    # Fully visible result. Dead destinations in a half-word variant
    # are conservatively extended here for feature computation only.
    m=s.width
    amounts=np.asarray(s.offsets,np.int32)%m
    mask=(s.image()==-1)
    u=np.arange(m)
    shifted=(u[None,None,:]-(amounts[None,:,None]&u[:,None,None]))%m
    padded=np.take_along_axis(mask[None,:,:],shifted,axis=2)
    encoded=np.packbits(padded,axis=1,bitorder='little').transpose(0,2,1)
    return tuple(tuple(int.from_bytes(v,'little') for v in row) for row in encoded)


class Decoder:
    """Canonical complemented edges and shared Shannon nodes."""
    def __init__(self,ctrl,order):
        self.d=ctrl
        self.order=order
        self.full,pins=basis(ctrl)
        self.zero=(0,0,0,0)
        self.memo={0:self.zero,self.full:self.zero}
        for v in pins:
            self.memo[v]=self.zero
            self.memo[self.full^v]=self.zero
        self.n=0

    def resolve(self,t):
        q=self.memo.get(t)
        if q is not None:return q
        for i in self.order:
            a,b=cof(self.d,t,i)
            if a!=b:break
        else:raise ValueError('missing variable')
        x=self.resolve(a)
        y=self.resolve(b)
        constant=a in (0,self.full) or b in (0,self.full)
        inv=a^b==self.full
        # One 3-AND XOR or mux, or a single AND with literal.
        # Counting mux bodies separately ignores sharing of *parts*
        # of two otherwise distinct muxes.
        h=max(x[3],y[3])+(1 if constant else 2)
        j=1<<self.n
        self.n+=1
        q=(x[0]|y[0]|(j if constant else 0),
           x[1]|y[1]|(j if not constant and not inv else 0),
           x[2]|y[2]|(j if inv else 0),h)
        self.memo[t]=q
        self.memo[t^self.full]=q
        return q

    def group(self,ts):
        a=b=c=d=0
        for t in ts:
            x,y,z,h=self.resolve(t)
            a|=x
            b|=y
            c|=z
            d=max(d,h)
        return a.bit_count(),b.bit_count(),c.bit_count(),d


def charge(s,pad,order=None):
    # Selector costs are shared with the mask. Ignore the effect of
    # varying dead wires beyond a constant pad. The proxy counts a
    # body once per distinct node, before ABC or subexpression folding.
    order=order or tuple(range(s.ctrl))
    f=Decoder(s.ctrl,order)
    m=s.width
    a=np.asarray(s.offsets,np.int32)%m
    selections=packed((a[:,None]>>np.arange(s.k))&1)
    controls=tuple(v for v in selections if v not in (0,s.full))
    measures=[]
    for mask in pad:
        left,choice,xor,depth=f.group(controls+tuple(dict.fromkeys(mask)))
        data=mask.count(s.full)
        fixed=mask.count(0)
        mux=m*len(controls)+m-data-fixed
        gates=left+3*(choice+xor+mux)
        price=3*left+7*(choice+mux)+6*xor
        measures.append([int(v) for v in (price,gates,depth,left,choice,xor,mux,data,fixed)])
    return measures


def sample(s):
    family=mask_family(s)
    direct=charge(s,family)
    reverse=charge(s,family,tuple(reversed(range(s.ctrl))))
    return dict(forward=direct,backward=reverse)


def fetch(d,key):
    row=d.execute('select item from attempts where parent=? and fold=? and idx=?',key).fetchone()
    return json.loads(zlib.decompress(row[0])) if row else None


def config(book):return dict(book=sha(raw(book)),engine=code())


def collect(a):
    b=load(a.book)
    db=db_open(a.out,config(b))
    totals=Counter()
    for fold in a.fold:
        for i,r in enumerate(b['parts'][fold][:a.end]):
            if i<a.start or i%a.lanes!=a.lane:continue
            key=r['digest'],fold,i
            hit=fetch(db,key)
            if not hit:
                t=cpu()
                wall=time.monotonic()
                s=restore(r)
                data=sample(s)
                hit=dict(data=data,seal=sha(raw(data)),parent=key[0],wall=time.monotonic()-wall,
                         cpu=cpu()-t)
                with db:db.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(hit))))
            v=hit['data']
            require(hit['parent']==key[0] and hit['seal']==sha(raw(v)),'identity')
            prices=[q[0] for q in v['forward']]
            m=len(prices)
            regular=[0,m-1]+[k-1 for k in (2,4,8,16) if k<=m]
            best=min(prices)
            plain=min(prices[k] for k in regular)
            totals.update(n=1,cost=best,outer=prices[0],fixed=plain,better=int(best<plain),
                      candidates=m*2,cpu=hit['cpu'],wall=hit['wall'])
            if totals['n'] in (1,32) or totals['n']%512==0:print(fold,i,dict(totals),flush=True)
    print('end',dict(totals),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--fold',nargs='+',choices=('train','selection'),default=['train','selection'])
    for k,v in dict(lanes=1,lane=0,end=4096,start=0).items():p.add_argument('--'+k,type=int,default=v)
    collect(p.parse_args())

