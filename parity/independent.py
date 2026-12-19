from evaluate import *
from collections import Counter
from itertools import permutations

def equivalent(a,b):
    _,n,x=parse(a);_,k,y=parse(b)
    if n!=k or len(x)!=len(y):return False
    def cols(m):
        return Counter(sum(((mask>>i)&1)<<j for j,mask in enumerate(m)) for i in range(n))
    c=cols(x)
    return any(cols(order)==c for order in permutations(y) if all(j.bit_count()==l.bit_count() for j,l in zip(order,x)))

def task(f):
    txt=f.read_text()
    overlaps=[b.stem for b in ot.glob('*.sv') if equivalent(txt,b.read_text())]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'r'
        row=assess(d,txt,['full-11','contain','restart2048','agent','greedy','local-11','linear-11','wide-11','full-23','full-37'])
        try:row['native']=measure(d/'native',(f.parent.parent/'native'/f.name).read_text(),parse(txt))
        except Exception as e:row['native']={'error':str(e)}
    row['overlap']=overlaps
    (out/(f.stem+'.json')).write_text(json.dumps(row,indent=2))
    print(f.stem,overlaps,{k:v.get('error',v.get('area')) for k,v in row.items() if isinstance(v,dict)},flush=True)

if __name__=='__main__':
    src,ot,out=map(Path,sys.argv[1:4])
    out.mkdir()
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(task,sorted((src/'matrices').glob('*.sv'))))
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('wall',time.monotonic()-start,'cpu',r.ru_utime+r.ru_stime,'peak',r.ru_maxrss)
