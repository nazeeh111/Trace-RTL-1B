"""Separate strategy-selection experiment. No external training RTL."""
from general import *
import concurrent.futures
import numpy as np
METHODS=('aig','lut')
def fixtures():
    for j,expr in enumerate(['(a & b) ^ (a | c) ^ (b & c)','(a ^ c) & (b ^ c) | (~a & c)','(a << 1) ^ (b >> 1) ^ (c & a)','((a ^ b) + (b ^ c)) ^ a']):
        for n in [3,4,5,6]:
            yield f'logic{j}_{n}',rtl(n,expr).encode()

def features(src):
    s=re.sub(r'//[^\n]*|/\*.*?\*/','',src.decode('ascii',errors='ignore'),flags=re.S)
    return np.array([1.,np.log1p(len(s))/6]+[np.log1p(s.count(k)) for k in ['&','|','^','~','+','-','<','>','=',':','?','[','if','case','assign','always']])

def worker(x):
    name,src=x
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)/'run'
        r=optimize_general(src,d,'binary-2ns',METHODS)
        if '/' in name:
            for row in r['attempts']:
                row['verified_gain']=0
                if row.get('gain',0)<=0: continue
                if row==dict(r.get('best',{}),verified_gain=0):
                    row['verified_gain']=r['gain']
                    continue
                try:
                    other=evaluate(d/'trials'/('check_'+row['method']),src,row['method'],True)
                    row['vectors']=other.pop('vectors')
                    if all(row[k]==v for k,v in other.items()):row['verified_gain']=row['gain']
                except Exception as exc: row['recheck_error']=str(exc)
        if not r['accepted']: assert (d/'result.v').read_bytes()==src
        return dict(name=name,**r)

def batch(items,target):
    t=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=[]
        for row in pool.map(worker,items):
            rows.append(row)
            print(row['name'],round(row['gain'],4),[a.get('error','ok') for a in row['attempts']],flush=True)
            Path(target+'.partial').write_text(json.dumps(rows))
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    Path(target).write_text(json.dumps(dict(rows=rows,wall_s=time.monotonic()-t,cpu_s=r.ru_utime+r.ru_stime,peak_kib=r.ru_maxrss),indent=2))
    Path(target+'.partial').unlink()
    return rows

def train():
    data=list(fixtures())
    assert len(set(src for _,src in data))==len(data)
    rows=batch(data,'results/policy_train.json')
    x=np.stack([features(src) for _,src in data])
    assert all(len(r['attempts'])==2 and all('gain' in a for a in r['attempts']) for r in rows)
    y=np.array([[a['gain'] for a in row['attempts']] for row in rows])
    for seed in (11,23,37):
        rng=np.random.default_rng(seed)
        w=rng.normal(0,.15,(x.shape[1],16))
        v=rng.normal(0,.05,(16,2))
        for step in range(500):
            h=np.tanh(x@w)
            grad=(h@v-y)/len(y)
            w-=.03*x.T@((grad@v.T)*(1-h*h))
            v-=.03*h.T@grad
        scale=np.array([np.max(abs(z))/127 for z in [w,v]])
        np.savez(f'weights/selector-{seed}.npz',w=np.rint(w/scale[0]).astype('int8'),v=np.rint(v/scale[1]).astype('int8'),scale=scale)

def ranking(src,seed=11):
    f=Path(__file__).parent/f'weights/selector-{seed}.npz'
    with np.load(f,allow_pickle=False) as model:
        a,b=model['scale']
        scores=np.tanh(features(src)@(a*model['w']))@(b*model['v'])
    return [METHODS[i] for i in np.argsort(-scores)]

if __name__=='__main__':train()
