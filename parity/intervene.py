"""Change only other live wires. Both candidate pairs always have the same reuse and support."""
from generate import *
def test():
    rng=np.random.default_rng(2173)
    fn=library().continuation
    fn.argtypes=[ct.c_void_p]+[ct.c_int]*4;fn.restype=ct.c_float
    data=[];targets=[]
    for case in range(2500):
        m=8
        def mask(ix):return sum(1<<int(k) for k in ix)
        pairs=[]
        for _ in range(2):
            indices=rng.permutation(m)
            pairs.extend([mask(indices[:4]),mask(indices[2:6])])
        for _ in range(2):
            others=[mask(rng.choice(m,size=rng.integers(2,6),replace=False)) for i in range(14)]
            s=np.array(pairs+others,dtype='i')
            x,ij=actions(s,m)
            data.append([x[np.where((ij[:,0]==j)&(ij[:,1]==j+1))[0][0]] for j in (0,2)])
            targets.append([fn(s.ctypes.data,len(s),j,j+1,200+case) for j in (0,2)])
    y=np.array(targets)
    diff=y[:,1]-y[:,0];strong=abs(diff)>=.5
    reversal=strong[::2]&strong[1::2]&(diff[::2]*diff[1::2]<0)
    result=dict(cases=len(y),strong=int(strong.sum()),reversal_pairs=int(reversal.sum()))
    for name in ['local-11','linear-11','full-11','full-23','full-37','wide-11']:
        mu,std,p=model(name)
        x=encode(np.array(data).reshape(-1,32)[:,:len(mu)])
        z=forward(p,(x-mu)/std)[-1].reshape(-1,2)
        good=z.argmax(1)==y.argmax(1)
        result[name]=dict(strong_accuracy=float(good[strong].mean()),both_reversals=float((good[::2]&good[1::2])[reversal].mean()),
            regret=float((y.max(1)-y[np.arange(len(y)),z.argmax(1)]).mean()))
    print(result)
    Path('intervention.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':test()
