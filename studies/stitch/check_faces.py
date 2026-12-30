from faces import (faces,Net,Policy,truth,save,load,joint,torch,np,Path,check,lru_cache,VOCAB)
from residual import axes,Problem
from live import moves
from collections import Counter
from itertools import product,combinations
import random,tempfile


@lru_cache(None)
def alphabet():
    # Compute orbit representatives independently using output masks.
    maps=[]
    for t in range(8):
        images=[]
        for bits in range(16):
            target=0
            for b in range(4):
                if (bits>>b)&1:
                    x,y=b&1,b>>1
                    if (t>>2)&1:x,y=y,x
                    target|=1<<((x+2*y)^(t&3))
            images.append(target)
        maps.append(images)
    table={}
    used={}
    for a in product(range(1,16),repeat=4):
        c=min(tuple(m[x] for x in a) for m in maps)
        table[a[::-1]]=used.setdefault(c,len(used)+1)
    check(len(used)+1==VOCAB,'orbit count')
    return table


def direct(x,p):
    n=len(x)
    domain={}
    for row in range(p.mask.bit_length()):
        if not ((p.mask>>row)&1):continue
        point=tuple((v>>row)&1 for v in x)
        values=sum(((v>>row)&1)<<b for b,v in enumerate(p.allowed))
        domain[point]=domain.get(point,15)&values
    check(all(domain.values()),'infeasible')
    result=[]
    for i,j in combinations(range(n),2):
        local={}
        for v,allowed in domain.items():
            if allowed==15:continue
            key=v[:i]+v[i+1:j]+v[j+1:]
            local.setdefault(key,[15]*4)[v[i]+2*v[j]]=allowed
        for k in range(4):
            for a,b in ((1,2),(2,1)):
                ids=Counter(alphabet()[s[k],s[k^a],s[k^b],s[k^3]] for s in local.values())
                result.append({z:(c/len(local))**.5 for z,c in ids.items()})
    return result


def example(r,n,size):
    mask=(1<<size)-1
    x=tuple(r.getrandbits(size) for _ in range(n))
    y=[r.getrandbits(size) for _ in range(4)]
    for i in range(size):
        # Correlated columns with a guaranteed joint output witness.
        y[((x[0]>>i)&1)+2*((x[-1]>>i)&1)]|=1<<i
    return (x,Problem(x,tuple(y),mask))


def test():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r=random.Random(752)
    torch.manual_seed(127)
    total=0
    swaps=0
    model=Net()
    for n in range(2,13):
        group=[example(r,n,s) for s in (5,24,64,87,256)]
        ids,offs,w=faces(group)
        need=[g for x,p in group for g in direct(x,p)]
        check(len(offs)==1+len(need),'length')
        for i,entries in enumerate(need):
            a,b=offs[i:i+2]
            check(ids[a:b].tolist()==sorted(entries),'wrong relation code')
            check(all(abs(float(weight)-entries[int(index)])<1.e-6 for index,weight in zip(ids[a:b],w[a:b],strict=True)),
                  'wrong weight')
        total+=len(need)
        net=model.train()
        x,t,q=truth(group,'both')
        scores,val=joint(net(n,x,t,q),t[...,0]>0)
        (scores.mean()+val.square().mean()).backward()
        check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()),'gradient')
        net.zero_grad()
        perm=list(range(n))
        r.shuffle(perm)
        batch=[(tuple(x[i] for i in perm),p) for x,p in group]
        u,v,y=truth(batch,'both')
        logit,d=joint(net(n,u,v,y),v[...,0]>0)
        flipped=(0,2,1,3,4)
        order={triple:i for i,triple in enumerate(moves(n))}
        indices=[]
        for i,j,k in moves(n):
            a,b=perm[i],perm[j]
            for h in range(4):
                key=(a,b,k) if a<b else (b,a,flipped[k])
                indices.append(4*order[key]+(h if a<b else flipped[h]))
        legal=v[:,:,:,0].flatten(1).bool()
        check(torch.equal(legal,t[...,0].flatten(1)[:,indices].bool()),'changed support')
        torch.testing.assert_close(logit.flatten(1)[legal],scores.flatten(1)[:,indices][legal],atol=5.e-5,rtol=0)
        torch.testing.assert_close(val,d,atol=5.e-5,rtol=0)
        swaps+=int(legal.sum())
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'probe.safetensors'
        ref=Policy(model).score(group)
        for flag in (False,True):
            save(f,model,dict(test=True),flag)
            candidate=Policy(load(f)[0]).score(group)
            check(np.array_equal(ref[2],candidate[2]),'quantized support')
            err=max(float(abs(x-y).max()) for x,y in zip(ref[:2],candidate[:2]))
            check(err<.08 if flag else err==0.,'serialization')
            print('int8',flag,err)
    print('passed',total,'faces',swaps,'actions')


if __name__=='__main__':test()
