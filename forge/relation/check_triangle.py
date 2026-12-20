"""Signed relabelling, independence and export tests for the triangle head."""
from triangle import torch,np,nn,Adjustment,triangles,signature,KIND,matrix,Policy
from operand import PURE,indices,Path,Empty
from package import store,quantize_model
from itertools import combinations
import tempfile,random

def address(n,order,signs):
    index=[(i,j,k) for i,j in combinations(range(n),2) for k in range(5)]
    lookup={z:i for i,z in enumerate(index)}
    def rename(i,j,k):
        u,v=order[i],order[j]
        if k!=4:
            k^=signs[i]+2*signs[j]
            if v<u:k=k//2+2*(k%2)
        return lookup[min(u,v),max(u,v),k]
    return torch.tensor([rename(*q) for q in index])

def brute(v,n):
    e,x=matrix(n)
    a,b,px,_=indices(n,'cpu')
    v0=torch.cat((v.new_zeros(len(v),1,v.shape[-1]),v),1)
    m=v.shape[-1]//2
    def edge(i,j):return (v0[:,e[i,j],:m]+v0[:,x[i,j],m:]).tanh()
    def context(i,j):
        return torch.cat([sum(edge(i,k)*edge(j,k^flip) for k in range(2*n)) for flip in [0,1]],-1)/max(2*(n-2),1)
    out=[context(i,j) if not p else sum(context(i^u,j^w) for u in [0,1] for w in [0,1])*.25
         for i,j,p in zip(a.tolist(),b.tolist(),px.tolist())]
    return torch.stack(out,1)

def main():
    torch.manual_seed(902)
    r=random.Random(318)
    torch.set_num_threads(1)
    cfg=dict(context=True)
    model=Adjustment(**cfg).eval()
    with torch.no_grad():
        for n in [2,3,4,6,8,12]:
            m=n*(n-1)*5//2
            x=torch.randn(3,m,53)
            logits=torch.randn(3,m)
            if n==2:
                assert torch.equal(model(x,logits,n),logits)
                nn.init.normal_(model.update[-1].weight)
            if n<6:
                z=torch.randn(2,m,8)
                assert torch.allclose(triangles(z,n),brute(z,n),atol=1e-6)
            reference=model(x,logits,n)
            wrong=x.clone();wrong[:,:,[j for j in range(53) if j not in PURE]]=100.
            assert torch.equal(reference,model(wrong,logits,n))
            for t in range(8):
                order=r.sample(range(n),n)
                key=address(n,order,[r.randrange(2) for _ in order])
                out=model(x[:,key],logits[:,key],n)
                assert torch.allclose(out,reference[:,key],atol=1e-5)
            assert quantize_model(model)(x,logits,n).isfinite().all()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'triangle.safetensors'
            class Mock:
                decoder=Empty()
            store(path,model.state_dict(),dict(kind=KIND,code=signature(),config=cfg))
            loaded=Policy(path,Mock())
            assert torch.equal(loaded.net(x,logits,n),reference)
    print('48 signed action permutations, scalar contractions, masked decoder and int8 inference passed')

if __name__=='__main__':main()
