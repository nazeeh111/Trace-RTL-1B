"""The pretrained block is an unordered, batch-isolated attention layer."""
from set_encoder import attend,torch,F,norm,histogram
from set_policy import Adapter,links
from specification import Problem,axes,parts
from operand import indices
import math

def check():
    torch.set_num_threads(1)
    torch.manual_seed(391)
    mat=lambda m,n:torch.randn(m,n)/math.sqrt(n)
    w={'input_layernorm':torch.rand(128),'post_attention_layernorm':torch.rand(128),
       'self_attn.q_proj':mat(128,128),'self_attn.k_proj':mat(64,128),'self_attn.v_proj':mat(64,128),
       'self_attn.o_proj':mat(128,128),'mlp.gate_proj':mat(192,128),'mlp.up_proj':mat(192,128),
       'mlp.down_proj':mat(128,192)}
    x=torch.randn(3,6,128)
    y=attend(x,w)
    perm=[2,4,5,1,3,0]
    torch.testing.assert_close(attend(x[:,perm],w),y[:,perm])
    torch.testing.assert_close(attend(x[2:],w),y[2:])
    # Dense, ungrouped reference with explicit softmax for one sample.
    u=norm(x[0],w['input_layernorm'])
    q,k,v=[F.linear(u,w['self_attn.'+key+'_proj']) for key in 'qkv']
    heads=[((s@k.T)/8.).softmax(1)@v for s in q.chunk(2,1)]
    v=x[0]+F.linear(torch.cat(heads,1),w['self_attn.o_proj'])
    u=norm(v,w['post_attention_layernorm'])
    z=F.silu(F.linear(u,w['mlp.gate_proj']))*F.linear(u,w['mlp.up_proj'])
    torch.testing.assert_close(y[0],v+F.linear(z,w['mlp.down_proj']))
    m,signals=axes(6)
    p=Problem(signals,parts(signals[2]^signals[3],signals[4]&signals[0],m),m)
    swapped=Problem(tuple(signals[i] for i in perm),p.allowed,m)
    assert histogram(swapped)==[histogram(p)[i] for i in perm]
    torch.testing.assert_close(links([(signals,p)],6)[0],torch.eye(6))
    xor=signals[2]^signals[3]
    torch.testing.assert_close(links([((xor,),p)],6)[0,0],torch.ones(6)/6.)
    # Check that the readout handles exchanging input operands.
    n=6;left,right,parity,_=indices(n,'cpu')
    model=Adapter(width=16)
    with torch.no_grad():model.mix[-1].weight.normal_()
    h=torch.randn(1,n,2048)
    features=torch.randn(1,len(left),40)
    z=torch.randn(1,len(left))
    a=model(features,z,h,torch.eye(n)[None],n)
    q={(int(i),int(j),int(k)):t for t,(i,j,k) in enumerate(zip(left,right,parity))}
    idx=[]
    for i,j,k in zip(left,right,parity):
        l=2*perm[i//2]+int(i%2);r=2*perm[j//2]+int(j%2)
        idx.append(q[min(l,r),max(l,r),int(k)])
    b=model(features[:,idx],z[:,idx],h[:,perm],torch.eye(n)[None],n)
    torch.testing.assert_close(b,a[:,idx])
    print('set attention agrees with dense reference, permuting operands preserves logits')

if __name__=='__main__':check()
