// Exact compatibility tests for forgetting inputs after a gate.
// A cofactor carries a SET of allowed two-bit codes. Every intersection
// must be nonempty, including intersections of three or four rows.
// No logical correction is accepted on the strength of a heuristic.
#include <algorithm>
#include <cstdint>
#include <cmath>
using U=std::uint64_t;
namespace {
constexpr int CAP=256,SLOTS=512;
struct Slice {
    unsigned char r[4];
};
int map_key(unsigned v) {
    return int((uint32_t(v)*2654435769U)>>(32-9));
}
int gate(int x,int op) {
    if(op==4)return x==1||x==2;
    return (x^op)==3;
}
int solve(const U* data,int n,int l,float *scores) {
    // Row keys have one bit for each currently visible signal.
    unsigned key[CAP],label[CAP];
    int count=0;
    for(int k=0;k<64*l;k++){
        int mask=0,code=0;
        for(int j=0;j<4;j++)mask|=int((data[l*j+k/64]>>(k%64))&1)<<j;
        if(!mask)continue;
        for(int i=0;i<n;i++)code|=int((data[l*(i+4)+k/64]>>(k%64))&1)<<i;
        key[count]=code;
        label[count++]=mask;
    }
    if(count<1)return 0;
    constexpr float ent[5]={0.f,2.f,1.f,0.4150375f,0.f};
    int keys[SLOTS],groups[SLOTS];
    Slice slices[CAP];
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
        std::fill(keys,keys+SLOTS,-1);
        int bins=0;
        for(int u=0;u<count;u++){
            int k=key[u]&~((1U<<i)|(1U<<j));
            int a=map_key(k);
            while(keys[a]!=-1&&keys[a]!=k)a=(a+1)&(SLOTS-1);
            if(keys[a]==-1){
                keys[a]=k;
                groups[a]=bins;
                slices[bins++]=Slice{{15,15,15,15}};
            }
            int pos=((key[u]>>i)&1U)|(((key[u]>>j)&1U)<<1);
            auto& code=slices[groups[a]].r[pos];
            code&=label[u];
            if(!code)return 0;
        }
        for(int op=0;op<5;op++){
            auto out=scores+((i*n+j)*5+op)*5;
            int bad[3]={0,0,0};
            float cost=0,sep=0;
            int ab[4];
            for(int q=0;q<4;q++)ab[q]=gate(q,op);
            for(int z=0;z<bins;z++){
                auto s=slices[z].r;
                int total[2]={15,15};
                for(int q=0;q<4;q++)total[ab[q]]&=s[q];
                bad[0]+=((total[0]==0)||(total[1]==0));
                // Forget only i, retaining j, or only j, retaining i.
                for(int q: {0,2})if(ab[q]==ab[q+1]&&!(s[q]&s[q+1]))bad[1]++;
                for(int q: {0,1})if(ab[q]==ab[q+2]&&!(s[q]&s[q+2]))bad[2]++;
                for(int q: {0,1})cost+=total[q]?ent[__builtin_popcount(total[q])]:5.f;
                sep+=!(total[0]&total[1]) && total[0] && total[1];
            }
            for(int k=0;k<3;k++)out[k]=float(bad[k])/bins;
            out[3]=cost/bins;out[4]=sep/bins;
        }
    }
    return 1;
}
}
extern "C" int contract_pair(int b,int n,int l,const U* src,float *out){
    if(b<0||n<2||n>24||l<1||l>4||!src||!out)return 0;
    for(int i=0;i<b;i++){
        if(!solve(src,n,l,out))return 0;
        src+=(4+n)*l;
        out+=n*n*5*5;
    }
    return 1;
}
