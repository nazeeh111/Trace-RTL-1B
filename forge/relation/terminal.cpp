// Complete a two-port relation with zero or one additional gate.
// A failed lookup gives no bound on a longer solution.
#include <cstdint>
#include <algorithm>
#include <array>
using U=std::uint64_t;
namespace {
template<int L> struct Bits {
    U w[L];
    bool operator==(const Bits &b) const {
        for(int k=0;k<L;k++) if(w[k]!=b.w[k]) return false;
        return true;
    }
    Bits operator&(const Bits &b) const {
        Bits r; for(int k=0;k<L;k++)r.w[k]=w[k]&b.w[k];return r;
    }
    Bits operator|(const Bits &b) const {
        Bits r; for(int k=0;k<L;k++)r.w[k]=w[k]|b.w[k];return r;
    }
    Bits operator^(const Bits &b) const {
        Bits r; for(int k=0;k<L;k++)r.w[k]=w[k]^b.w[k];return r;
    }
};
template<int L> void solve(int n,const U *raw,int* out){
    using B=Bits<L>;
    B r[4]{}, x[54]{};
    for(int i=0;i<4;i++)std::copy(raw+i*L,raw+(i+1)*L,r[i].w);
    B m=r[0]|r[1]|r[2]|r[3];
    x[1]=m;
    int e=2*n+2;
    for(int i=0;i<n;i++){
        std::copy(raw+(4+i)*L,raw+(5+i)*L,x[2*i+2].w);
        x[2*i+3]=x[2*i+2]^m;
    }
    auto bind=[&](int i, int last, bool reverse){
        B z=x[i], nz=z^m;
        B u=(r[0]&nz)|(r[reverse?2:1]&z);
        B v=(r[reverse?1:2]&nz)|(r[3]&z);
        if(!((u|v)==m))return false;
        B care=u^v,high=v&care;
        for(int j=0;j<last;j++)if((care&x[j])==high){
            out[3]=reverse?j-2:i-2;out[4]=reverse?i-2:j-2;
            return true;
        }
        return false;
    };
    out[2]=-1;
    for(int i=0;i<e;i++)if(bind(i,e,false))return;
    for(int k=0;k<5;k++)
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            x[e]=k==4 ? x[2*i+2]^x[2*j+2] : x[2*i+2+(k&1)]&x[2*j+2+(k>>1)];
            x[e+1]=x[e]^m;
            for(int s=e;s<e+2;s++){
                if(bind(s,e+2,false)||bind(s,e,true)){
                    out[0]=i;out[1]=j;out[2]=k;return;
                }
            }
        }
    out[2]=-2;
}
}
extern "C" int complete_pair(int b,int n,int l,const U* src,int *out){
    if(b<0||n<1||n>24||!src||!out)return 0;
    for(int i=0;i<b;i++){
        switch(l){
            case 1:solve<1>(n,src,out);break;
            case 2:solve<2>(n,src,out);break;
            case 3:solve<3>(n,src,out);break;
            case 4:solve<4>(n,src,out);break;
            default:return 0;
        }
        src+=(4+n)*l; out+=5;
    }
    return 1;
}
