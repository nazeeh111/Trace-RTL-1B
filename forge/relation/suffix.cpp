// Minimum-length completions of a relation on two signals. Distinct
// dependence on the first gate is tracked even for disconnected outputs.
// A shortest program has no dead gate. A repeated function or complement
// can be replaced by a signed reference to an earlier wire.
#include <algorithm>
#include <cstdint>

namespace {
using U=std::uint64_t;
constexpr int MAX=12;
template<int L> struct Bits {
    U v[L];
    bool operator==(const Bits &x) const {
        for(int j=0;j<L;j++) if(v[j]!=x.v[j])return false;
        return true;
    }
    Bits operator^(const Bits& x) const {
        Bits r;for(int i=0;i<L;i++)r.v[i]=v[i]^x.v[i];return r;
    }
    Bits operator&(const Bits& x) const {
        Bits r;for(int i=0;i<L;i++)r.v[i]=v[i]&x.v[i];return r;
    }
    Bits operator|(const Bits& x) const {
        Bits r;for(int i=0;i<L;i++)r.v[i]=v[i]|x.v[i];return r;
    }
};

template<int L> class Suffix {
    using B=Bits<L>;
    B r[4],mask,x[2*(MAX+4)];
    int n,actions;
    // For one new output, test all possible signed choices of the other.
    // If an earlier gate has no user, the other output must use that gate.
    inline bool pair(B z,int end,int mandatory) const {
        const B nz=z^mask;
        for(int t=0;t<4;t++) {
            // Extract the four needed truth sets by swapping bits and signs.
            int step=(t&1)?2:1;
            int offset=(t&2)?step:0;
            int other=step^3;
            B low=(nz&r[offset])|(z&r[offset^step]);
            B high=(nz&r[offset^other])|(z&r[offset^step^other]);
            if(!((low|high)==mask))continue;
            B care=low^high;
            B want=high&care;
            if(mandatory>=0) {
                int ix=2*(mandatory+1);
                if((x[ix]&care)==want || (x[ix+1]&care)==want)return true;
            } else {
                if((z&care)==want || (nz&care)==want)return true;
                for(int i=0;i<2*(end+1);i++)if((x[i]&care)==want)return true;
            }
        }
        return false;
    }
    inline B gate(int i,int j,int op) const {
        int a=2*i+2,b=2*j+2;
        if(op==4)return x[a]^x[b];
        return x[a+(op&1)]&x[b+(op>>1)];
    }
    inline bool add(int length,B z) {
        int end=2*(length+1);
        for(int h=0;h<end;h++)if(x[h]==z)return false;
        x[end]=z;x[end+1]=z^mask;
        return true;
    }
    // A leaf in the partial program with no consumer must be used by the
    // last instruction or by the other output. Missing two is impossible.
    inline int finish(int length,int required) const {
        int best=2;
        for(int i=0;i<length;i++)for(int j=i+1;j<length;j++){
            int missing=required&~((1<<i)|(1<<j));
            if(missing&(missing-1))continue;
            int other=missing?__builtin_ctz(missing):-1;
            for(int k=0;k<4+int(best==2);k++) {
                if(pair(gate(i,j,k),length,other)){
                    if(k!=4)return 0;
                    best=1;
                }
            }
        }
        return best;
    }
public:
    Suffix(int size,const U* src):n(size),actions(5*n*(n-1)/2){
        for(int i=0;i<4;i++)std::copy(src+i*L,src+(i+1)*L,r[i].v);
        mask=r[0]|r[1]|r[2]|r[3];
        x[0]=B{};x[1]=mask;
        for(int k=0;k<n;k++){
            std::copy(src+(k+4)*L,src+(k+5)*L,x[2*k+2].v);
            x[2*k+3]=x[2*k+2]^mask;
        }
    }
    int collect(int depth,unsigned char* out) {
        std::fill(out,out+actions,255);
        for(int k=0;k<2*(n+1);k++)if(pair(x[k],n,-1))return 0;
        if(finish(n,0)!=2)return 1;
        for(int d=2;d<=depth;d++){
            bool found=false;
            int a=-1;
            for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int op=0;op<5;op++){
                ++a;
                if(!add(n,gate(i,j,op)))continue;
                int best=255;
                if(d==2) {
                    int t=finish(n+1,1<<n);
                    if(t<2)best=t;
                } else {
                    for(int u=0;u<n+1 && best;u++)for(int v=u+1;v<n+1 && best;v++)
                        for(int l=0;l<5 && best;l++){
                            if(l==4 && best==1)continue;
                            if(!add(n+1,gate(u,v,l)))continue;
                            int required=(1<<(n+1))|((v==n)?0:(1<<n));
                            int t=finish(n+2,required);
                            if(t<2)best=std::min(best,t+int(l==4));
                        }
                }
                if(best!=255){out[a]=best+int(op==4);found=true;}
            }
            if(found)return d;
        }
        return -1;
    }
};
template<int L> int evaluate(int n,const U *src,int depth,unsigned char* out){
    Suffix<L> f(n,src);
    return f.collect(depth,out);
}
}
extern "C" int complete_suffix(int count,int n,int length,int depth,const U* src,
                               int *cost,unsigned char* out){
    if(count<1||n<2||n>MAX||length<1||length>4||depth<2||depth>3||!src||!cost||!out)return 0;
    for(int b=0;b<count;b++){
        switch(length){
            case 1:*cost=evaluate<1>(n,src,depth,out);break;
            case 2:*cost=evaluate<2>(n,src,depth,out);break;
            case 3:*cost=evaluate<3>(n,src,depth,out);break;
            case 4:*cost=evaluate<4>(n,src,depth,out);break;
        }
        src+=length*(4+n);out+=5*n*(n-1)/2;cost++;
    }
    return 1;
}
