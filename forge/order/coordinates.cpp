// Exact minimum weighted signed Shannon diagram cost for a batch of
// coordinate systems. Small residuals occupy one 64-bit word. The
// frontier at S is independent of the order that produced S.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cstring>
#include <stdexcept>
namespace {
using U=uint64_t;
constexpr int F=16;
constexpr U m[6]={0x5555555555555555ULL,0x3333333333333333ULL,0x0f0f0f0f0f0f0f0fULL,
                  0x00ff00ff00ff00ffULL,0x0000ffff0000ffffULL,0x00000000ffffffffULL};
inline U all(int n){return n>=6?~U(0):(U(1)<<(1<<n))-1;}
inline U compact(U a,int j) {
    for(int i=j;i<5;i++) a=(a|(a>>(1<<i)))&m[i+1];
    return a;
}
template<int K> using Fn=std::array<U,K>;
template<int K> using Bag=std::vector<Fn<K>>;
template<int K> inline bool retain(Fn<K>& a,int n) {
    if(a[0]&1)for(auto& z:a)z^=all(n);
    int u=0;
    while(u<K && !a[u])u++;
    if(u==K)return false;
    int p=64*u+__builtin_ctzll(a[u]);
    if(p&(p-1))return true;
    int j=__builtin_ctz(p);
    for(int i=0;i<K;i++)
        if(a[i]!=(j<6?~m[j]&all(n):U(0)-U((i>>(j-6))&1)))return true;
    return false;
}

template<int K> struct Layers {
    Bag<K> rows[512];
};
struct Solver {
    Layers<1> l1;
    Layers<2> l2;
    Layers<4> l4;
    Layers<8> l8;
    int n,one,full;
    int dp[512],parent[512];
    std::vector<int> masks[10];
    int* result;
    template<int K> Bag<K>& rows(int s) {
        if constexpr (K==1)return l1.rows[s];
        if constexpr (K==2)return l2.rows[s];
        if constexpr (K==4)return l4.rows[s];
        if constexpr (K==8)return l8.rows[s];
    }
    Solver(int width,int exact):n(width),one((1<<n)-1),full(exact){
        for(int s=0;s<=one;s++)masks[n-__builtin_popcount(s)].push_back(s);
    }
    template<int K,bool first> inline int advance(const Bag<K>& src,int s,int bit,int j,int width){
        constexpr int H=K==1?1:K/2;
        int next=s|(1<<bit);
        bool emit=(s&((1<<bit)-1))==0;
        auto& to=rows<H>(next);
        if(emit)to.clear();
        int total=0;
        int* z=result+bit*F;
        if constexpr(first)z[0]=int(src.size());
        for(const Fn<K>& f:src){
            Fn<H> a{},b{};
            U any=0,both=0,hi=0,lo=0,dh=0,dl=0;
            int positive=0,negative=0,weight=0;
            if(j<6){
                U mask=m[j]&all(width);
                for(int q=0;q<K;q++){
                    U x=f[q]&mask,y=(f[q]>>(1<<j))&mask;
                    any|=x^y;both|=mask^(x^y);
                    hi|=x;lo|=y;dh|=mask^x;dl|=mask^y;
                    if constexpr(first){
                        positive+=__builtin_popcountll(y&~x);negative+=__builtin_popcountll(x&~y);
                        weight+=__builtin_popcountll(f[q]);
                    }
                    if(emit){
                        int r=(q&1)*32;
                        a[q/2]|=compact(x,j)<<r;
                        b[q/2]|=compact(y,j)<<r;
                    }
                }
            } else if constexpr(K>1){
                int t=1<<(j-6);
                for(int q=0,r=0;q<K;q++)if(!(q&t)){
                    U x=f[q],y=f[q+t];
                    any|=x^y;both|=~(x^y);
                    hi|=x;lo|=y;dh|=~x;dl|=~y;
                    if constexpr(first){
                        positive+=__builtin_popcountll(y&~x);negative+=__builtin_popcountll(x&~y);
                        weight+=__builtin_popcountll(x)+__builtin_popcountll(y);
                    }
                    if(emit){a[r]=x;b[r]=y;r++;}
                }
            }
            bool easy=!hi||!lo||!dh||!dl;
            int cost=!any?0:easy?4:!both?6:7;
            total+=cost;
            if constexpr(first) {
                z[1]+=!!any;z[2]+=cost==4;z[3]+=cost==6;z[4]+=cost==7;
                z[5]+=any&&(!positive||!negative);
                z[6]+=positive+negative;z[7]+=std::min(positive,negative);
                z[8]+=positive+negative==1;
                z[9]+=std::min(weight,(1<<width)-weight);
                z[10]+=std::min(positive+negative,(1<<(width-1))-positive-negative);
            }
            if(emit) {
                bool x=retain<H>(a,width-1),y=retain<H>(b,width-1);
                if constexpr(first){
                    z[11]+=int(x)+int(y);
                    z[12]+=x&&y;
                    z[13]+=!x&&!y;
                }
                if(x)to.push_back(a);
                if(y)to.push_back(b);
            }
        }
        if(emit) {
            std::sort(to.begin(),to.end());
            to.resize(std::unique(to.begin(),to.end())-to.begin());
            if constexpr(first){z[14]=total;z[15]=int(to.size());}
        }
        return total;
    }
    template<int K,bool first> void level(int w){
        for(int s:masks[w]){
            auto& src=rows<K>(s);
            int j=0;
            for(int bits=s^one;bits;bits&=bits-1){
                int bit=__builtin_ctz(bits);
                int next=s|(1<<bit);
                int value=dp[s]+advance<K,first>(src,s,bit,j++,w);
                if(dp[next]>value){dp[next]=value;parent[next]=bit;}
            }
        }
    }
    template<int K> void solve(const uint8_t* input,int count,int* out){
        result=out;
        auto& start=rows<K>(0);
        start.clear();
        for(int i=0;i<count;i++){
            Fn<K> row{};
            int bytes=(1<<n)/8;
            std::memcpy(row.data(),input+bytes*i,bytes);
            if(retain<K>(row,n))start.push_back(row);
        }
        std::sort(start.begin(),start.end());
        start.resize(std::unique(start.begin(),start.end())-start.begin());
        dp[0]=0;std::fill(dp+1,dp+one+1,1<<28);
        level<K,true>(n);
        if(!full)return;
        for(int w=n-1;w>=2;w--){
            if(w<=6)level<1,false>(w);
            else if(w==7)level<2,false>(w);
            else level<4,false>(w);
        }
        int target=one^1;
        for(int i=1;i<n;i++)if(dp[one^(1<<i)]<dp[target])target=one^(1<<i);
        out+=F*n;out[0]=dp[target];out[n]=__builtin_ctz(one^target);
        for(int k=n-1;k>0;k--){
            int j=parent[target];
            out[k]=j;target^=1<<j;
        }
        if(target)throw std::runtime_error("incomplete order");
    }
};
}
extern "C" int coordinates(int n,int r,int b,int full,const uint8_t* src,int* result){
    if(n<3||n>9||r<1||r>96||b<1||b>2048||(full!=0&&full!=1))return 1;
    try {
        Solver solver(n,full);
        for(int k=0;k<b;k++){
            std::fill(result,result+F*n+n+1,0);
            if(n<=6)solver.solve<1>(src,r,result);
            else if(n==7)solver.solve<2>(src,r,result);
            else if(n==8)solver.solve<4>(src,r,result);
            else solver.solve<8>(src,r,result);
            result+=F*n+n+1;src+=r*(1<<n)/8;
        }
    } catch(...) {return 2;}
    return 0;
}
