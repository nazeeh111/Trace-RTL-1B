// Summarize counterexamples remaining after the next proposed gate.
// For z and a second wire w, compare four classes of decoders of (z,w).
// No label search, solver, training witness or target length enters this pass.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
namespace {
using U=std::uint64_t;
constexpr int MAXN=20, MAXL=4;
inline int pop(U x){return __builtin_popcountll(x);}
struct Cost {
    // Rows are indexed by z + 2*w. Columns are allowed output codes.
    int c[4][4]{};
    inline int any()const {
        int total=0;
        for(const auto& r:c)total+=*std::min_element(r,r+4);
        return total;
    }
    inline int direct(int a,int b)const {
        int best=999;
        for(int swap=0;swap<=1;swap++){
            int x=(a&1)+2*(b&1);
            int y=((a>>1)&1)+2*((b>>1)&1);
            int z=((a>>2)&1)+2*((b>>2)&1);
            int w=((a>>3)&1)+2*((b>>3)&1);
            for(int k=0;k<4;k++)best=std::min(best,c[0][x^k]+c[1][y^k]+c[2][z^k]+c[3][w^k]);
            std::swap(a,b);
        }
        return best;
    }
};
struct Aggregate {
    int low=999,other=999,total=0,exact=0,near=0;
    void record(int v,bool unrestricted){
        low=std::min(low,v);
        if(unrestricted)other=std::min(other,v);
        total+=v;
        exact+=(v==0);
        near+=(v<=1);
    }
    void write(float *out,int rows,int n)const {
        out[0]=float(low)/rows;
        out[1]=float(other)/rows;
        out[2]=float(total)/(rows*n);
        out[3]=float(exact)/n;
        out[4]=float(near)/n;
        out[5]=std::log1p(float(low))/std::log1p(float(rows));
    }
};
int calculate(int n,int length,const U* src,float *out){
    U m[MAXL];
    int rows=0;
    for(int l=0;l<length;l++){
        U a=src[l],b=src[length+l],c=src[2*length+l],d=src[3*length+l];
        // Rows permitting every code can never witness a violation.
        m[l]=(a|b|c|d)&~(a&b&c&d);
        rows+=pop(m[l]);
    }
    rows=std::max(1,rows);
    const U *input=src+4*length;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int op=0;op<5;op++){
        U z[MAXL];
        int balance=0,forced[4]={};
        for(int l=0;l<length;l++){
            U a=input[i*length+l],b=input[j*length+l];
            U v=(op==4)?(a^b):(((op&1)?~a:a)&((op&2)?~b:b));
            z[l]=v&m[l];
            balance+=pop(z[l]);
            for(int k=0;k<4;k++){
                int x=1<<(k>>1),y=x^3,p=(k&1)*x;
                U ok=((~v)&(src[p*length+l]|src[(p^y)*length+l]))
                    |(v&(src[(p^x)*length+l]|src[(p^x^y)*length+l]));
                forced[k]+=pop(m[l]&~ok);
            }
        }
        Aggregate summary[4];
        for(int r=-1;r<n;r++){
            Cost e;
            for(int l=0;l<length;l++){
                U w=r<0?0:input[r*length+l];
                U group[4]={(m[l]^z[l])&~w,z[l]&~w,(m[l]^z[l])&w,z[l]&w};
                for(int a=0;a<4;a++)for(int k=0;k<4;k++)
                    e.c[a][k]+=pop(group[a]&~src[k*length+l]);
            }
            // Truth columns of z, w and z xor w on the four buckets.
            constexpr int left=10,right=12,parity=6;
            int wired=e.direct(left,right);
            int sum=e.direct(left,parity);
            int affine=std::min({wired,sum,e.direct(right,parity)});
            int extra=std::min(wired,sum);
            for(int k=0;k<4;k++)extra=std::min(extra,e.direct(left,1<<k));
            const bool retained=r!=i && r!=j;
            summary[0].record(wired,retained);
            summary[1].record(affine,retained);
            summary[2].record(e.any(),retained);
            summary[3].record(extra,retained);
            if(r<0){
                out[24]=float(wired)/rows;
                out[25]=float(e.any())/rows;
            }
        }
        for(int k=0;k<4;k++)summary[k].write(out+6*k,rows,n+1);
        out[26]=float(*std::min_element(forced,forced+4))/rows;
        out[27]=float(std::min(balance,rows-balance))/rows;
        out+=28;
    }
    return 1;
}
}
extern "C" int mismatches(int count,int n,int length,const U *src,float *out){
    if(count<1||n<2||n>MAXN||length<1||length>MAXL||!src||!out)return 0;
    for(int i=0;i<count;i++){
        if(!calculate(n,length,src,out))return 0;
        src+=length*(n+4);out+=5*n*(n-1)/2*28;
    }
    return 1;
}
