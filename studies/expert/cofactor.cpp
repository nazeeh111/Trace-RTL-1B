// Four cofactors of a pair, packed across up to 64 assignments of
// remaining inputs. Each bit in each word represents permission for one
// output code. No policy or source program is needed to compute a feature.
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace {
using Word=std::uint64_t;
constexpr int WIDTH=72;
inline int count(Word x){return __builtin_popcountll(x);}
constexpr Word low[6]={0x5555555555555555ULL,0x3333333333333333ULL,
    0x0f0f0f0f0f0f0f0fULL,0x00ff00ff00ff00ffULL,0x0000ffff0000ffffULL,0x00000000ffffffffULL};

template<int N>
struct Set {
    Word at[N];
    Set operator&(const Set& b)const{
        Set s;
        for(int i=0;i<N;i++)s.at[i]=at[i]&b.at[i];
        return s;
    }
    Word valid()const{
        Word r=0;
        for(int i=0;i<N;i++)r|=at[i];
        return r;
    }
    int size()const{
        int total=0;
        for(int i=0;i<N;i++)total+=count(at[i]);
        return total;
    }
    Word along(int d)const{
        Word r=0;
        for(int i=0;i<N;i++)r|=at[i]&(at[i]>>d);
        return r;
    }
    bool constant(Word live)const{
        for(int i=0;i<N;i++)if(at[i]==live)return true;
        return false;
    }
};

// For a proposed gate, intersect the cofactor domains implied by its
// output value. A later instruction cannot fix an empty intersection.
// Quantify how many remaining axes can still be forgotten, and how
// much further discrimination each remaining axis requires.
template<int N>
void observe(int tail,const Set<N>* s,int k,float* out,Word live,float rate){
    bool xor_gate=k==4;
    int flip=xor_gate?0:k;
    auto x=s[flip],u=s[flip^1],v=s[flip^2],w=s[flip^3];
    auto a=xor_gate?x&w:x&u&v;
    auto b=xor_gate?u&v:w;
    Word pair=(a&b).valid();
    Word legal=a.valid()&b.valid();
    Word left=xor_gate?live:(x&u).valid();
    Word right=xor_gate?live:(x&v).valid();
    int i=count(live^left),j=count(live^right);
    out[0]=count(live^pair)*rate;
    out[1]=count(legal^pair)*rate;
    out[2]=count(live^legal)*rate;
    out[3]=std::min(i,j)*rate;
    out[4]=std::max(i,j)*rate;
    out[5]=(i==0)+(j==0);
    out[6]=legal==live;
    out[7]=a.size()*rate/N;
    out[8]=b.size()*rate/N;
    out[9]=a.constant(live)+b.constant(live);
    int lo=64,hi=0,sum=0,free=0;
    for(int h=0;h<tail;h++){
        int d=1<<h;
        Word joined=low[h]&legal&(legal>>d);
        int bad=count(joined&~(a.along(d)&b.along(d)));
        lo=std::min(lo,bad);
        hi=std::max(hi,bad);
        sum+=bad;free+=bad==0;
    }
    out[10]=tail?lo*(2*rate):0.f;
    out[11]=hi*(2*rate);
    out[12]=tail?sum*(2*rate)/tail:0.f;
    out[13]=float(free);
    // Number of incompatible single-input flips, irrespective of
    // the other operand. Separate true parity from a one-sided split.
    i=count(live^(x&u).valid())+count(live^(v&w).valid());
    j=count(live^(x&v).valid())+count(live^(u&w).valid());
    out[14]=std::min(i,j)*(.5f*rate);
    out[15]=std::max(i,j)*(.5f*rate);
}

int build(int n,const unsigned char* in,float* out){
    int m=1<<(n-2);
    Word live=m==64?~Word(0):(Word(1)<<m)-1;
    float rate=1.f/m;
    for(int t=0;t<(1<<n);t++)if(!in[t]||in[t]>15)return 0;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
        Set<4> joint[4]={};
        int step[4]={0,1<<i,1<<j,(1<<i)|(1<<j)};
        for(int t=0;t<m;t++){
            int a=(t&((1<<i)-1))|((t>>i)<<(i+1));
            int base=(a&((1<<j)-1))|((a>>j)<<(j+1));
            for(int v=0;v<4;v++){
                int d=in[base+step[v]];
                for(int u=0;u<4;u++)joint[v].at[u]|=Word((d>>u)&1)<<t;
            }
        }
        Set<2> first[4],second[4],parity[4];
        for(int v=0;v<4;v++){
            auto& r=joint[v].at;
            first[v]={{r[0]|r[2],r[1]|r[3]}};
            second[v]={{r[0]|r[1],r[2]|r[3]}};
            parity[v]={{r[0]|r[3],r[1]|r[2]}};
        }
        for(int k=0;k<5;k++){
            observe(n-2,joint,k,out,live,rate);
            observe(n-2,first,k,out+16,live,rate);
            observe(n-2,second,k,out+32,live,rate);
            observe(n-2,parity,k,out+48,live,rate);
            out[64]=n;out[65]=k==4;out[66]=k==4?0:count(k);
            // Cheapest orientation of each single bit or parity with
            // respect to this gate. Permit either phase, record both.
            for(int r=0;r<2;r++){
                int p=0,q=0;
                for(int v=0;v<4;v++){
                    int g=k==4?(v==1||v==2):((v^k)==3);
                    auto& z=(r==0?first:second)[v];
                    p+=count(live^z.at[g]);q+=count(live^z.at[1-g]);
                }
                out[67+2*r]=p*(.25f*rate);out[68+2*r]=q*(.25f*rate);
            }
            int p=0,q=0;
            for(int v=0;v<4;v++){
                int g=k==4?(v==1||v==2):((v^k)==3);
                p+=count(live^parity[v].at[g]);q+=count(live^parity[v].at[1-g]);
            }
            out[71]=std::min(p,q)*(.25f*rate);
            out+=WIDTH;
        }
    }
    return 1;
}
}

extern "C" int cofactors(int batch,int n,const unsigned char* src,float* out,int width){
    if(!src||!out||n<2||n>8||batch<1||batch>1024||width!=WIDTH)return 0;
    for(int j=0;j<batch;j++){
        if(!build(n,src,out))return 0;
        src+=1<<n;
        out+=WIDTH*(n*(n-1)*5/2);
    }
    return 1;
}
