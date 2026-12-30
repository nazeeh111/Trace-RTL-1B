// A cofactor face has four joint output domains. An input action points
// to one distinguished corner. Preserve both directions of each edge,
// and quotient only by signed permutations of the two output bits.
// This code produces observations. It never authorizes a replacement.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>
namespace {
using U=std::uint8_t;
using W=std::uint64_t;
using Z=std::uint16_t;
constexpr int N=12;

struct Vocabulary {
    Z token[65536]={};
    int size=0;
    Vocabulary(){
        int map[8][16]={};
        for(int t=0;t<8;t++)for(int mask=1;mask<16;mask++)for(int i=0;i<4;i++){
            int x=t&4?((i&1)*2+(i>>1)):i;
            if((mask>>i)&1)map[t][mask]|=1<<(x^(t&3));
        }
        for(int a=0;a<65536;a++){
            if(!(a&15)||!(a&240)||!(a&3840)||!(a&61440))continue;
            int rep=a;
            for(int t=1;t<8;t++){
                int code=0;
                for(int j=0;j<16;j+=4)code|=map[t][(a>>j)&15]<<j;
                rep=std::min(rep,code);
            }
            token[a]=rep==a?++size:token[rep];
        }
    }
};
const Vocabulary vocab;

inline Z word(int a,int b,int c,int d){return vocab.token[a|(b<<4)|(c<<8)|(d<<12)];}

struct Domain{
    U table[1<<N];
    int values[256];
    int count=0;
    bool initialize(int n,int w,const W* data){
        std::memset(table,15,1<<n);
        for(int j=0;j<w;j++)for(int i=0;i<64;i++){
            int v=0;
            for(int b=0;b<4;b++)v|=((data[b*w+j]>>i)&1)<<b;
            if(v==0||v==15)continue;
            int ix=0;
            for(int b=0;b<n;b++)ix|=((data[(b+4)*w+j]>>i)&1)<<b;
            if(table[ix]==15)values[count++]=ix;
            if(!(table[ix]&=v))return false;
        }
        return true;
    }
};
}

extern "C" int vocabulary(){return vocab.size+1;}

extern "C" int faces(int b,int n,int w,const W* src,int capacity,int* offsets,int* ids,float* weights){
    if(!src||!ids||!offsets||!weights||b<1||b>512||w<1||w>4||n<2||n>N||capacity<0)return -1;
    int begin=0,p=0;
    // Map each face once, regardless of its number of constrained corners.
    int counts[8192]={};
    if(vocab.size>=8192)return -2;
    for(int t=0;t<b;t++){
        Domain d;
        if(!d.initialize(n,w,src+t*(n+4)*w))return -3;
        int visited[1<<N]={};
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            int l=1<<i,r=1<<j,mask=l|r;
            Z labels[8][256];
            int num=0;
            for(int z=0;z<d.count;z++){
                int center=d.values[z]&~mask;
                if(visited[center]==mask)continue;
                visited[center]=mask;
                int s[4]={d.table[center],d.table[center|l],d.table[center|r],d.table[center|mask]};
                for(int k=0;k<4;k++){
                    labels[2*k][num]=word(s[k],s[k^1],s[k^2],s[k^3]);
                    labels[2*k+1][num]=word(s[k],s[k^2],s[k^1],s[k^3]);
                }
                ++num;
            }
            std::array<int,256> types;
            for(int k=0;k<8;k++){
                int m=0;
                for(int z=0;z<num;z++){
                    int code=labels[k][z];
                    if(!(counts[code]++))types[m++]=code;
                }
                if(begin+m>capacity)return -4;
                std::sort(types.begin(),types.begin()+m);
                offsets[p++]=begin;
                for(int z=0;z<m;z++){
                    int code=types[z];
                    ids[begin]=code;
                    weights[begin++]=std::sqrt(float(counts[code])/num);
                    counts[code]=0;
                }
            }
        }
    }
    offsets[p]=begin;
    return begin;
}
