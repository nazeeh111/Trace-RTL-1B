// Project the full relation onto live bit vectors. Every reachable row
// intersects the tuples allowed by *all* source assignments in its fiber.
// Incomparable inputs with tied signatures stay in their original order.
// This can miss matches. Every successful match has a complete row witness.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>

namespace {
using U=unsigned char;
struct Tables {
    U masks[8][16]={};
    Tables(){
        for(int t=0;t<8;t++) for(int m=0;m<16;m++) for(int v=0;v<4;v++) {
            int w=t&4?((v>>1)|((v&1)<<1)):v;
            if((m>>v)&1) masks[t][m]|=1<<(w^(t&3));
        }
    }
};
const Tables lookup;

struct Side {
    std::array<uint16_t,16> count;
    int bit;
    bool operator<(const Side &b) const {
        if(count!=b.count)return count<b.count;
        return bit<b.bit;
    }
};
}

extern "C" int standard(int n,const U* data,U* dst){
    if(n<1||n>8||!data||!dst)return 0;
    int rows=1<<n;
    U table[256];
    std::memset(table,15,rows);
    for(int j=0;j<256;j++){
        int r=j/8,m=1<<(j%8);
        if(!(data[32*(n+4)+r]&m))continue;
        int q=0,a=0;
        for(int b=0;b<n;b++)if(data[b*32+r]&m)q|=1<<b;
        for(int b=0;b<4;b++)if(data[(b+n)*32+r]&m)a|=1<<b;
        if(!(table[q]&=a))return 0;
    }
    unsigned freq[16]={};
    for(int z=0;z<rows;z++)freq[table[z]]++;
    unsigned best_hist[16]={};
    U best[256]={},index[8]={},output=0;
    bool have=false;
    for(int t=0;t<8;t++){
        const U* perm=lookup.masks[t];
        unsigned f[16]={};
        for(int i=0;i<16;i++)f[perm[i]]=freq[i];
        if(have&&std::lexicographical_compare(best_hist,best_hist+16,f,f+16))continue;
        Side order[8]={};
        for(int i=0;i<n;i++){
            Side a{},b{};
            int stride=1<<i;
            a.bit=i*2;
            b.bit=i*2+1;
            for(int v=0;v<rows;v+=2*stride)
                for(int j=v;j<v+stride;j++){
                    a.count[perm[table[j]]]++;
                    b.count[perm[table[j+stride]]]++;
                }
            // Lexicographically order the zero and one cofactors.
            order[i]=std::min(a,b);
            for(int j=i;j>0&&order[j]<order[j-1];j--)std::swap(order[j],order[j-1]);
        }
        int start=0;
        for(int i=0;i<n;i++)if(order[i].bit&1)start|=1<<(order[i].bit/2);
        U map[256],trial[256];
        map[0]=start;
        trial[0]=perm[table[start]];
        for(int j=1;j<rows;j++){
            int low=__builtin_ctz(unsigned(j));
            map[j]=map[j&(j-1)]^(1<<(order[low].bit/2));
            trial[j]=perm[table[map[j]]];
        }
        if(have&&std::equal(f,f+16,best_hist)&&std::memcmp(trial,best,rows)>=0)continue;
        std::memcpy(best_hist,f,sizeof(f));
        std::memcpy(best,trial,rows);
        for(int i=0;i<n;i++)index[i]=order[i].bit;
        output=t;
        have=true;
    }
    if(!have)return 0;
    dst[0]=output;
    std::memcpy(dst+1,index,n);
    std::memcpy(dst+n+1,best,rows);
    return 1;
}
