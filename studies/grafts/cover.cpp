// Controlled two-signal interpolation beneath the learned outputs.
// For each row return an exact set of *four-bit truth functions* on
// a pair of new divisors. A conflicting collision removes the pair.
#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using U=uint16_t;
using D=uint8_t;
struct Mat {
    U value[16][16][16][16]{};
    Mat() {
        for(int x=0;x<16;x++)for(int y=0;y<16;y++)
            for(int a=0;a<16;a++)for(int b=0;b<16;b++){
                if(a&b)continue;
                int yes=0,no=0;
                for(int i=0;i<4;i++){
                    int k=((x>>i)&1)+2*((y>>i)&1);
                    if(a>>i&1)yes|=1<<k;
                    if(b>>i&1)no|=1<<k;
                }
                if(yes&no)continue;
                for(int f=0;f<16;f++)
                    if(!(f&no)&&!(~f&yes))value[x][y][a][b]|=U(1)<<f;
            }
    }
};
const Mat mat;
}
extern "C" int covers(int n,int count,int size,const U* masks,const int* price,
                      const D* on,const D* off,const D* inputs,int* outputs){
    if(n<1||n>512||count<2||count>128||size<1||size>65536)return -1;
    for(int i=0;i<size;i++)
        if(!masks[i]||price[i]<0||(i&&price[i]<price[i-1]))return -2;
    for(int i=0;i<n;i++)if(on[i]>=16||off[i]>=16||(on[i]&off[i]))return -3;
    for(int i=0;i<n*count;i++)if(inputs[i]>=16)return -4;
    int matches=0;
    std::array<U,512> rows;
    for(int i=0;i<count;i++)for(int j=0;j<count;j++){
        int* dst=outputs+(i*count+j)*(n+1);
        dst[0]=-1;
        if(i==j)continue;
        int k=0;
        for(;k<n;k++) {
            U v=mat.value[inputs[i*n+k]][inputs[j*n+k]][on[k]][off[k]];
            if(!v)break;
            rows[k]=v;
        }
        if(k<n)continue;
        for(int ix=0;ix<size;ix++){
            U v=masks[ix];
            int t=0;
            for(;t<n;t++)if(!(v&rows[t]))break;
            if(t!=n)continue;
            dst[0]=ix;
            // Immutable tie order, favor truth functions with no
            // data dependence over arbitrary completions on unused rows.
            for(int r=0;r<n;r++){
                U allow=rows[r]&v;
                dst[1+r]=(allow&1)?0:((allow&32768)?15:__builtin_ctz(unsigned(allow)));
            }
            matches++;
            break;
        }
    }
    return matches;
}

