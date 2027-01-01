// Minimum-cost assignment of a variable-size unordered wire set to slots.
// Targets occupy the first count[b] columns. Stable ties choose lower slots.
// Independent of BLAS, PyTorch, GPU kernels and external solver libraries.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>

namespace {
constexpr int CAP=10;
constexpr int MASK=1<<CAP;
}
extern "C" int align_rows(int n,int k,const float* cost,const int32_t* count,int32_t* slot) {
    if(n<1||n>65536||k<1||k>CAP||!cost||!count||!slot)return -1;
    std::array<double,MASK> sum;
    std::array<int,MASK> last;
    for(int row=0;row<n;row++,cost+=k*k,slot+=k) {
        int len=count[row];
        if(len<0||len>k)return -2;
        std::fill_n(slot,k,-1);
        double opt=std::numeric_limits<double>::infinity();
        int goal=-1;
        sum[0]=0;
        if(len==0)continue;
        for(int mask=1;mask<(1<<k);mask++) {
            int col=__builtin_popcount(unsigned(mask))-1;
            if(col>=len)continue;
            double best=std::numeric_limits<double>::infinity();
            int pick=-1;
            for(int rest=mask;rest;rest=rest&(rest-1)) {
                int j=__builtin_ctz(unsigned(rest));
                double v=cost[j*k+col];
                if(!std::isfinite(v))return -3;
                double z=sum[mask^(1<<j)]+v;
                if(z<best){best=z;pick=j;}
            }
            if(pick<0)return -4;
            last[mask]=pick;
            sum[mask]=best;
            if(col+1==len&&best<opt){opt=best;goal=mask;}
        }
        if(goal<0)return -5;
        for(int j=len-1;j>=0;j--) {
            slot[j]=last[goal];
            goal^=1<<slot[j];
        }
        if(goal!=0)return -6;
    }
    return 1;
}
