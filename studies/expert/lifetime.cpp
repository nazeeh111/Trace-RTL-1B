// Bounded exact synthesis by enumerating last uses. For m live signals,
// r future binary gates and two outputs, at least m+r input incidences
// (including uses by the outputs) are necessary, and only 2r+2 exist.
// Every fan-in kept alive after its use consumes one unit of r+2-m.
// Intersect the relation whenever replacing or discarding a live wire.
#include "phase.cpp"
#include <cstring>
#include <memory>

namespace {
using Octet=std::uint8_t;
using U64=std::uint64_t;
constexpr int BOUND=7, PORTS=8, STATE=27;
struct Row {
    Octet at[256];
    bool shrink(int n,int j,Row& child)const{
        int block=1<<j;
        for(int base=0;base<(1<<n);base+=2*block)
            for(int i=0;i<block;i++)
                if(!(child.at[base/2+i]=at[base+i]&at[base+i+block]))return false;
        return true;
    }
};
struct Transition {
    Octet i,j,k,keep,width;
    Octet old[8];
    Octet code[256];
    bool project(const Row& src,Row& dst,int n)const{
        std::memset(dst.at,15,1<<width);
        for(int x=0;x<(1<<n);x++)if(!(dst.at[code[x]]&=src.at[x]))return false;
        return true;
    }
};
struct Precompute {
    Transition table[9][560];
    int ends[9][3]={};
    Precompute(){
        for(int n=2;n<=PORTS;n++){
            int count=0;
            for(int keep=0;keep<=2;keep++){
                if(n-1+keep<=PORTS){
                    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int op=0;op<5;op++)
                    for(int mask=0;mask<4;mask++){
                        if(__builtin_popcount(unsigned(mask))!=keep)continue;
                        Transition& a=table[n][count++];
                        a.i=i;a.j=j;a.k=op;a.keep=keep;a.width=n-1+keep;
                        int len=0;
                        for(int v=0;v<n;v++){
                            if((v==i&&!(mask&1))||(v==j&&!(mask&2)))continue;
                            a.old[len++]=v;
                        }
                        for(int x=0;x<(1<<n);x++){
                            int y=0;
                            for(int h=0;h<len;h++)y|=((x>>a.old[h])&1)<<h;
                            int l=(x>>i)&1,r=(x>>j)&1;
                            int z=op==4?l^r:(l^(op&1))&(r^(op>>1));
                            a.code[x]=y|(z<<len);
                        }
                    }
                }
                ends[n][keep]=count;
            }
        }
    }
};

struct Enumerator {
    const Precompute* cache;
    int n,d;
    const int* lib;
    int* result;
    Octet *xors,*prices;
    U64 *stats,cap;
    bool cutoff=false;
    int ops[3*BOUND]={};
    int ids[BOUND+1][8]={};

    void record(int a,int b){
        int roots[2]={a,b};
        int plan[12];
        int slots[BOUND],count=0,largest=0,xor_count=0;
        for(int t=0;t<d;t++){
            int i=ops[3*t],j=ops[3*t+1],k=ops[3*t+2];
            if(k==4)xor_count++;
            if(j>=n)continue;
            int slot=5*(i*(2*n-i-1)/2+j-i-1)+k;
            slots[count++]=slot;
            largest=std::max(largest,int(prices[slot]));
        }
        // All primary-only gates commute to the beginning, even if
        // an operand's last use occurs in a different order.
        for(int i=0;i<count;i++){
            int q=slots[i];
            xors[q]=std::min(int(xors[q]),xor_count);
        }
        ++stats[4];
        if(d&&largest<=d*std::min({lib[1],lib[2],lib[3],lib[4],lib[5],lib[6]}))return;
        Plan solver{n,d,ops,lib,roots,plan};
        if(!solver.solve()||plan[0]<0||plan[0]>=255){cutoff=true;return;}
        ++stats[5];
        for(int i=0;i<count;i++){
            int q=slots[i];
            prices[q]=std::min(int(prices[q]),plan[0]);
        }
        if(plan[0]<result[24]){
            std::copy_n(ops,3*d,result+1);
            result[22]=a;
            result[23]=b;
            result[24]=plan[0];
            result[25]=xor_count;
        }
    }
    static inline int bit(int x,int code){
        return (code<0?0:((x>>(code>>1))&1))^(code&1);
    }
    void finish(int m,const Row& r){
        if(m>2)return;
        auto original=[&](int x){return x<0?x:2*ids[d][x>>1]+(x&1);};
        for(int a=-2;a<2*m;a++)for(int b=-2;b<2*m;b++){
            if(m==2&&(a<0||b<0||a/2==b/2))continue;
            if(m==1&&a<0&&b<0)continue;
            bool ok=true;
            for(int x=0;x<(1<<m);x++){
                int index=bit(x,a)+2*bit(x,b);
                if(!(r.at[x]&(1<<index))){ok=false;break;}
            }
            if(ok)record(original(a),original(b));
        }
    }
    void visit(int t,int m,const Row& r){
        if(t==d){finish(m,r);return;}
        int slack=d-t+2-m;
        if(m<2||slack<0||m>8||t<0||t>=BOUND)return;
        const int* current=ids[t];
        int* next=ids[t+1];
        int* op=ops+t*3;
        int end=cache->ends[m][std::min(slack,2)];
        int lo=t?op[-3]:-1,hi=t?op[-2]:-1;
        for(int q=0;q<end;q++){
            const auto& step=cache->table[m][q];
            int i=current[step.i],j=current[step.j];
            // Choose the lexicographically earliest order for two
            // consecutive independent gates. No inversion is mandatory.
            if(t&&j<n+t-1&&(i<lo||(i==lo&&(j<hi||(j==hi&&step.k<=op[-1])))))continue;
            if(++stats[0]>cap){cutoff=true;return;}
            Row child;
            if(!step.project(r,child,m))continue;
            ++stats[1];
            for(int h=0;h<step.width-1;h++)next[h]=current[step.old[h]];
            next[step.width-1]=n+t;
            op[0]=i;op[1]=j;op[2]=step.k;
            visit(t+1,step.width,child);
            if(cutoff)return;
        }
    }
    void supports(int m,int bits,int begin,const Row& r){
        if(m<=d+2 && (!d||m>=2)){
            int size=0;
            for(int i=0;i<n;i++)if(bits>>i&1)ids[0][size++]=i;
            ++stats[3];
            visit(0,m,r);
            if(cutoff)return;
        }
        if((d&&m<=2)||m<1)return;
        int j=0;
        for(int i=0;i<n;i++)if(bits>>i&1){
            if(i>=begin){
                ++stats[2];
                Row sub;
                if(r.shrink(m,j,sub)){
                    supports(m-1,bits^(1<<i),i+1,sub);
                    if(cutoff)return;
                }
            }
            j++;
        }
    }
    int solve(const Octet* rows,int limit){
        int actions=n*(n-1)*5/2;
        std::fill_n(xors,actions,255);std::fill_n(prices,actions,255);
        std::fill_n(stats,6,U64(0));
        std::fill_n(result,STATE,0);
        result[24]=255;
        Row r;
        for(int x=0;x<(1<<n);x++){
            if(!rows[x]||rows[x]>15)return -9;
            r.at[x]=rows[x];
        }
        for(d=0;d<=limit;d++){
            supports(n,(1<<n)-1,0,r);
            if(cutoff){
                std::fill_n(xors,actions,255);std::fill_n(prices,actions,255);
                std::fill_n(result,STATE,0);
                result[24]=255;result[26]=d;
                return -3;
            }
            if(stats[4])return d;
        }
        return -1;
    }
};
}

extern "C" int lifetimes(int b,int n,int limit,U64 cap,const Octet* rows,const int* lib,
                         int* state,Octet* xors,Octet* price,U64* stats){
    if(b<1||b>1024||n<2||n>PORTS||limit<0||limit>BOUND||cap<1||
       !rows||!lib||!state||!xors||!price||!stats)return 0;
    for(int j=0;j<7;j++)if(lib[j]<=0||lib[j]>8)return 0;
    static const Precompute cache;
    int count=n*(n-1)*5/2;
    for(int i=0;i<b;i++){
        Enumerator task{&cache,n,0,lib,state,xors,price,stats,cap};
        state[0]=task.solve(rows,limit);
        if(state[0]<-3)return 0;
        rows+=1<<n;state+=STATE;
        xors+=count;price+=count;stats+=6;
    }
    return 1;
}
