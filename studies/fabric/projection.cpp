// Fast observable geometry for ordered gate strings, without constructing
// any completion. Each mode is a union of whole obligations. Project each
// surviving alternative separately. Only after projection can they be
// merged. The three independent support prices are a lower bound for
// one specific terminal library, never for physical cell area.
#include <cstdint>
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
namespace {
using U=uint32_t;
using M=uint16_t;
constexpr int MAX=96, W=16;
struct View {
    std::array<uint64_t,W> a;
};
inline bool ok(U x){
    return (x&255) && (x&65280) && (x&16711680) && (x>>24);
}
inline U pull(const uint8_t *gate,U x){
    U r=0;
    for(int j=0;j<4;j++)r|=U(gate[256*j+((x>>(8*j))&255)])<<(8*j);
    return r;
}
struct Rows {
    int n;
    U v[16];
    void add(U x){
        if(!ok(x))return;
        for(int i=0;i<n;i++)if(!(x&~v[i]))return;
        for(int i=0;i<n;)if(!(v[i]&~x))v[i]=v[--n];else i++;
        v[n++]=x;
    }
};
int minimum(M *need,const View *table,int n,int words){
    for(int j=0;j<words;j++){
        uint64_t v=table[need[0]].a[j];
        for(int i=1;i<n && v;i++)v&=table[need[i]].a[j];
        if(v)return 64*j+__builtin_ctzll(v);
    }
    return -1;
}
}
extern "C" int project_pairs(int n,int m,int gates,int count,const U* goals,
            const M* bank,const int* prices,const uint8_t *pullbacks,const int* alternatives,
            const int* charges,const M* projection,const int* pairs,int *stats,
            M *margins,float *structure){
    if(n<1||n>MAX||m<1||m>W*64||count<1||gates<1)return -1;
    for(int j=0;j<gates;j++)if(alternatives[j]<1||alternatives[j]>2)return -3;
    if(!std::is_sorted(prices,prices+m))return -4;
    // Cache by exact support. Compose unions lazily to avoid zeroing
    // or reading eight MB of unrelated data on small requests.
    std::vector<View> table(65536);
    bool ready[65536]={};
    int words=(m+63)/64;
    for(int v=0;v<16;v++){
        ready[1<<v]=true;
        for(int j=0;j<m;j++)if((bank[j]>>v)&1)
            table[1<<v].a[j>>6]|=uint64_t(1)<<(j&63);
    }
    Rows left[MAX],first[MAX];
    for(int i=0;i<n;i++){
        left[i].n=0;
        for(int b=0;b<4;b++)left[i].add(goals[4*i+b]);
        if(left[i].n==0)return -5;
    }
    auto step=[&](int gate,const Rows &from,Rows &to){
        if(gate<0){to=from;return;}
        to.n=0;
        for(int k=0;k<from.n;k++)for(int h=0;h<alternatives[gate];h++)
            to.add(pull(pullbacks+1024*(gate*2+h),from.v[k]));
    };
    int before=-2;
    bool alive=false;
    int success=0;
    for(int j=0;j<count;j++){
        int a=pairs[2*j],b=pairs[2*j+1];
        if(a>=gates||b>=gates||a< -1||b< -1)return -6;
        int *q=stats+8*j;
        q[0]=-1;
        if(a!=before){
            before=a;
            alive=true;
            for(int i=0;i<n;i++){
                step(a,left[i],first[i]);
                if(first[i].n==0){alive=false;break;}
            }
        }
        if(!alive)continue;
        M *dst=margins+3*n*j;
        float *features=structure+5*n*j;
        int i;
        for(i=0;i<n;i++){
            Rows r;
            step(b,first[i],r);
            if(r.n==0)break;
            M u[3]={};
            int triples=0,total=0;
            U seen=0,all=~U(0);
            for(int h=0;h<r.n;h++){
                U t=r.v[h];
                seen|=t;all&=t;
                int active=1;
                M s[3]={65535,65535,65535};
                for(int p=0;p<4;p++){
                    int v=(t>>(p*8))&255;
                    active*=__builtin_popcount(unsigned(v));
                    for(int c=0;c<3;c++)s[c]&=projection[(c*4+p)*256+v];
                }
                triples+=active;
                total+=__builtin_popcount(t);
                for(int c=0;c<3;c++)u[c]|=s[c];
            }
            features[5*i]=r.n/16.f;
            features[5*i+1]=__builtin_popcount(seen)/32.f;
            features[5*i+2]=__builtin_popcount(all)/32.f;
            features[5*i+3]=total/(32.f*r.n);
            features[5*i+4]=float(triples);
            for(int c=0;c<3;c++)dst[n*c+i]=u[c];
        }
        if(i<n)continue;
        for(int k=0;k<3*n;k++)if(!ready[dst[k]]){
            M s=dst[k];
            auto &v=table[s].a;
            for(int x=s;x;x&=x-1){
                auto &bit=table[x&-x].a;
                for(int t=0;t<words;t++)v[t]|=bit[t];
            }
            ready[s]=true;
        }
        q[7]=(a<0?0:charges[a])+(b<0?0:charges[b]);
        q[0]=q[7];
        for(int c=0;c<3;c++){
            int key=minimum(dst+c*n,table.data(),n,words);
            if(key<0||key>=m)return -7;
            q[4+c]=bank[key];
            q[1+c]=prices[key];
            q[0]+=prices[key];
        }
        success++;
    }
    return success;
}
