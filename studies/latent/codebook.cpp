// Decide a codebook and two node capabilities. For the two learned
// columns H and K, both programmable per control word, test all feasible
// pairs of truth functions. Do not project the constraints independently.
#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
#include <tuple>

using U = uint16_t;
using Choices = std::array<U,16>;

static inline int pick(int x){return __builtin_ctz(unsigned(x));}
static inline int truth(int f,int a,int b){
    return ((f&1?~a&~b:0)|(f&2?a&~b:0)|(f&4?~a&b:0)|(f&8?a&b:0))&15;
}

static int plane(int t,int h,int k){
    if(t==0)return k;
    return truth(k,t==1?10:12,h);
}

// Obligations are bit masks of the valid triples on the P,V,Z wires,
// supplied jointly for every lane input. Build the compatible H,K
// relation via inverse images of the decoder for each carry phase.
extern "C" int codes(int n,int r,int m,int retain,const U* keys,const U* prices,
        const U* dec,const U* tasks,int32_t* summary,int32_t* programs){
    if(n<1||n>1024||r<1||m<1||retain<1)return -1;
    std::vector<Choices> valid(n),other(n);
    std::vector<int> seq(n);
    Choices pre[3][16]={};
    for(int t=0;t<3;t++)for(int h=0;h<16;h++)for(int k=0;k<16;k++)
        pre[t][h][plane(t,h,k)]|=1<<k;
    int nsol=0;
    // For a permitted set of K tables, the list of all executable
    // K expressions is a bit vector in increasing cost order.
    if(m>1024||!std::is_sorted(prices,prices+m))return -3;
    const int words=(m+63)/64;
    std::vector<std::array<uint64_t,16>> cover(65536);
    for(int v=0;v<16;v++)for(int j=0;j<m;j++)if(keys[j]>>v&1)
        cover[1<<v][j/64]|=uint64_t(1)<<(j%64);
    for(int v=1;v<65536;v++)if((v&(v-1))!=0){
        for(int l=0;l<words;l++)cover[v][l]=cover[v&(v-1)][l]|cover[v&-v][l];
    }
    for(int b=0;b<r;b++){
        const U* cell=dec+3*b;
        int image[4];
        for(int v=0;v<4;v++)image[v]=(cell[0]>>v&1)+2*(cell[1]>>v&1)+4*(cell[2]>>v&1);
        bool ok=true;
        for(int j=0;j<n;j++){
            valid[j].fill(0);
            other[j].fill(0);
            seq[j]=j;
            bool any=false;
            for(int f=0;f<2;f++){
                int row[4]={};
                for(int l=0;l<4;l++){
                    int mask=tasks[j*8+4*f+l];
                    for(int v=0;v<4;v++)if(mask>>image[v]&1)row[l]|=1<<v;
                }
                if(!(row[0]&&row[1]&&row[2]&&row[3]))continue;
                any=true;
                auto& a=f?other[j]:valid[j];
                for(int h=0;h<16;h++){
                    int allowed=65535;
                    for(int l=0;l<4;l++){
                        int d=row[l]>>(h>>l&1);
                        static constexpr int var[4]={0xaaaa,0xcccc,0xf0f0,0xff00};
                        allowed&=((d&1)?~var[l]:0)|((d&4)?var[l]:0);
                    }
                    a[h]=allowed;
                }
            }
            if(!any){ok=false;break;}
        }
        if(!ok)continue;
        for(int t=0;t<3;t++){
            std::vector<Choices> rows(n);
            std::vector<int> cnt(n,0);
            for(int j=0;j<n;j++)for(int h=0;h<16;h++){
                int a=valid[j][h]|other[j][h],z=0;
                if(t==0)z=a;
                else for(;a;a&=a-1)z|=pre[t][h][pick(a)];
                rows[j][h]=z;
                cnt[j]+=__builtin_popcount(z);
            }
            std::sort(seq.begin(),seq.end(),[&](int i,int j){return cnt[i]<cnt[j];});
            if(!cnt[seq[0]])continue;
            using Entry=std::tuple<int,int,int>;
            std::vector<Entry> best;
            for(int i=0;i<m;i++){
                if(int(best.size())==retain&&prices[i]+prices[0]>=std::get<0>(best.back()))break;
                std::array<uint64_t,16> active;
                active.fill(~uint64_t(0));
                bool possible=true;
                for(int j:seq){
                    int reach=0;
                    for(int bits=keys[i];bits;bits&=bits-1)reach|=rows[j][pick(bits)];
                    uint64_t any=0;
                    for(int l=0;l<words;l++)any|=(active[l]&=cover[reach][l]);
                    if(!any){possible=false;break;}
                }
                if(!possible)continue;
                int count=0;
                for(int l=0;l<words&&count<retain;l++){
                    for(uint64_t bits=active[l];bits&&count<retain;bits&=bits-1){
                        int k=l*64+__builtin_ctzll(bits);
                        Entry entry{prices[i]+prices[k],i,k};
                        if(int(best.size())==retain&&entry>=best.back()){count=retain;break;}
                        best.insert(std::lower_bound(best.begin(),best.end(),entry),entry);
                        if(int(best.size())>retain)best.pop_back();
                        count++;
                    }
                }
            }
            for(auto [bill,i,k]:best){
                int hmask=keys[i],kmask=keys[k];
                auto* z=summary+5*nsol;
                z[0]=b;z[1]=t;z[2]=i;z[3]=k;z[4]=bill;
                for(int j=0;j<n;j++){
                    int x=-1;
                    for(int nodes=hmask;nodes;nodes&=nodes-1){
                        int h=pick(nodes),ks=rows[j][h]&kmask;
                        if(!ks)continue;
                        int y=pick(ks),u=plane(t,h,y);
                        int tag=(valid[j][h]>>u&1)?0:1;
                        x=h+16*y+256*tag;
                        break;
                    }
                    if(x<0)return -2;
                    programs[nsol*n+j]=x;
                }
                nsol++;
            }
        }
    }
    return nsol;
}
