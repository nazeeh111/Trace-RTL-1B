// Evaluate backward slices in a batch. A problem is a set of modes.
// For a fixed mode one of several *complete alternatives* must work
// at all four local input rows. A row accepts any subset of the eight
// three-bit assignments. Preimage never distributes alternatives across
// rows. For a fixed decomposition try each order of the output columns
// while retaining whole three-function tuples as witnesses.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <numeric>
#include <limits>

namespace {
using M = uint16_t;
using U = uint32_t;
using Byte = uint8_t;
using Vec = std::array<M,3>;
constexpr int Max = 96;

struct Term {
    U truth; // four bytes containing the row masks
    U choice; // competing branch labels, preserved for replay
};
int count(U x){return __builtin_popcount(x);}
int low(U x){return __builtin_ctz(x);}
bool valid(U x){return (x&255)&&(x&65280)&&(x&16711680)&&(x>>24);}
bool subset(U a,U b){return (a&~b)==0;}

struct Row {
    std::vector<Term> alternatives;
    // Canonicalize dominated witnesses for this mode. Do not combine
    // two incomparable boxes as their rowwise OR would admit new tuples.
    void put(Term x){
        if(!valid(x.truth))return;
        for(auto w:alternatives)if(subset(x.truth,w.truth))return;
        auto f=std::remove_if(alternatives.begin(),alternatives.end(),
                    [&](Term y){return subset(y.truth,x.truth);});
        alternatives.erase(f,alternatives.end());
        alternatives.push_back(x);
    }
};

struct Gates {
    // map[(gate,choice,row,mask)] is a byte of legal predecessor triples
    const Byte* map;
    const int* choices;
    const int* prices;
    void apply(int t,const Row& prev,Row& out,int step)const {
        out.alternatives.clear();
        for(int j=0;j<choices[t];j++){
            auto m=map+(2*t+j)*1024;
            for(auto k:prev.alternatives) {
                U z=0;
                for(int p=0;p<4;++p)
                    z|=U(m[256*p+((k.truth>>(8*p))&255)])<<(8*p);
                out.put({z,k.choice|(U(j)<<(step+2))});
            }
        }
    }
};

struct Satisfy {
    // Cache the Cartesian product for a repeated four-row obligation.
    // All entries are 12-bit packed triples of two-input functions.
    std::vector<M> table;
    Vec available{};
    void build(U mask){
        table.clear();
        available.fill(0);
        for(U i=mask&255;i;i&=i-1)
        for(U j=(mask>>8)&255;j;j&=j-1)
        for(U k=(mask>>16)&255;k;k&=k-1)
        for(U l=mask>>24;l;l&=l-1){
            U v=(low(i))|(low(j)<<3)|(low(k)<<6)|(low(l)<<9);
            U z=0;
            for(int r=0;r<3;++r) {
                int x=v>>r;
                int b=(x&1)|((x>>2)&2)|((x>>4)&4)|((x>>6)&8);
                z|=b<<(r*4);
                available[r]|=M(1u<<b);
            }
            table.push_back(M(z));
        }
    }
};
struct Pool {
    struct Slot {U key=0; Satisfy value;};
    // Use indices with a full key check. Values are only borrowed until
    // the next lookup, so collisions can affect work but never meaning.
    std::vector<Slot> pool;
    Pool():pool(8192){}
    const Satisfy& obtain(U key){
        Slot& s=pool[(key*U(2654435769))>>19];
        if(key!=s.key){
            s.key=key;
            s.value.build(key);
        }
        return s.value;
    }
};

struct Palette {
    const M* mask;
    const int* price;
    int n;
    // word-wise sets of all feasible catalogues for each required
    // response mask. Only masks that occur are memoized.
    int cover(const M* need,int modes)const{
        for(int i=0;i<n;++i){
            int j=0;
            for(;j<modes && (mask[i]&need[j]);++j){}
            if(j==modes)return i;
        }
        return -1;
    }
};

struct Guess {
    int value=10000;
    Vec sets{};
    std::array<int,3> costs{};
    std::array<int,3> ord{};
    std::array<M,Max> tables{};
    std::array<U,Max> branches{};
    int unionbound=0;
};

struct Solver {
    const Palette& bank;
    int n;
    Pool cache;
    std::array<std::vector<U>,Max> tuples;
    std::array<std::vector<U>,Max> temp;
    std::array<std::array<M,Max>,3> first;
    std::array<M,Max> need;
    std::array<int,3> weak;
    Solver(const Palette& b,int k):bank(b),n(k){}

    int collect(const Row* rows) {
        int total=0;
        for(int i=0;i<n;++i){
            auto& all=tuples[i];
            all.clear();
            Vec v{};
            for(auto h:rows[i].alternatives){
                const auto& f=cache.obtain(h.truth);
                for(int j=0;j<3;j++)v[j]|=f.available[j];
                for(M q:f.table)all.push_back((h.choice<<12)|q);
            }
            for(int k=0;k<3;k++)first[k][i]=v[k];
            total+=int(all.size());
        }
        return total;
    }
    void extract(const std::vector<U>& seq,M cap,int r,int next,int i){
        M marg=0;
        auto& dst=temp[i];dst.clear();
        for(U j:seq){
            if((cap>>((j>>(4*r))&15))&1){
                marg|=1u<<((j>>(4*next))&15);
                dst.push_back(j);
            }
        }
        need[i]=marg;
    }
    bool solve(const Row* rows,Guess& best,int* details,float* feature){
        int total=collect(rows);
        feature[0]=float(total)/float(n*4096);
        int floor=0;
        for(int r=0;r<3;r++) {
            auto a=first[r].data();
            weak[r]=bank.cover(a,n);
            if(weak[r]<0)return false;
            floor+=bank.price[weak[r]];
            M u=0,t=65535;
            int s=0,k=0;
            for(int i=0;i<n;++i){
                u|=a[i];t&=a[i];s+=count(a[i]);k+=count(a[i])==1;
            }
            feature[1+5*r]=float(bank.price[weak[r]])/21.f;
            feature[2+5*r]=float(count(u))/16.f;
            feature[3+5*r]=float(count(t))/16.f;
            feature[4+5*r]=float(s)/float(n*16);
            feature[5+5*r]=float(k)/float(n);
        }
        best.unionbound=floor;
        std::array<int,3> order{0,1,2};
        int orderid=0;
        do {
            int a=order[0],b=order[1],c=order[2];
            int j=weak[a];
            for(int i=0;i<n;i++)extract(tuples[i],bank.mask[j],a,b,i);
            int k=bank.cover(need.data(),n);
            if(k<0)return false;
            for(int i=0;i<n;i++){
                M m=0;
                for(U q:temp[i])
                    if((bank.mask[k]>>((q>>(4*b))&15))&1)
                        m|=1u<<((q>>(4*c))&15);
                need[i]=m;
            }
            int l=bank.cover(need.data(),n);
            if(l<0)return false;
            int val=bank.price[j]+bank.price[k]+bank.price[l];
            details[orderid++]=val;
            if(val>=best.value)continue;
            best.value=val;
            best.ord=order;
            best.sets[a]=bank.mask[j];best.sets[b]=bank.mask[k];best.sets[c]=bank.mask[l];
            best.costs[a]=bank.price[j];best.costs[b]=bank.price[k];best.costs[c]=bank.price[l];
            for(int i=0;i<n;i++){
                auto& src=temp[i];
                const auto f=std::find_if(src.begin(),src.end(),[&](U q){
                    return (bank.mask[k]>>((q>>(4*b))&15))&1 &&
                           (bank.mask[l]>>((q>>(4*c))&15))&1;
                });
                if(f==src.end())return false;
                best.tables[i]=*f&4095;
                best.branches[i]=*f>>12;
            }
        }while(std::next_permutation(order.begin(),order.end()));
        return best.value<10000;
    }
};
} // namespace


// Each output row contains total cost, final cover cost, independent
// lower bound, cover masks, per-role prices, order, six alternatives,
// and one (tuple,branch) pair per mode. A negative cost is infeasible.
extern "C" int contracts(int n,int b,int a,int batch,int depth,
                const U* spec,const M* bank,const int* prices,
                const Byte* trans,const int* counts,const int* weights,
                const int* actions,int* report,float* features){
    if(n<1||n>Max||b<1||a<1||batch<1||depth<0||depth>12)return -1;
    try{
        Gates gates{trans,counts,weights};
        Palette catalog{bank,prices,b};
        Solver solver(catalog,n);
        std::array<Row,Max> init,temp1,temp2;
        for(int i=0;i<n;++i){
            for(int j=0;j<4;j++)init[i].put({spec[i*4+j],U(j)});
            if(init[i].alternatives.empty())return -2;
        }
        int good=0;
        for(int h=0;h<batch;++h){
            auto prev=init.data(),next=temp1.data();
            int spent=0;
            bool valid=true;
            for(int s=0;s<depth;++s){
                int t=actions[h*depth+s];
                if(t==-1)break;
                if(t<0||t>=a||counts[t]<1||counts[t]>2)return -3;
                spent+=weights[t];
                for(int i=0;i<n;++i){
                    gates.apply(t,prev[i],next[i],s);
                    if(next[i].alternatives.empty()){valid=false;break;}
                }
                if(!valid)break;
                prev=next;
                next=next==temp1.data()?temp2.data():temp1.data();
            }
            auto q=report+h*(18+n*2);
            q[0]=-1;
            if(!valid)continue;
            Guess v;
            if(!solver.solve(prev,v,q+12,features+16*h))return -4;
            ++good;
            q[0]=v.value+spent;
            q[1]=v.value;
            q[2]=v.unionbound;
            for(int j=0;j<3;j++){
                q[3+j]=v.sets[j];
                q[6+j]=v.costs[j];
                q[9+j]=v.ord[j];
            }
            for(int j=0;j<n;j++){
                q[18+2*j]=v.tables[j];
                q[19+2*j]=int(v.branches[j]);
            }
        }
        return good;
    }catch(...){return -5;}
}
