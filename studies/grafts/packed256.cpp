// Four-limb variant of ../microcode/sweep.cpp for wide projections.
// Search simultaneous Boolean outputs with sparse, correlated input rows.
// The restrictions carried at the frontier are exact. Beam allocation is
// heuristic, so a miss is never used as a negative feasibility label.
#include <algorithm>
#include <bitset>
#include <array>
#include <cassert>
#include <cstdint>
#include <unordered_set>
#include <vector>
#include <numeric>

namespace {
using U=uint64_t;
using V=std::bitset<256>;
constexpr int CAP=256;
inline int pop(V v){return int(v.count());}
using B=uint8_t;
constexpr int MAX=10, DEPTH=10, WIDTH=64;
inline int pop(U v) { return __builtin_popcountll(v); }
inline U hash64(U x) {
    x^=x>>30; x*=0xbf58476d1ce4e5b9ULL;
    x^=x>>27; x*=0x94d049bb133111ebULL;
    return x^(x>>31);
}

struct Op { B a,b,k; };
// Keep the 64-row order byte-for-byte and fold the remaining limbs.
// Keys affect search diversity only. The full table is used in every test.
U fingerprint(V x,int rows){
    if(x[rows-1])x^=(~V{})>>(CAP-rows);
    const V limb=~U(0);
    U key=0;
    for(int i=0;i<CAP;i+=64){
        U u=(x&limb).to_ullong();
        // Repeated 64-row subfunctions are common. An unweighted
        // XOR fold would make every repeated pair alias to zero.
        if(i==0)key=hash64(u);
        else if(u)key=hash64(key^hash64(u+U(i)));
        x>>=64;
    }
    return key;
}

struct Wire { V value; U key; int id; int dist[3]; };
struct State {
    Wire live[MAX];
    Op op[DEPTH];
    int size=0,price=0;
    U hash=0;
    void add(const Wire& x) {
        assert(size<MAX);
        live[size++]=x;
        hash+=x.key;
    }
};

struct Child {
    U hash; int rank,src;
    B a,b,op,keep;
    V value;
    bool operator<(const Child& x) const {
        return rank<x.rank||(rank==x.rank&&hash<x.hash);
    }
};

struct Target {
    V allow[4],zero[3],one[3],mask;
    int total[3],rows,n,limit,mode,width;
    B allowed[CAP];
    int best=1000000,ng=-1;
    int* ans;
    U *tally;
    std::array<State,WIDTH> pool,born;
    int length=0;
    std::vector<Child> next;
    std::unordered_set<U> seen;

    Wire wire(V v,int id) const {
        Wire w{v,fingerprint(v,rows),id,{0,0,0}};
        for(int j=0;j<3;j++) {
            int d=pop(v&zero[j])+pop((mask^v)&one[j]);
            w.dist[j]=std::min(d,total[j]-d);
        }
        return w;
    }

    // A conditional witness leaves a unary don't-care function for
    // the other root. Test it exactly before computing its *used* cost.
    void save(const State& s,int t,int a,int b) {
        uint32_t live=0;
        if(a>=0)live|=1U<<(a/2);
        if(b>=0)live|=1U<<(b/2);
        int cost=0,gates=0;
        for(int j=t-1;j>=0;j--)if(live>>(n+j)&1) {
            auto e=s.op[j];
            live|=(1U<<e.a)|(1U<<e.b);
            cost+=e.k==4?6:3;
            gates++;
        }
        tally[4]++;
        if(cost>best||(cost==best&&gates>=ng))return;
        best=cost;ng=gates;
        ans[0]=t;ans[1]=a;ans[2]=b;ans[3]=cost;
        for(int j=0;j<t;j++) {
            ans[4+j*3]=s.op[j].a;
            ans[5+j*3]=s.op[j].b;
            ans[6+j*3]=s.op[j].k;
        }
    }
    void finish(const State& s,int t) {
        int first=-1;
        if(t)first=s.size-1;
        for(int axis=0;axis<(t?2:1);axis++) {
            for(int x=first;x<s.size;x++) {
                if(x>=0&&s.live[x].dist[axis])continue;
                V u=x<0?V{}:s.live[x].value;
                int arg=x<0?-2:2*s.live[x].id;
                int r=1<<axis,l=3-r;
                for(int i=0;i<2;i++) {
                    V off=(allow[0]&~u)|(allow[r]&u);
                    V on=(allow[l]&~u)|(allow[3]&u);
                    u^=mask;
                    if((off|on)!=mask)continue;
                    V care=off^on,yes=on&care;
                    for(int j=-1;j<s.size;j++) {
                        V v=(j<0?V{}:s.live[j].value)&care;
                        if(v!=yes&&(care^v)!=yes)continue;
                        int z=(j<0?-2:2*s.live[j].id)+(v!=yes);
                        if(!axis)save(s,t,arg+i,z);
                        else save(s,t,z,arg+i);
                    }
                }
            }
        }
    }

    static int shape(int k,int x) {
        if(k==4)return (x==1||x==2);
        return (x^k)==3;
    }
    State apply(const Child& a,int t) const {
        State z{};
        const auto& s=pool[a.src];
        z.price=s.price+(a.op==4?6:3);
        std::copy_n(s.op,t,z.op);
        z.op[t]={B(s.live[a.a].id),B(s.live[a.b].id),a.op};
        for(int j=0;j<s.size;j++) {
            if(j==a.a&&!(a.keep&1))continue;
            if(j==a.b&&!(a.keep&2))continue;
            z.add(s.live[j]);
        }
        z.add(wire(a.value,n+t));
        assert(z.hash==a.hash);
        return z;
    }

    // Equivalent input words must have a common response after the
    // two operands are replaced. Counting merged words is a heuristic.
    // Intersecting their response masks is required for soundness.
    struct Groups {
        int count=0,nt=0;
        B digits[CAP][4];
        void add(int h,int x,int m) {
            if(h==count) {
                std::fill_n(digits[h],4,15);
                count++;
            }
            nt+=digits[h][x]==15&&m!=15;
            digits[h][x]&=m;
            assert(digits[h][x]);
        }
        int check(int keep,int k) const {
            if(keep==3)return 0;
            int merged=0;
            if(!keep) {
                int j=k^3;
                for(int h=0;h<count;h++) {
                    auto a=digits[h];
                    if(k<4) {
                        if(!(a[j^1]&a[j^2]&a[j^3]))return -1;
                        merged+=(a[j^1]!=15)+(a[j^2]!=15)+(a[j^3]!=15)-
                            (a[j^1]!=15||a[j^2]!=15||a[j^3]!=15);
                    } else {
                        if(!(a[1]&a[2])||!(a[0]&a[3]))return -1;
                        merged+=(a[1]!=15&&a[2]!=15)+(a[0]!=15&&a[3]!=15);
                    }
                }
            } else if(k!=4) {
                int j=keep&k;
                for(int h=0;h<count;h++) {
                    auto a=digits[h];
                    if(!(a[j]&a[j^(3-keep)]))return -1;
                    merged+=a[j]!=15&&a[j^(3-keep)]!=15;
                }
            }
            return merged;
        }
    };
    void grow(int f,int t) {
        const auto& s=pool[f];
        tally[0]++;
        int idx[1<<MAX],sig[CAP]={},m=s.size;
        std::fill_n(idx,1<<m,-1);
        for(int x=0;x<rows;x++)
            for(int i=0;i<m;i++)sig[x]|=int(s.live[i].value[x])<<i;
        int window=0;
        for(int i=0;i<m;i++)for(int j=i+1;j<m;j++) {
            Groups g;
            int filter=~((1<<i)|(1<<j));
            window+=CAP;
            for(int x=0;x<rows;x++) {
                int key=sig[x]&filter;
                int pair=(sig[x]>>i&1)+2*(sig[x]>>j&1);
                if(idx[key]<window)idx[key]=window+g.count;
                g.add(idx[key]-window,pair,allowed[x]);
            }
            V a=s.live[i].value,b=s.live[j].value;
            for(int k=0;k<5;k++) {
                V v=k==4?(a^b):((k&1?mask^a:a)&(k&2?mask^b:b));
                if(v.none()||v==mask)continue;
                Wire fresh=wire(v,t+n);
                bool alias=false;
                for(int r=0;r<m;r++)if(s.live[r].key==fresh.key)alias=true;
                if(alias)continue;
                int demand=s.price+(k==4?6:3);
                // Lower bounds on cost are not used to certify absence.
                for(int keep=0;keep<4;keep++) {
                    int size=m-1+pop(keep);
                    if(size>MAX||size>limit-t+1)continue;
                    tally[1]++;
                    int gain=g.check(keep,k);
                    if(gain<0)continue;
                    tally[2]++;
                    int d[3]={fresh.dist[0],fresh.dist[1],fresh.dist[2]};
                    U key=s.hash+fresh.key;
                    for(int r=0;r<m;r++) {
                        if((r==i&&!(keep&1))||(r==j&&!(keep&2)))key-=s.live[r].key;
                        else for(int u=0;u<3;u++)d[u]=std::min(d[u],s.live[r].dist[u]);
                    }
                    Child h{key,0,f,B(i),B(j),B(k),B(keep),v};
                    if(!fresh.dist[0]||!fresh.dist[1])finish(apply(h,t),t+1);
                    if(t+1==limit||size<2)continue;
                    int diff=d[0]+d[1]+(d[0]>0?2:0)+(d[1]>0?2:0);
                    int hint=fresh.dist[0]+fresh.dist[1]+fresh.dist[2];
                    int rank=75*size+8*demand+(mode?26:12)*diff+(mode?4:2)*d[2]+hint+
                         (mode?1:4)*(g.nt-gain);
                    h.rank=rank;
                    next.push_back(h);
                }
            }
        }
    }

    void run(const V* data) {
        std::copy_n(data,4,allow);
        mask=allow[0]|allow[1]|allow[2]|allow[3];
        rows=pop(mask);
        assert(mask.any()&&mask[rows-1]&&(rows==CAP||!mask[rows]));
        for(int i=0;i<3;i++) {
            int a=i==0?2:i==1?1:3;
            zero[i]=mask^(allow[3-a]|allow[3]);
            one[i]=mask^(allow[0]|allow[a]);
            // For parity, states 00 and 11 have even parity.
            if(i==2)zero[i]=mask^(allow[1]|allow[2]);
            total[i]=pop(zero[i]|one[i]);
        }
        for(int j=0;j<rows;j++) {
            allowed[j]=0;
            for(int k=0;k<4;k++)allowed[j]|=int(allow[k][j])<<k;
        }
        State& root=pool[0];
        for(int j=0;j<n;j++)root.add(wire(data[4+j],j));
        length=1;
        ans[0]=-1;
        finish(root,0);
        // Search one extra horizon when a more shared circuit or
        // cheaper gate mix can lower cost. Deduplicate commuting orders.
        int stop=limit;
        for(int t=0;t<stop&&length;t++) {
            if(ng>=0)stop=std::min(stop,ng+1);
            next.clear();
            for(int f=0;f<length;f++)grow(f,t);
            if(t+1>=stop)break;
            int cap=std::min(int(next.size()),width*10);
            std::partial_sort(next.begin(),next.begin()+cap,next.end());
            seen.clear();
            int take=0;
            for(int i=0;i<cap&&take<width;i++) {
                const auto& h=next[i];
                if(!seen.insert(h.hash).second)continue;
                born[take++]=apply(h,t);
            }
            tally[3]+=take;
            std::copy_n(born.begin(),take,pool.begin());
            length=take;
        }
    }
};
}

extern "C" int generate256(int batch,int n,int limit,int width,int mode,const U* src,int* answer,U* counts) {
    if(batch<=0||batch>4096||n<2||n>MAX||limit<1||limit>DEPTH||width<1||width>WIDTH||
       !src||!answer||!counts)return -1;
    for(int j=0;j<batch;j++) {
        Target q;
        q.n=n;q.width=width;q.limit=limit;q.mode=mode;
        q.ans=answer;
        q.tally=counts;
        std::array<V,MAX+4> data{};
        for(int i=0;i<n+4;i++)
            for(int k=0;k<4;k++)data[i]|=V(src[4*i+k])<<(k*64);
        V mask=data[0]|data[1]|data[2]|data[3];
        if(mask.none())return -2;
        int rows=pop(mask);
        for(int i=0;i<rows;i++)if(!mask[i])return -2;
        for(int i=4;i<n+4;i++)if((data[i]&~mask).any())return -3;
        // Intersect responses on coincident primary rows before
        // entering the search. Random tests need not be canonical.
        std::array<int,1<<MAX> feasible;
        std::fill_n(feasible.begin(),1<<n,15);
        bool possible=true;
        for(int r=0;r<rows;r++){
            int u=0,t=0;
            for(int a=0;a<n;a++)u|=int(data[4+a][r])<<a;
            for(int a=0;a<4;a++)t|=int(data[a][r])<<a;
            feasible[u]&=t;
            if(!feasible[u])possible=false;
        }
        if(possible)q.run(data.data());
        else answer[0]=-1;
        src+=4*(n+4);
        answer+=4+3*DEPTH;
        counts+=5;
    }
    return 1;
}
