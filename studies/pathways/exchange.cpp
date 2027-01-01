// Complete two-output join over signed literals, AND and XOR. Each row
// of the supplied relation can admit a different set of output tuples.
// A third gate may introduce a common divisor for the two new outputs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <utility>

namespace {
using U = std::uint64_t;
using Row = std::array<int,4>;
template<int L> using Bits = std::array<U,L>;
constexpr int shared = 20;
constexpr int no_aux = -3;
constexpr int groups = 4;
constexpr int maximum = 16384;

inline U mix(U x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}

// Reservoirs are separate for each construction and strict simultaneous
// repairs. Reservoir keys do not depend on enumeration order.
struct Bucket {
    using Key=std::pair<U, Row>;
    std::vector<Key> items;
    int seen=0;
    void offer(int cap, U seed, const Row& row) {
        ++seen;
        U hash=seed;
        for(int j=0;j<3;j++)hash=mix(hash+U(row[j]+5));
        Key k={hash,row};
        if(int(items.size())>=cap) {
            if(k>=items.front())return;
            std::pop_heap(items.begin(),items.end());
            items.back()=k;
        } else items.push_back(k);
        std::push_heap(items.begin(),items.end());
    }
};

template<int L> struct Search {
    using Word=Bits<L>;
    struct Literal { Word bits; int code; };
    Word rel[4],mask,old[2];
    std::vector<Literal> inputs;
    std::vector<Literal> left,right;
    Bucket beam[groups];
    int cap;
    U seed;
    bool legal(const Word& a,const Word& b) const {
        for(int i=0;i<L;i++) {
            U low=(rel[0][i]&~a[i])|(rel[1][i]&a[i]);
            U high=(rel[2][i]&~a[i])|(rel[3][i]&a[i]);
            if(((low&~b[i])|(high&b[i]))!=mask[i])return false;
        }
        return true;
    }
    void include(const Literal& cur) {
        bool x=true, y=true;
        for(int j=0;j<L;j++) {
            U v=cur.bits[j], a=rel[0][j], b=rel[1][j], c=rel[2][j], d=rel[3][j];
            x=x && ((((a|c)&~v)|((b|d)&v))==mask[j]);
            y=y && ((((a|b)&~v)|((c|d)&v))==mask[j]);
            if(!x&&!y)return;
        }
        if(x)left.push_back(cur);
        if(y)right.push_back(cur);
    }
    void both(Literal g) {
        include(g);
        for(int i=0;i<L;i++)g.bits[i]^=mask[i];
        g.code^=1;
        include(g);
    }
    Literal make(const Literal& x,const Literal& y,int k) const {
        Word z;
        for(int t=0;t<L;t++) {
            z[t]=k==4 ? x.bits[t]^y.bits[t] :
                (x.bits[t]^((k&1)?mask[t]:0)) & (y.bits[t]^((k&2)?mask[t]:0));
        }
        return {z,2048*(k+1)+32*x.code+y.code};
    }
    void join(int aux) {
        for(const auto& a:left) {
            Word want, care;
            for(int t=0;t<L;t++) {
                U lo=(rel[0][t]&~a.bits[t])|(rel[1][t]&a.bits[t]);
                U hi=(rel[2][t]&~a.bits[t])|(rel[3][t]&a.bits[t]);
                care[t]=hi^lo;
                want[t]=hi;
            }
            for(const auto& b:right) {
                int t=0;
                while(t<L && !((b.bits[t]^want[t])&care[t]))++t;
                if(t!=L)continue;
                bool x=!legal(a.bits,old[1]);
                bool y=!legal(old[0],b.bits);
                int flags=int(x)+2*int(y)+4*int(a.bits!=old[0])+8*int(b.bits!=old[1]);
                int group=2*(aux!=no_aux)+(x&&y);
                beam[group].offer(cap,seed,{aux,a.code,b.code,flags});
            }
        }
        left.clear();
        right.clear();
    }
    bool solve(const U* ptr, int n, const int* labels, int flavor) {
        auto read=[&](Word& v) {std::copy_n(ptr,L,v.data());ptr+=4;};
        read(mask);
        for(auto& v:rel)read(v);
        for(auto& v:old)read(v);
        if(!legal(old[0],old[1]))return false;
        for(int i=0;i<n;i++) {
            if(labels[i]<0||labels[i]>=shared||(i>0&&labels[i]<=labels[i-1]))return false;
            Word v;
            read(v);
            inputs.push_back({v,2*labels[i]});
        }
        std::vector<Literal> gates;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int k=0;k<5;k++)
            gates.push_back(make(inputs[i],inputs[j],k));
        if(flavor&1) {
            both({{},-2});
            for(auto x:inputs)both(x);
            for(auto x:gates)both(x);
            join(no_aux);
        }
        if(flavor&2)for(auto g:gates) {
            if(g.bits==mask||g.bits==Word{})continue;
            Literal aux{g.bits,shared*2};
            both(aux);
            for(const auto& x:inputs)
                for(int k=0;k<5;k++)both(make(x,aux,k));
            join(g.code);
        }
        return true;
    }
    int send(int* output, int* counts) {
        int total=0;
        for(int i=0;i<groups;i++) {
            auto& q=beam[i];
            counts[i]=q.seen;
            std::sort(q.items.begin(),q.items.end());
            for(auto& k:q.items) {
                std::copy_n(k.second.data(),4,output+4*total);
                ++total;
            }
        }
        return total;
    }
};

template<int L> int solve(int n,int flavor,int cap, U seed,const int* labels,
                          const U* input,int* output,int* counts) {
    Search<L> obj;
    obj.cap=cap;
    obj.seed=seed;
    if(!obj.solve(input,n,labels,flavor))return -2;
    return obj.send(output,counts);
}
}

extern "C" int exchange(int length,int n,int flavor,int cap,U seed,
                        const int* labels,const U* input,int* output,int* counts) {
    if(n<1||n>20||flavor<1||flavor>3||cap<1||cap>maximum)return -1;
    try {
        if(length==1)return solve<1>(n,flavor,cap,seed,labels,input,output,counts);
        if(length==2)return solve<2>(n,flavor,cap,seed,labels,input,output,counts);
        if(length==4)return solve<4>(n,flavor,cap,seed,labels,input,output,counts);
        return -3;
    } catch(...) {return -4;}
}

