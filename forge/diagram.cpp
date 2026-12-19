// Reduced ordered BDDs with complemented edges and a bounded apply cache.
// The unique table resolves collisions by comparing all three fields.
// The apply cache may evict entries. A collision can never create a hit.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <stdexcept>
using U = uint32_t;
using W = uint64_t;
namespace {
constexpr U NO = ~U(0);
struct Node { U v,l,r; };
struct Memo { U a,b,answer; };
U hash(W x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return U(x ^ (x >> 31));
}
struct Solver {
    U n,limit;
    W steps=0;
    std::vector<Node> nodes;
    std::vector<Memo> memo;
    std::vector<U> unique;
    Solver(U k,U m):n(k),limit(m),nodes({{k,0,0}}) {
        if (k<1 || k>400 || m<=k || m>(1u<<23)) throw 1;
        U p=1;
        while(p<2*m)p*=2;
        unique.resize(p);
        memo.resize(std::min(p,1u<<22));
        nodes.reserve(m);
    }
    U mk(U v,U l,U r) {
        if (l==r) return l;
        U inv=l&1;
        l^=inv; r^=inv;
        if (v>=std::min(nodes.at(l>>1).v,nodes.at(r>>1).v)) throw 2;
        U mask=U(unique.size()-1);
        U i=hash((W(v)<<52)|(W(l)<<26)|r)&mask;
        while(U id=unique[i]) {
            auto old=nodes[id];
            if(old.v==v && old.l==l && old.r==r) return id*2+inv;
            i=(i+1)&mask;
        }
        if(nodes.size()>=limit)throw 3;
        unique[i]=U(nodes.size());
        nodes.push_back({v,l,r});
        return unique[i]*2+inv;
    }
    U apply(U a,U b) {
        if(a>b)std::swap(a,b);
        if(!a || (a^b)==1)return 0;
        if(a==1 || a==b)return b;
        if(++steps>W(limit)*36)throw 4;
        auto& e=memo[hash((W(a)<<32)|b)&(memo.size()-1)];
        if(e.a==a && e.b==b)return e.answer;
        auto x=nodes.at(a>>1), y=nodes.at(b>>1);
        U k=std::min(x.v,y.v);
        U low=apply(x.v==k ? x.l^(a&1):a, y.v==k ? y.l^(b&1):b);
        U high=apply(x.v==k ? x.r^(a&1):a, y.v==k ? y.r^(b&1):b);
        U res=mk(k,low,high);
        e={a,b,res};
        return res;
    }
    void witness(U x,U y,U* out) const {
        std::fill(out,out+n,0u);
        while(std::max(x,y)>1) {
            auto a=nodes.at(x>>1), b=nodes.at(y>>1);
            U v=std::min(a.v,b.v);
            U l=a.v==v ? a.l^(x&1):x, r=b.v==v ? b.l^(y&1):y;
            if(l!=r) {x=l;y=r;}
            else {
                out[v]=1;
                if(a.v==v)x=a.r^(x&1);
                if(b.v==v)y=b.r^(y&1);
            }
        }
        if(x==y)throw 5;
    }
};
}
// Per network the stream stores gate count, input permutation, AND pairs,
// and output literals in the reference order. Length is in 32-bit words.
extern "C" int prove(U n,U m,U num,U bound,const U* data,U size,U* roots,U* stats,U* cex) {
    try {
        if (m<1 || m>8192 || num<2 || num>32)throw 1;
        Solver s(n,bound);
        U pos=0;
        auto next=[&]() {if(pos>=size)throw 1;return data[pos++];};
        for (U i=0;i<num;i++) {
            U a=next();
            if (a>500000)throw 1;
            std::vector<U> vals{0},seen(n,0);
            for(U j=0;j<n;j++) {
                U v=next();
                if(v>=n || seen[v]++)throw 1;
                vals.push_back(s.mk(v,0,1));
            }
            auto read=[&]() {U v=next();return vals.at(v>>1)^(v&1);};
            for(U j=0;j<a;j++) {
                U l=read(),r=read();
                vals.push_back(s.apply(l,r));
            }
            stats[i*2]=U(s.nodes.size());
            stats[i*2+1]=U(s.steps);
            for(U j=0;j<m;j++) {
                U val=read();
                if(!i)roots[j]=val;
                else if(roots[j]!=val) {
                    s.witness(roots[j],val,cex);
                    return int(i*m+j);
                }
            }
        }
        return pos==size ? 0 : -1;
    }
    catch(int e) {return -e;}
    catch(...) {return -6;}
}
