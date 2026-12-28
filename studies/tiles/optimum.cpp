// Exact minimum sum of four programmable tree costs on a fixed geometry.
// A live bit is one (phase, hidden function) witness for a whole mode.
// A catalogue mask covers a mode if at least one witness in that mode
// can emit a response supported by that mask. Covers on different roles
// have to share witnesses. Branching therefore intersects live sets.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <climits>

namespace {
using M=uint16_t;
using W=uint64_t;
using I=std::array<int,4>;
using Response=std::array<W,16>;
constexpr int Max=64;
struct State {
    std::array<W,Max> live{};
};
struct Search {
    int n,b;
    const M* bank;
    const int* price;
    const M* table;
    int best,budget;
    long long calls=0,checks=0;
    I solution;
    State final;
    bool complete=true;
    std::vector<Response> via;
    std::vector<State> caps;
    std::array<std::vector<int>,4> slots;

    bool prepare(State& start) {
        via.resize(n*4);
        for(int i=0;i<n;i++) {
            start.live[i]=0;
            for(int h=0;h<64;h++) {
                auto f=table+(i*64+h)*3;
                if(!(f[0]&&f[1]&&f[2])) continue;
                W w=W(1)<<h;
                start.live[i]|=w;
                via[4*i][h&15]|=w;
                for(int k=1;k<4;++k) {
                    for(M x=f[k-1];x;x&=x-1)
                       via[4*i+k][__builtin_ctz(x)]|=w;
                }
            }
            if(!start.live[i])return false;
        }
        // Retain masks that cover every mode individually. For each
        // retained mask, precompute the survivors for all modes.
        caps.reserve(4*b);
        for(int k=0;k<4;++k) {
            for(int a=0;a<b&&price[a]<best;a++) {
                State q;
                int i=0;
                for(;i<n;++i) {
                    W live=0;
                    const auto& rel=via[4*i+k];
                    for(M x=bank[a];x;x&=x-1)live|=rel[__builtin_ctz(x)];
                    q.live[i]=live;
                    if(!live)break;
                }
                if(i<n)continue;
                caps.push_back(q);
                slots[k].push_back(a);
            }
        }
        return true;
    }
    bool ok(const State& s,const State& mask) {
        ++checks;
        for(int i=0;i<n;i++)if(!(s.live[i]&mask.live[i]))return false;
        return true;
    }
    bool update(const State& s,const State& mask,State& t) {
        ++checks;
        for(int i=0;i<n;i++) {
            t.live[i]=s.live[i]&mask.live[i];
            if(!t.live[i])return false;
        }
        return true;
    }
    void walk(const State& s,int open,int cost,I path) {
        if(!open) {
            best=cost;
            solution=path;
            final=s;
            return;
        }
        if(budget>0&&calls>=budget) {complete=false;return;}
        calls++;
        I begin={},base={},floor={};
        int at=0,bound=cost;
        for(int k=0;k<4;k++) {
            base[k]=at;
            const auto& legal=slots[k];
            int cnt=legal.size();
            at+=cnt;
            if(!((open>>k)&1))continue;
            int i=0;
            for(;i<cnt&&bound+price[legal[i]]<best;i++)
                if(ok(s,caps[base[k]+i]))break;
            if(i==cnt||bound+price[legal[i]]>=best)return;
            begin[k]=i;
            floor[k]=price[legal[i]];
            bound+=floor[k];
        }
        // With one column left, its first feasible choice is optimal.
        if(!(open&(open-1))) {
            int k=__builtin_ctz(open);
            State t;
            update(s,caps[base[k]+begin[k]],t);
            path[k]=slots[k][begin[k]];
            walk(t,0,bound,path);
            return;
        }
        int pivot=-1,shortest=INT_MAX;
        for(int k=0;k<4;k++)if((open>>k)&1) {
            int span=0;
            const auto& legal=slots[k];
            for(int i=begin[k];i<int(legal.size()) && span<shortest;i++) {
                if(bound-floor[k]+price[legal[i]]>=best)break;
                if(ok(s,caps[base[k]+i]))span++;
            }
            if(!span)return;
            if(span<shortest){pivot=k;shortest=span;}
        }
        int k=pivot;
        const auto& legal=slots[k];
        std::vector<State> frontier;
        for(int i=begin[k];i<int(legal.size())&&complete;i++) {
            int p=price[legal[i]];
            if(bound-floor[k]+p>=best)break;
            State next;
            if(!update(s,caps[base[k]+i],next))continue;
            // An earlier mask of no greater cost can emulate this
            // continuation if it admits a superset of every live set.
            bool dominated=false;
            for(const auto& prev:frontier) {
                int j=0;
                for(;j<n;j++)if(next.live[j]&~prev.live[j])break;
                if(j==n){dominated=true;break;}
            }
            if(dominated)continue;
            frontier.push_back(next);
            path[k]=legal[i];
            walk(next,open^(1<<k),cost+p,path);
        }
    }
};
}

// The caller supplies a strict upper cutoff. No update means that no
// cheaper representation exists only when 'complete' is also true.
extern "C" int minimum(int n,int b,int cutoff,int cap,const M* domains,
       const M* bank,const int* price,int* out,W* live,long long* stats) {
    if(n<1||n>Max||b<1||b>65536||cap<0||cutoff<1)return -1;
    for(int i=0;i<b;i++)if(!bank[i]||price[i]<0||(i&&price[i]<price[i-1]))return -2;
    Search e{};
    e.n=n;e.b=b;e.price=price;e.table=domains;e.bank=bank;e.best=cutoff;e.budget=cap;
    State s{};
    if(!e.prepare(s))return -3;
    e.walk(s,15,0,I{});
    stats[0]=e.calls;stats[1]=e.checks;stats[2]=e.complete;
    if(e.best<cutoff) {
        std::copy(e.solution.begin(),e.solution.end(),out);
        std::copy_n(e.final.live.data(),n,live);
    }
    return e.best;
}
