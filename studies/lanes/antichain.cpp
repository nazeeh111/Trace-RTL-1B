// Minimize a sum of response-library costs without enumerating mode signs.
// Each entry encodes a Cartesian product of permitted orientations.
// A cheaper entry containing that entire cube dominates it at every use.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>
using Word = uint32_t;

struct Cube {
    Word zero, one;
    int cost, depth, left, right, lx, rx, witness;
};

static bool better(const Cube& x, const Cube& y) {
    return x.cost < y.cost || (x.cost == y.cost && x.depth <= y.depth);
}

static bool covers(const Cube& x, const Cube& y) {
    return (y.zero & ~x.zero) == 0 && (y.one & ~x.one) == 0;
}

static void keep(std::vector<Cube>& dst, Cube c) {
    for (const Cube& other : dst) if (better(other,c) && covers(other,c)) return;
    dst.erase(std::remove_if(dst.begin(),dst.end(),
                             [=](const Cube& a){return better(c,a) && covers(c,a);}),dst.end());
    dst.emplace_back(c);
}

static int neg(int t,int x,int y) {
    if (x) t = ((t&5)<<1) | ((t&10)>>1);
    if (y) t = ((t&3)<<2) | ((t&12)>>2);
    return t;
}

extern "C" int chart(int modes, int root, int joins, int count,
              const Word* active, const Word* boundary, const int8_t* tables,
              const uint16_t* sets, const uint8_t* prices, int* output,
              uint64_t* report, int limit) {
    if (modes < 1 || modes > 32 || root < 1 || root >= 64 || count < 1) return -1;
    const Word all = (~Word(0)) >> (32-modes);
    std::array<std::vector<Cube>,64> dp;
    for (int i = 1; i < root; i <<= 1) dp[i].push_back(Cube{all,0,0,0,0,0,0,0,0});
    int visits = 0, pairs = 0;
    for (int b = 0; b < joins; ++b) {
        int l = boundary[2*b], r = boundary[2*b+1], u = l|r;
        if (l < 1 || r < 1 || (l&r) || u > root) return -2;
        const Word mask = active[u], flips = u == root ? 0u : mask & (mask-1);
        Word match[16]={};
        const int8_t* truth = tables + b*modes;
        Word ignore = 0;
        for (int j=0;j<modes;++j) {
            int t = truth[j];
            if (t < 0) ignore |= Word(1)<<j;
            else if (t < 16) match[t] |= Word(1)<<j;
            else return -3;
        }
        for (int a = 0; a < int(dp[l].size()); ++a)
        for (int d = 0; d < int(dp[r].size()); ++d) {
            ++pairs;
            const Cube& x=dp[l][a];
            const Cube& y=dp[r][d];
            Word can[16]={};
            for (int t=0;t<16;++t) if (match[t]) {
                can[t] |= match[t]&x.zero&y.zero;
                can[neg(t,1,0)] |= match[t]&x.one&y.zero;
                can[neg(t,0,1)] |= match[t]&x.zero&y.one;
                can[neg(t,1,1)] |= match[t]&x.one&y.one;
            }
            int depth = 1+std::max(x.depth,y.depth);
            for (int i=0;i<count;++i) {
                int cost = x.cost+y.cost+prices[i];
                if (u==root && !dp[u].empty() && dp[u][0].cost < cost) break;
                if (++visits > limit) return -5;
                Word z=ignore, o=ignore;
                for (int s=sets[i]; s; s&=s-1) {
                    int t=__builtin_ctz(unsigned(s));
                    z |= can[t];
                    o |= can[15-t];
                }
                o &= flips;
                if ((z|o)!=all) continue;
                keep(dp[u],Cube{z,o,cost,depth,l,r,a,d,sets[i]});
                if (u==root) break;
            }
        }
    }
    if (dp[root].size()!=1) return -4;
    int saved=0;
    for (const auto& choices : dp) saved+=int(choices.size());
    report[0]=visits;
    report[1]=pairs;
    report[2]=saved;
    report[3]=dp[root][0].cost;
    report[4]=dp[root][0].depth;
    // Each mode can be reconstructed independently within the chosen cube.
    struct Request { int u,k; Word sign; };
    std::vector<Request> stack{{root,0,0}};
    int rows=0;
    while (!stack.empty()) {
        Request node=stack.back();stack.pop_back();
        int u = node.u;
        if ((u&(u-1))==0) continue;
        const Cube& c=dp[u][node.k];
        if ((node.sign&~c.one)||((all^node.sign)&~c.zero)) return -6;
        int b=0;
        for (;b<joins;++b) if (boundary[2*b]==Word(c.left)&&boundary[2*b+1]==Word(c.right)) break;
        if (b==joins) return -7;
        const Cube& x=dp[c.left][c.lx];
        const Cube& y=dp[c.right][c.rx];
        Word sx=0,sy=0;
        for (int j=0;j<modes;++j) {
            const Word bit=Word(1)<<j;
            int t=tables[b*modes+j];
            int k=0;
            for (;k<4;++k) {
                if (!((k&1?x.one:x.zero)&bit) || !((k&2?y.one:y.zero)&bit)) continue;
                if (t>=0) {
                    int z=neg(t,k&1,k&2);
                    if (node.sign&bit) z=15-z;
                    if ((c.witness & (1<<z))==0) continue;
                }
                if (k&1) sx |= bit;
                if (k&2) sy |= bit;
                break;
            }
            if (k==4) return -8;
        }
        int* w=output+rows*6;
        w[0]=u;w[1]=int(node.sign);w[2]=c.left;w[3]=c.right;w[4]=int(sx);w[5]=int(sy);
        ++rows;
        stack.push_back(Request{c.right,c.rx,sy});
        stack.push_back(Request{c.left,c.lx,sx});
    }
    return rows;
}
