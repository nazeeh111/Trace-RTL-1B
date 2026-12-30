// Independent technology mapper for signed programs. Enumerate cuts
// over 2..4 leaves and all input phases in the selected library. Compute
// a minimum sharing-aware cover for these matches by backward dynamic
// programming over signed wires. Each vertex can be realized once and
// have one shared inverter. Estimates never certify physical improvement.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using U=std::uint64_t;
constexpr int MAXN=20,MAXCUT=4;
constexpr U NEG=0xAAAAAAAAAAULL;
int pop(U x){return __builtin_popcountll(x);}
int top(U x){return 63-__builtin_clzll(x);}
U bit(int x){return U(1)<<x;}
void test(bool ok){if(!ok)throw std::runtime_error("cover");}

struct Pattern {int invert,price;};
using Library=std::unordered_map<unsigned,std::vector<Pattern>>;
unsigned key(int n,int table){return (n<<16)|table;}
struct Choice {U edges;int price,phase;};

struct Cover {
    const Library& library;
    int cap,inv,inputs=0,total=0,alternatives=0;
    struct Gate {int a,b,op,weight;};
    std::array<Gate,MAXN> gates{};
    std::array<std::vector<Choice>,MAXN> rules;
    std::unordered_map<U,int> memo;
    std::array<std::vector<U>,MAXN> cuts;

    Cover(const Library& l,int m,int i):library(l),cap(m),inv(i){}
    int wire(U a) const {
        int c=0;
        for(U n=a&NEG;n;n&=n-1)c+=inv*gates[__builtin_ctzll(n)/2].weight;
        return c;
    }
    void match(int y,U set){
        int d=pop(set);
        test(d>0&&d<=cap);
        // Truth tables over independent cut leaves, no assumptions
        // about their values in the parent circuit.
        const int mask=(1<<(1<<d))-1;
        constexpr int literals[4]={0xaaaa,0xcccc,0xf0f0,0xff00};
        int function[MAXN],leaves[4]{},j=0;
        std::fill_n(function,y+1,-1);
        for(U x=set;x;x&=x-1) {
            int r=__builtin_ctzll(x);
            leaves[j]=r;
            function[r]=literals[j++]&mask;
        }
        for(int v=inputs;v<=y;v++){
            if(function[v]!=-1)continue;
            auto g=gates[v];
            int a=function[g.a],b=function[g.b];
            if(a<0||b<0)continue;
            function[v]=g.op==4?a^b:((g.op&1?mask^a:a)&(g.op&2?mask^b:b));
        }
        int tt=function[y];
        test(tt>=0&&tt<=mask);
        for(int phase=0;phase<2;phase++){
            auto it=library.find(key(d,phase?mask^tt:tt));
            if(it==library.end())continue;
            for(auto pattern:it->second){
                U demand=0;
                for(int l=0;l<d;l++)
                    demand|=bit(2*leaves[l]+((pattern.invert>>l)&1));
                rules[y].push_back({demand,pattern.price*gates[y].weight,phase});
            }
        }
    }
    void cut(int y,int a,int b) {
        // Every nontrivial feasible cut is the union of cuts of both
        // children. Enumerate these bottom-up even on reconvergence.
        auto& v=cuts[y];
        v.clear();
        for(U l:cuts[a])for(U r:cuts[b]){
            U set=l|r;
            if(pop(set)>cap||std::find(v.begin(),v.end(),set)!=v.end())continue;
            v.push_back(set);
            match(y,set);
        }
        v.push_back(bit(y));
    }
    int best(U live){
        if(!(live>>(2*inputs)))return wire(live);
        auto f=memo.find(live);
        if(f!=memo.end())return f->second;
        test(memo.size()<1000000);
        int v=top(live)/2;
        U residual=live&~(U(3)<<(2*v));
        int answer=std::numeric_limits<int>::max();
        for(auto q:rules[v]){
            int extra=(live&bit(2*v+1-q.phase))?inv*gates[v].weight:0;
            answer=std::min(answer,q.price+extra+best(residual|q.edges));
        }
        test(answer>=0&&answer<100000);
        memo.emplace(live,answer);
        return answer;
    }
    void run(const int *p,int copies,int *out){
        inputs=p[0];total=inputs+p[1];alternatives=0;
        test(inputs>=2&&inputs<=10&&p[1]>=0&&p[1]<=10&&total<=MAXN);
        memo.clear();
        for(int i=0;i<inputs;i++){gates[i]={-1,-1,-1,i<2?copies:1};cuts[i]={bit(i)};}
        for(int i=inputs;i<total;i++){
            const int *q=p+4+3*(i-inputs);
            test(0<=q[0]&&q[0]<q[1]&&q[1]<i&&0<=q[2]&&q[2]<=4);
            gates[i]={q[0],q[1],q[2],std::max(gates[q[0]].weight,gates[q[1]].weight)};
            rules[i].clear();
            cut(i,q[0],q[1]);
            test(!rules[i].empty());
            alternatives+=int(rules[i].size());
        }
        U live=0;
        for(int i=2;i<4;i++){
            test(-2<=p[i]&&p[i]<2*total);
            if(p[i]>=0)live|=bit(p[i]);
        }
        *out=best(live);
        out[1]=int(memo.size());
        out[2]=alternatives;
    }
};
}

extern "C" int cover4(int n,int cap,int copies,int inv,int k,const int *lib,
                      const int *src,int *out) {
    if(n<1||n>262144||cap<2||cap>MAXCUT||copies<1||copies>64||inv<1||inv>100||
            k<1||k>16384||!lib||!src||!out)return -1;
    try{
        Library table;
        for(int i=0;i<k;i++,lib+=4){
            test(lib[0]>=2&&lib[0]<=MAXCUT&&lib[1]>=0&&lib[1]<(1<<(1<<lib[0]))&&
                 lib[2]>=0&&lib[2]<(1<<lib[0])&&lib[3]>0&&lib[3]<=100);
            table[key(lib[0],lib[1])].push_back({lib[2],lib[3]});
        }
        Cover c(table,cap,inv);
        for(int j=0;j<n;j++)c.run(src+34*j,copies,out+3*j);
        return 1;
    }catch(...){return -2;}
}

