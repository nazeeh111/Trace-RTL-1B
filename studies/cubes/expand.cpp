// Incompletely specified codes on a finite relation. Each abstract row
// has a set of Boolean realizations, represented by a cube of constraints
// on the current wires. Bit r of {zero,one} is set only when ALL values
// satisfying that cube imply that literal value. This gives a conservative
// check including *every* independently chosen value of each free wire.
#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include <cmath>

namespace {
using W=uint64_t;
using Gate=std::array<int,4>;
int count(W x){return __builtin_popcountll(x);}

struct Cube {
    W lo,hi;
    Cube neg()const{return {hi,lo};}
    bool covers(Cube t)const{return !(t.lo&~lo)&&!(t.hi&~hi);}
    bool operator==(const Cube& b)const{return lo==b.lo&&hi==b.hi;}
    W live()const{return lo|hi;}
    Cube take(W set)const{return {lo&set,hi&set};}
};
struct Hash{
    size_t operator()(const Gate& g)const{
        uint64_t h=0;
        for(int v:g)h=(h<<19)|uint64_t(v);
        return h;
    }
};

struct Solver {
    int inputs;
    W all;
    int effort;
    int work=0;
    std::vector<Gate> dag;
    std::vector<Cube> known;
    std::vector<int> depth,seen;
    std::unordered_map<Gate,int,Hash> used;
    static constexpr int width[4]={0,3,6,7};
    static constexpr int delay[4]={0,1,2,2};
    int token=0;
    Solver(int n,int rows,const W* x,int limit):
        inputs(n),all(rows==64?~W(0):(W(1)<<rows)-1),effort(limit){
        append({all,0},{0,0,0,0});
        for(int i=0;i<n;i++){
            Cube c={x[2*i],x[2*i+1]};
            check(c);
            append(c,{0,0,0,0});
        }
        for(int r=0;r<rows;r++){
            W others=all;
            W row=W(1)<<r;
            for(int i=1;i<=n;i++){
                Cube d=known[i];
                if(d.lo&row)others&=~d.hi;
                if(d.hi&row)others&=~d.lo;
            }
            if(others!=row)throw std::invalid_argument("overlapping input words");
        }
    }
    void check(Cube c)const{
        if((c.lo&c.hi)||(c.live()&~all))throw std::invalid_argument("invalid literal");
    }
    Cube col(int x)const{return x&1?known[x>>1].neg():known[x>>1];}
    int append(Cube c,Gate op){
        if(dag.size()>=131072)throw std::length_error("construction cap");
        int k=int(dag.size())*2;
        dag.push_back(op);
        known.push_back(c);
        int d=0;
        if(op[0])for(int i=1;i<4;i++)d=std::max(d,depth[op[i]>>1]);
        depth.push_back(d+delay[op[0]]);
        seen.push_back(0);
        return k;
    }
    int add(Cube c,Gate op){
        // Hash by structure only. Adding an unrelated output to the
        // price table must not change an existing output's implementation.
        if(op[0]<3&&op[1]>op[2])std::swap(op[1],op[2]);
        auto it=used.find(op);
        if(it!=used.end())return it->second;
        int k=append(c,op);
        used.emplace(op,k);
        return k;
    }
    int both(int a,int b){
        if(a==b)return a;
        if((a^1)==b)return 0;
        Cube l=col(a),r=col(b);
        return add({l.lo|r.lo,l.hi&r.hi},{1,a,b,0});
    }
    int xor2(int a,int b){
        if((a>>1)==(b>>1))return (a^b)&1;
        Cube l=col(a),r=col(b);
        return add({(l.lo&r.lo)|(l.hi&r.hi),(l.lo&r.hi)|(l.hi&r.lo)},{2,a,b,0});
    }
    int select(int s,int a,int b){
        if(a==b)return a;
        if((a^1)==b)return xor2(s,a);
        if(a==0)return both(s,b);
        if(a==1)return both(s,b^1)^1;
        if(b==0)return both(s^1,a);
        if(b==1)return both(s^1,a^1)^1;
        Cube p=col(s),l=col(a),r=col(b);
        return add({(p.lo&l.lo)|(p.hi&r.lo)|(l.lo&r.lo),
                    (p.lo&l.hi)|(p.hi&r.hi)|(l.hi&r.hi)},{3,s,a,b});
    }
    int visit(int lit){
        int j=lit>>1;
        if(j<=inputs||seen[j]==token)return 0;
        seen[j]=token;
        const auto& g=dag[j];
        int v=width[g[0]];
        for(int i=1;i<=3;i++)v+=visit(g[i]);
        return v;
    }
    int leaf(Cube t)const{
        if(!t.hi)return 0;
        if(!t.lo)return 1;
        for(int i=1;i<=inputs;i++){
            if(known[i].covers(t))return 2*i;
            if(known[i].neg().covers(t))return 2*i+1;
        }
        return -1;
    }
    int solve(Cube t,int budget){
        if(++work>500000)throw std::length_error("solve cap");
        int v=leaf(t);
        if(v>=0)return v;
        const auto cost=[](Cube x,int z){
            return z>=0?0:count(x.live())+2*std::min(count(x.lo),count(x.hi))+2;
        };
        std::array<std::tuple<int,int,int>,32> order;
        int n=0;
        int single=-1,best=1000000;
        W care=t.live();
        for(int i=1;i<=inputs;i++){
            Cube p=known[i];
            if(!(p.lo&care)||!(p.hi&care))continue;
            // An input '-' is admitted on BOTH sides of this split.
            Cube x=t.take(~p.hi),y=t.take(~p.lo);
            int a=leaf(x),b=leaf(y);
            if(a>=0&&b>=0){
                int q=select(2*i,a,b);
                ++token;
                int c=visit(q);
                if(c<best){single=q;best=c;}
            }
            int l=count(x.live()),r=count(y.live());
            int c=cost(x,a)+cost(y,b)+
                ((a==0||a==1||b==0||b==1)?3:7)+2*(l+r-count(care));
            order[n++]={c,std::abs(l-r),i};
        }
        if(!n)throw std::invalid_argument("inseparable rows");
        if(single>=0)return single;
        int tries=budget?std::min(n,budget+1):1;
        std::partial_sort(order.begin(),order.begin()+tries,order.begin()+n);
        auto optimum=std::make_tuple(10000000,10000000,10000000,-1);
        for(int h=0;h<tries;h++){
            int i=std::get<2>(order[h]);
            Cube p=known[i];
            int next=h==0&&budget>1?budget/2:0;
            int a=solve(t.take(~p.hi),next);
            int b=solve(t.take(~p.lo),next);
            int q=select(2*i,a,b);
            ++token;
            int c=visit(q);
            optimum=std::min(optimum,std::make_tuple(c,depth[q>>1],h,q));
        }
        int out=std::get<3>(optimum);
        if(out<0||!col(out).covers(t))throw std::invalid_argument("unproved cube");
        return out;
    }
};
}

extern "C" int expand(int n,int rows,const W* xs,int targets,const W* ys,
                      int groups,int members,const int* offset,const int* ids,
                      int* areas,int* heights,int level,int cap,int* graph,int* roots){
    if(n<1||n>32||rows<1||rows>64||targets<1||targets>8192||
        groups<1||members<0||offset[0]!=0||offset[groups]!=members||
        level<0||level>8||cap<0||groups>500000)return -1;
    try {
        Solver s(n,rows,xs,level);
        for(int i=0;i<targets;i++){
            Cube t={ys[2*i],ys[2*i+1]};
            s.check(t);
            int q=s.solve(t,s.effort);
            if(!s.col(q).covers(t))return -2;
            roots[i]=q;
        }
        for(int k=0;k<groups;k++){
            if(offset[k+1]<offset[k]||offset[k+1]>members)return -3;
            ++s.token;
            int cost=0,high=0;
            for(int j=offset[k];j<offset[k+1];j++){
                int idx=ids[j];
                if(idx<0||idx>=targets)return -4;
                int q=roots[idx];
                cost+=s.visit(q);
                high=std::max(high,s.depth[q>>1]);
            }
            areas[k]=cost;
            heights[k]=high;
        }
        if(cap){
            if(int(s.dag.size())>cap)return -5;
            for(size_t i=0;i<s.dag.size();i++)
                std::copy_n(s.dag[i].begin(),4,graph+4*i);
        }
        return int(s.dag.size());
    }catch(const std::length_error&){return -6;}
     catch(...){return -7;}
}
