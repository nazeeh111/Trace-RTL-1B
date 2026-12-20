// Maximal contraction grammar. A state is a sorted multiset of
// incidence columns. No output or literal identifier enters the cost.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <exception>
namespace {
using Col=std::uint32_t;
using State=std::vector<Col>;
int pop(Col x){return __builtin_popcount(x);}
struct Hash {
    std::size_t operator()(const State& s)const noexcept {
        std::size_t k=0;
        for(Col x:s)k=k*1000003ULL+x+1;
        return k;
    }
};
struct Budget {};
struct Compute {
    std::unordered_map<State,int,Hash> value;
    int bound;
    int branch(const State& v,int i,int j,Col p){
        State u;
        u.reserve(v.size()+1);
        for(int k=0;k<(int)v.size();k++)
            if(k!=i&&k!=j)u.push_back(v[k]);
        for(Col c:{p,p^v[i],p^v[j]})if(pop(c)>=2)u.push_back(c);
        std::sort(u.begin(),u.end());
        return pop(p)-1+solve(u);
    }
    int solve(const State& v){
        auto found=value.find(v);
        if(found!=value.end())return found->second;
        if((int)value.size()>=bound)throw Budget{};
        // Strictly decreasing mass precludes cycles.
        auto k=value.emplace(v,0);
        int* result=&k.first->second;
        int n=v.size();
        for(int i=0;i<n;i++){
            if(i&&v[i-1]==v[i])continue;
            for(int j=i+1;j<n;j++){
                if(j>i+1&&v[j-1]==v[j])continue;
                Col p=v[i]&v[j];
                if(pop(p)>1)*result=std::max(*result,branch(v,i,j,p));
            }
        }
        return *result;
    }
};
}
extern "C" int factor(int n,const std::uint32_t* data,int budget,
                       int length,int* out,int* count) {
    if(n<1||n>48||budget<1||budget>1000000||length<n*(n-1)/2)return -1;
    try{
        Compute solver;
        solver.bound=budget;
        State state(data,data+n);
        if(!std::is_sorted(state.begin(),state.end()))return -1;
        int pos=0;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            Col p=state[i]&state[j];
            if(pop(p)>=2)out[pos++]=solver.branch(state,i,j,p);
        }
        *count=solver.value.size();
        return pos;
    }catch(const Budget&){return -2;}catch(...){return -3;}
}
