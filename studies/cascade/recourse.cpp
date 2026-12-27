// Shared-demand surrogate and exact interventions on hard circuits.
// No EDA result or external circuit is accessed by these routines.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

namespace {
struct Uses {
    // For each child i, groups of arcs from one parent j.
    int parent;
    std::vector<int> arc;
    double unused=1., before=1.;
    explicit Uses(int p): parent(p){}
};
inline bool valid(int n,int m,int k,int* cols,int* rows,int* dep){
    if(n<=0||m<=0||k<0||cols[0]!=0||cols[n]!=m||rows[0]!=0||rows[m]!=k) return false;
    for(int i=0;i<n;i++){
        if(cols[i]>=cols[i+1]||cols[i+1]>m)return false;
        for(int a=cols[i];a<cols[i+1];a++){
            if(rows[a]>rows[a+1]||rows[a+1]>k)return false;
            for(int t=rows[a];t<rows[a+1];t++)
                if(dep[t]<0||dep[t]>=i||(t>rows[a]&&dep[t]<=dep[t-1]))return false;
        }
    }
    return true;
}
struct Solver {
    const int n;
    int *cols,*rows,*dep,*cost,*time,*out;
    std::vector<int> use,level,chosen;
    int ticks=0;
    Solver(int n_,int *ptr,int *first,int *input,int *weight,int *delay,int *roots,int *decisions)
    :n(n_),cols(ptr),rows(first),dep(input),cost(weight),time(delay),out(roots),
     use(n_),level(n_),chosen(decisions,decisions+n_){}
    // True depth and summed charge of the selected productions. No
    // unreached alternative is counted even if its score was computed.
    std::pair<int,int> score(){
        ++ticks;
        int total=0,depth=0;
        std::copy(out,out+n,use.begin());
        for(int i=n-1;i>=0;i--)if(use[i]){
            int a=chosen[i];
            total+=cost[a];
            for(int e=rows[a];e<rows[a+1];e++)use[dep[e]]++;
        }
        for(int i=0;i<n;i++)if(use[i]){
            int a=chosen[i],d=0;
            for(int e=rows[a];e<rows[a+1];e++)d=std::max(d,level[dep[e]]);
            level[i]=d+time[a];
            if(out[i])depth=std::max(depth,level[i]);
        }
        return {total,depth};
    }
};
}

// Mean-field reachability. Choices at the same parent are mutually
// exclusive, including when many actions request a common child. Demand
// across parents is approximated as independent. It is exact on one-hot
// distributions. Output gradient is w.r.t. probabilities, not logits.
extern "C" int demand(int n,int m,int k,int* cols,int* rows,int* dep,int* out,
                      double* charge,double* p,double* reach,double* grad,double* total){
    if(!valid(n,m,k,cols,rows,dep))return 1;
    std::vector<std::vector<Uses>> use(n);
    std::vector<double> adj(n);
    std::fill(grad,grad+m,0.);
    for(int i=0;i<n;i++){
        double sum=0;
        for(int a=cols[i];a<cols[i+1];a++){
            if(!std::isfinite(p[a])||!std::isfinite(charge[a])||p[a]<0)return 2;
            sum+=p[a];
            for(int e=rows[a];e<rows[a+1];e++){
                auto &u=use[dep[e]];
                if(u.empty()||u.back().parent!=i)u.emplace_back(i);
                u.back().arc.push_back(a);
            }
        }
        if(std::abs(sum-1.)>1.e-4)return 3;
    }
    double obj=0;
    for(int i=n-1;i>=0;--i){
        double none=out[i]?0.:1.;
        for(auto &g:use[i]){
            double mass=0;
            for(int a:g.arc)mass+=p[a];
            g.before=none;
            g.unused=1.-mass*reach[g.parent];
            none*=g.unused;
        }
        reach[i]=1.-none;
        double local=0;
        for(int a=cols[i];a<cols[i+1];a++){
            local+=charge[a]*p[a];
            grad[a]=reach[i]*charge[a];
        }
        adj[i]=local;
        obj+=reach[i]*local;
    }
    for(int i=0;i<n;i++){
        if(out[i])continue;
        double after=1.;
        for(auto it=use[i].rbegin();it!=use[i].rend();++it){
            const double z=adj[i]*it->before*after;
            for(int a:it->arc){
                grad[a]+=z*reach[it->parent];
                adj[it->parent]+=z*p[a];
            }
            after*=it->unused;
        }
    }
    *total=obj;
    return 0;
}

// Run every single substitution and allow deterministic or randomized
// steepest descent. Output the full sequence, including intermediates.
// Never use the proxy as formal evidence.
extern "C" int explore(int n,int m,int k,int* cols,int* rows,int* dep,int* out,
                       int* cost,int* delay,int* state,int steps,int limit,int seed,
                       double price,int* info,int* trace,int* next){
    if(!valid(n,m,k,cols,rows,dep)||steps<0||limit<=0||price<0)return -1;
    Solver s(n,cols,rows,dep,cost,delay,out,state);
    for(int i=0;i<n;i++)if(state[i]<cols[i]||state[i]>=cols[i+1])return -2;
    std::mt19937 rng(seed);
    for(int t=0;t<=steps;t++){
        auto base=s.score();
        auto key=[&](std::pair<int,int> q){
            return std::make_tuple(q.first+price*q.second,q.second,q.first);
        };
        auto best=base;
        int winner=-1,node=-1;
        auto live=s.use;
        std::copy(s.chosen.begin(),s.chosen.end(),trace+t*n);
        std::vector<std::pair<int,int>> order;
        for(int i=0;i<n;i++)if(live[i])
            for(int a=cols[i];a<cols[i+1];a++)if(a!=s.chosen[i])order.emplace_back(i,a);
        if(seed)std::shuffle(order.begin(),order.end(),rng);
        int* values=next+t*2*m;
        std::fill(values,values+2*m,-1);
        for(int i=0;i<n;i++)if(live[i]){
            values[2*s.chosen[i]]=base.first;
            values[2*s.chosen[i]+1]=base.second;
        }
        for(auto [i,a]:order){
            if(s.ticks>=limit)break;
            int old=s.chosen[i];
            s.chosen[i]=a;
            auto now=s.score();
            values[2*a]=now.first;
            values[2*a+1]=now.second;
            if(key(now)<key(best)){best=now;winner=a;node=i;}
            s.chosen[i]=old;
        }
        info[t*5]=base.first;
        info[t*5+1]=base.second;
        info[t*5+2]=s.ticks;
        info[t*5+3]=node;
        info[t*5+4]=winner;
        if(t==steps||winner<0)return t+1;
        s.chosen[node]=winner;
    }
    return -3;
}

