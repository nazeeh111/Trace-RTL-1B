// One recipe for each unsigned signal. Maintain the exact cost of all
// reachable instances, including a shared inverter if either phase needs it.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;
void need(bool ok){ if(!ok) throw std::invalid_argument("bad graph"); }
struct Edge {
    int phase,price,n;
    int pin[6];
};
static_assert(sizeof(Edge)==9*sizeof(int));
struct Cover {
    int n, inv;
    const int *start;
    const Edge *edges;
    int *plan;
    vector<int> refs;
    int active(int i) const {return refs[2*i]+refs[2*i+1];}
    int extra(int i,const Edge &e) const {return refs[2*i+1-e.phase]?inv:0;}
    int add(int v) {
        if(v<2 || ++refs[v]>1)return 0;
        int i=v/2;
        const auto &e=edges[plan[i]];
        int gain=((v&1)!=e.phase)?inv:0;
        if(refs[v^1])return gain;
        for(int j=0;j<e.n;++j) gain+=add(e.pin[j]);
        return gain+e.price;
    }
    int drop(int v) {
        if(v<2)return 0;
        need(refs[v]>0);
        if(--refs[v])return 0;
        int i=v>>1;
        const auto &e=edges[plan[i]];
        int gain=((v&1)!=e.phase)?inv:0;
        if(refs[v^1])return gain;
        for(int j=e.n-1;j>=0;--j)gain+=drop(e.pin[j]);
        return gain+e.price;
    }
    int attach(int k){
        auto &e=edges[k];int total=e.price;
        for(int j=0;j<e.n;++j)total+=add(e.pin[j]);
        return total;
    }
    int detach(int k){
        auto &e=edges[k];int total=e.price;
        for(int j=e.n-1;j>=0;--j)total+=drop(e.pin[j]);
        return total;
    }
    void sweep(int sign,const float* preference,int* costs) {
        for(int index=1;index<n;++index){
            int i=sign<0?n-index:index;
            int old=plan[i],best=old;
            bool live=active(i);
            int paid=live?detach(old)+extra(i,edges[old]):0;
            float minimum=std::numeric_limits<float>::infinity();
            for(int k=start[i];k<start[i+1];++k){
                int gross=attach(k);
                int delta=gross+extra(i,edges[k])-paid;
                need(detach(k)==gross);
                if(k==old && live)need(!delta);
                costs[k]=delta;
                float value=delta+preference[k];
                if(value<minimum || (value==minimum && k==old)){
                    best=k;minimum=value;
                }
            }
            if(sign!=0)plan[i]=best;
            if(live)attach(plan[i]);
        }
    }
    void flow(const float* prefs,double power,int *costs){
        // Estimate the price a new consumer pays for each polarity.
        // Active references use the incumbent realized fanout.
        vector<double> price(2*n);
        vector<int> parents(2*n);
        for(int i=1;i<n;++i){
            const auto &e=edges[plan[i]];
            for(int j=0;j<e.n;++j)++parents[e.pin[j]];
        }
        for(int i=1;i<n;++i){
            double low[2]={1.e20,1.e20};
            int choice[2]={-1,-1};
            double winning=1.e20;
            int pick=-1;
            for(int k=start[i];k<start[i+1];++k){
                auto &e=edges[k];
                double raw=e.price;
                for(int j=0;j<e.n;++j) raw+=price[e.pin[j]];
                const double base=std::max(.01,raw+prefs[k]);
                for(int p=0;p<2;++p){
                    double score=base+(p==e.phase?0:inv);
                    if(score<low[p]){low[p]=score;choice[p]=k;}
                }
                double total=base+extra(i,e);
                costs[k]=int(std::min(1.e8,raw)*10+.5);
                if(total<winning){winning=total;pick=k;}
            }
            if(!active(i) && parents[2*i]!=parents[2*i+1])
                pick=choice[parents[2*i]<parents[2*i+1]];
            plan[i]=pick;
            for(int p=0;p<2;++p){
                const double degree=std::max(1,active(i));
                price[2*i+p]=low[p]/std::pow(degree,power);
            }
        }
    }
};
}

extern "C" int refine(int n,int m,const int *start,const int *array,int inv,int nr,
                       const int *out,int *plan,int command,const float *pref,
                       double power,int *delta,int *refs) {
    try {
        need(n>=2 && n<=200000 && m>0 && nr>0 && inv>0);
        auto *edges=reinterpret_cast<const Edge*>(array);
        need(start[0]==0 && start[1]==0 && start[n]==m);
        Cover c{n,inv,start,edges,plan,vector<int>(2*n,0)};
        for(int i=1;i<n;++i){
            need(start[i]<=plan[i] && plan[i]<start[i+1] && start[i+1]<=m);
            for(int k=start[i];k<start[i+1];++k){
                auto &e=edges[k];
                need(e.n>=0 && e.n<=6 && e.price>=0 && e.price<=1000 && (e.phase==0||e.phase==1));
                need(std::isfinite(pref[k]));
                for(int j=0;j<e.n;++j)need(e.pin[j]>=0 && e.pin[j]<2*i);
            }
        }
        for(int j=0;j<nr;++j){need(out[j]>=0 && out[j]<2*n);c.add(out[j]);}
        if(command==2)c.flow(pref,power,delta);
        else c.sweep(command,pref,delta);
        auto current=c.refs;
        std::fill(c.refs.begin(),c.refs.end(),0);
        int total=0;
        for(int j=0;j<nr;++j)total+=c.add(out[j]);
        if(command!=2)need(current==c.refs);
        std::copy(c.refs.begin(),c.refs.end(),refs);
        return total;
    }catch(...){return -1;}
}
