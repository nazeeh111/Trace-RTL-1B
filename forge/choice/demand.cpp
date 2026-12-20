// Smooth fanout demand on a topologically sorted graph of choices.
// All definitions of one parent using a particular child form one
// categorical event. Distinct parents are treated as independent.
// The approximation is exact on every one-hot extraction.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <cstdint>

namespace {
struct Choice {
    int n,m;
    const int *start,*args,*root;
    const double *price;
    // Each link is one (parent,child) demand, even if used in several arms.
    std::vector<int> left,right,child,source,offset;
    std::vector<double> mass,prefix,suffix,derivative,adj,prob,unit;
    explicit Choice(int n,int m,const int* start,const int* args,const int* root,const double* price):
       n(n),m(m),start(start),args(args),root(root),price(price),left(m),right(m),
       offset(n+1),adj(n),prob(n),unit(m) {
        if (n<1 || m<n || start[0] || start[n]!=m) throw 1;
        std::vector<int> found(n,-1);
        for(int i=0;i<n;++i) {
            if(start[i]>=start[i+1] || start[i+1]>m || (root[i]!=0 && root[i]!=1))throw 2;
            offset[i]=int(child.size());
            auto link=[&](int j)->int{
                if(j==-1)return -1;
                if(j<0 || j>=i)throw 3;
                if(found[j]<offset[i]) {
                    found[j]=int(child.size());
                    child.push_back(j); source.push_back(i);
                }
                return found[j];
            };
            for(int e=start[i];e<start[i+1];++e) {
                if(!(price[e]>=0 && std::isfinite(price[e])))throw 4;
                left[e]=link(args[2*e]);right[e]=link(args[2*e+1]);
                if(left[e]>=0 && left[e]==right[e])throw 5;
            }
        }
        offset[n]=int(child.size());
        mass.resize(child.size());prefix.resize(child.size());
        suffix.resize(n);derivative.resize(child.size());
    }
    double smooth(const double *q) {
        // Occupancy increases in reverse topological order.
        std::fill(mass.begin(),mass.end(),0.);
        for(int e=0;e<m;++e) {
            if(!(q[e]>=0 && q[e]<=1.000000001))throw 6;
            if(left[e]>=0)mass[left[e]]+=q[e];
            if(right[e]>=0)mass[right[e]]+=q[e];
        }
        for(int i=0;i<n;++i)prob[i]=1.-root[i];
        for(int j=int(child.size())-1;j>=0;--j) {
            prefix[j]=prob[child[j]];
            double hit=(1.-prob[source[j]])*mass[j];
            prob[child[j]]*=std::max(0.,1.-hit);
        }
        for(int i=0;i<n;++i)prob[i]=1.-prob[i];
        // Products excluding one parent, valid for zero factors too.
        std::fill(suffix.begin(),suffix.end(),1.);
        for(int j=0;j<int(child.size());++j) {
            int k=child[j];
            derivative[j]=prefix[j]*suffix[k];
            suffix[k]*=std::max(0.,1.-prob[source[j]]*mass[j]);
        }
        double total=0.;
        for(int i=0;i<n;++i) {
            double marginal=0.;
            for(int e=start[i];e<start[i+1];++e) {
                double g=price[e];
                int a=left[e],b=right[e];
                if(a>=0)g+=derivative[a]*adj[child[a]];
                if(b>=0)g+=derivative[b]*adj[child[b]];
                marginal+=q[e]*g;
                unit[e]=g;
                total+=prob[i]*q[e]*price[e];
            }
            adj[i]=marginal;
        }
        if(!std::isfinite(total))throw 7;
        return total;
    }
    // Exact charge and depth for the actual reachable fanin graph.
    double discrete(std::vector<int>& plan,int& depth) {
        std::vector<int> live(root,root+n),height(n);
        double total=0.;
        for(int i=n-1;i>=0;--i) {
            int e=plan[i];
            if(e<start[i] || e>=start[i+1])throw 8;
            if(!live[i])continue;
            total+=price[e];
            for(int a:{args[2*e],args[2*e+1]})if(a>=0)live[a]=1;
        }
        depth=0;
        for(int i=0;i<n;++i)if(live[i]) {
            int e=plan[i],h=0;
            for(int a:{args[2*e],args[2*e+1]})if(a>=0)h=std::max(h,height[a]);
            height[i]=h+1;
            depth=std::max(depth,height[i]);
        }
        return total;
    }
};
}

extern "C" int demand(int n,int m,const int* start,const int* args,const int* root,
                      const double* price,const double* q,double* out,double* grad,double* prob) {
    try{
        Choice g(n,m,start,args,root,price);
        out[0]=g.smooth(q);
        for(int i=0;i<n;++i) {
            prob[i]=g.prob[i];
            for(int e=start[i];e<start[i+1];++e)grad[e]=g.prob[i]*g.unit[e];
        }
        return 0;
    } catch(int v){return v;} catch(...){return -1;}
}

extern "C" int relax(int n,int m,const int* start,const int* args,const int* root,
                     const double* price,const int* prior,int steps,double bias,double penalty,
                     int* result,double* report) {
    try{
        Choice g(n,m,start,args,root,price);
        std::vector<int> plan(prior,prior+n);
        std::vector<double> q(m),logits(m,0.);
        int depth=0;
        double best=g.discrete(plan,depth)+penalty*depth;
        std::copy(plan.begin(),plan.end(),result);
        report[0]=best;report[1]=depth;report[2]=0.;
        for(int e:plan)logits[e]=bias;
        for(int t=0;t<steps;++t) {
            for(int i=0;i<n;++i) {
                int lo=start[i],hi=start[i+1];
                int win=int(std::max_element(logits.begin()+lo,logits.begin()+hi)-logits.begin());
                double sum=0.;
                for(int e=lo;e<hi;++e)sum+=(q[e]=std::exp(logits[e]-logits[win]));
                for(int e=lo;e<hi;++e)q[e]/=sum;
            }
            double expected=g.smooth(q.data());
            if(!t)report[3]=expected;
            report[4]=expected;
            // Use the derivative per unit demand. Dormant functions can
            // still learn a cheap definition and become useful later.
            for(int i=0;i<n;++i){
                int lo=start[i],hi=start[i+1];
                double floor=*std::min_element(g.unit.begin()+lo,g.unit.begin()+hi);
                double scale=(.65+1.8*t/steps)/std::sqrt(.5+floor);
                for(int e=lo;e<hi;++e) {
                    double margin=std::min(5.,scale*(g.unit[e]-floor));
                    logits[e]=std::max(-18.,.93*logits[e]-margin);
                }
                int win=int(std::max_element(logits.begin()+lo,logits.begin()+hi)-logits.begin());
                double top=logits[win];
                for(int e=lo;e<hi;++e)logits[e]-=top;
                plan[i]=win;
            }
            double area=g.discrete(plan,depth);
            if(area+penalty*depth+1e-8<best) {
                best=area+penalty*depth;
                std::copy(plan.begin(),plan.end(),result);
                report[2]=t+1;
            }
        }
        report[5]=best;
        return 0;
    } catch(int v){return v;} catch(...){return -1;}
}
