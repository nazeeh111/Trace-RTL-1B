// A price paid once can be divided among potential consumers. Each
// non-root class distributes at most the cost of its cheapest derivation.
// A parent that uses the class twice across alternatives pays once per
// chosen definition. Roots pay their own cost and never bill consumers.
#include <algorithm>
#include <vector>
#include <cmath>
#include <limits>
namespace {
using Vec=std::vector<double>;
constexpr double INF=std::numeric_limits<double>::infinity();
int pass(int n,int m,int k,const int* begin,const int* root,const int* source,
         const int* arcs,const double* price,const double* logits,double tau,
         double* bound,double* pi,double* gradient,double* options,
         double* value,double* reach,int* selected) {
    if(n<1||m<n||k<0||k>2*m||begin[0]||begin[n]!=m||tau<0||!std::isfinite(tau))return 1;
    Vec norm(n),high(n,-INF),deriv(m),delta(n);
    *bound=0.;
    for(int j=0;j<k;j++){
        int v=source[j];
        if(v<0||v>=n||root[v]||!std::isfinite(logits[j]))return 2;
        high[v]=std::max(high[v],logits[j]);
    }
    for(int j=0;j<k;j++)norm[source[j]]+=(pi[j]=std::exp(logits[j]-high[source[j]]));
    for(int j=0;j<k;j++){
        pi[j]/=norm[source[j]];
        gradient[j]=0;
    }
    for(int i=0;i<n;i++) {
        if(begin[i]<0||begin[i]>=begin[i+1]||begin[i+1]>m||(root[i]!=0&&root[i]!=1))return 3;
        int best=begin[i];
        for(int a=begin[i];a<begin[i+1];a++){
            double cost=price[a];
            if(!(cost>0&&std::isfinite(cost)))return 4;
            for(int h=2*a;h<2*a+2;h++){
                int e=arcs[h];
                if(e==-1)continue;
                if(e<0||e>=k||source[e]>=i)return 5;
                cost+=value[source[e]]*pi[e];
            }
            if(arcs[2*a]>=0&&arcs[2*a]==arcs[2*a+1])return 6;
            options[a]=cost;
            if(cost<options[best])best=a;
        }
        double minimum=options[best];
        selected[i]=best;
        if(tau>0 && begin[i+1]>begin[i]+1){
            double sum=0;
            for(int a=begin[i];a<begin[i+1];a++)sum+=
                (deriv[a]=std::exp((minimum-options[a])/tau));
            minimum-=tau*std::log(sum);
            for(int a=begin[i];a<begin[i+1];a++)deriv[a]=(minimum>0)?deriv[a]/sum:0.;
        }else deriv[best]=1.;
        value[i]=std::max(0.,minimum);
        reach[i]=root[i];
        if(root[i])*bound+=value[i];
    }
    // Adjoint of each class value, followed by the adjoint of each
    // within-class softmax. With a hard minimum this picks one subgradient.
    for(int i=n-1;i>=0;i--){
        for(int a=begin[i];a<begin[i+1];a++) {
            if(!deriv[a])continue;
            double amount=reach[i]*deriv[a];
            for(int h=2*a;h<2*a+2;h++){
                int e=arcs[h];
                if(e<0)continue;
                int v=source[e];
                reach[v]+=pi[e]*amount;
                gradient[e]+=amount*value[v];
            }
        }
    }
    for(int j=0;j<k;j++)delta[source[j]]+=pi[j]*gradient[j];
    for(int j=0;j<k;j++)gradient[j]=pi[j]*(gradient[j]-delta[source[j]]);
    return std::isfinite(*bound)?0:7;
}
}
extern "C" int share_bound(int n,int m,int k,const int* begin,const int* root,const int* source,
            const int* arcs,const double* price,const double* logits,double tau,double* bound,
            double* pi,double* gradient,double* options,double* value,double* reach,int* selected){
    try {
        return pass(n,m,k,begin,root,source,arcs,price,logits,tau,bound,pi,gradient,
                    options,value,reach,selected);
    }catch(...){return 8;}
}
