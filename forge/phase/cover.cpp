// Bounded Boolean cut enumeration with independent positive and negative
// demands. A virtual cover is a feature, never an implementation certificate.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

namespace {
using Pins = std::array<int,4>;
struct Cut {
    Pins leaves{};
    int n=0,truth=0;
};
constexpr int MAX_CUTS=16;
constexpr int D=16;
struct Gate {
    Pins src{};
    int n=0,type=0;
    float cost=0;
};
struct Choice {
    Gate gate;
    float flow=1.e30f;
    int height=0;
};
int mask(int n) {return (1<<(1<<n))-1;}
int expand(const Cut& t,const Cut& u) {
    int p[4]={};
    for(int i=0,j=0;i<t.n;i++){
        while(j<u.n&&t.leaves[i]!=u.leaves[j])j++;
        p[i]=j;
    }
    int bits=0;
    for(int i=0;i<(1<<u.n);i++) {
        int k=0;
        for(int j=0;j<t.n;j++)k|=((i>>p[j])&1)<<j;
        bits|=((t.truth>>k)&1)<<i;
    }
    return bits;
}
bool merge(const Cut& a,const Cut& b,Cut& u) {
    int i=0,j=0;
    while(i<a.n||j<b.n) {
        if(u.n==4)return false;
        int x;
        if(j==b.n||(i<a.n&&a.leaves[i]<b.leaves[j]))x=a.leaves[i++];
        else {x=b.leaves[j++];if(i<a.n&&x==a.leaves[i])i++;}
        u.leaves[u.n++]=x;
    }
    return true;
}
float logcount(float x){return std::log(1.f+x)*.4f;}
Gate inverter(int src,float value){return Gate{{src,0,0,0},1,1,value};}
bool prefer(const Choice& best,float c,int h,float depth){
    return c+h*depth<best.flow+best.height*depth-1.e-6f;
}
}

// Library header gives the span of phase masks for each truth word. Each
// entry contains mask, semantic class and cost in thousandths of a micron^2.
extern "C" int cover(int size,int n,int m,const int* pairs,const int* outputs,
        const int* offset,const int* library,int entries,float inv,
        float penalty,int turns,float* features,int* selected) {
    if(size<2||n<1||n>=size||size>200000||m<1||turns<1||turns>8||inv<=0)return 0;
    int l=2*size;
    std::vector<std::vector<Cut>> cuts(size);
    std::vector<std::vector<Gate>> opts(l);
    std::vector<int> use(l,0);
    std::vector<float> estimate(l,1.f);
    for(int k=0;k<m;k++) {
        if(outputs[k]<0||outputs[k]>=l)return 0;
        use[outputs[k]]++;
    }
    for(int v=1;v<size;v++){
        if(v>n){
            int a=pairs[2*v],b=pairs[2*v+1];
            if(a<2||b<2||(a>>1)>=v||(b>>1)>=v||(a>>1)==(b>>1))return 0;
            use[a]++;use[b]++;
            std::set<Pins> seen;
            std::vector<Cut> full;
            for(const auto& left:cuts[a/2])for(const auto& right:cuts[b/2]){
                Cut u;
                if(!merge(left,right,u)||!seen.insert(u.leaves).second)continue;
                int t=mask(u.n);
                u.truth=(expand(left,u)^((a&1)?t:0))&(expand(right,u)^((b&1)?t:0));
                full.push_back(u);
            }
            std::stable_sort(full.begin(),full.end(),[](const Cut& a,const Cut& b){return a.n<b.n;});
            if(full.size()>MAX_CUTS)full.resize(MAX_CUTS);
            for(const Cut& u:full){
                for(int bit=0;bit<=1;bit++){
                    int key=65536*(u.n-1)+(u.truth^(bit?mask(u.n):0));
                    int begin=offset[key],end=offset[key+1];
                    if(begin<0||end<begin||end>entries)return 0;
                    for(int index=begin;index<end;index++){
                        const int *w=library+index*3;
                        Gate gate;
                        gate.n=u.n;gate.cost=w[2]*.001f;gate.type=w[1];
                        for(int i=0;i<u.n;i++)
                            gate.src[i]=u.leaves[i]*2+((w[0]>>i)&1);
                        opts[2*v+bit].push_back(gate);
                    }
                }
            }
            if(opts[2*v].empty()||opts[2*v+1].empty())return 0;
            cuts[v].swap(full);
        }
        cuts[v].push_back(Cut{{v,0,0,0},1,2});
    }
    std::vector<Choice> best(l);
    for(int s=0;s<l;s++)estimate[s]=float(std::max(1,use[s]));
    for(int it=0;it<turns;it++){
        best[0].flow=best[1].flow=0.f;
        for(int v=1;v<size;v++) {
            int x=2*v;
            if(v<=n){
                best[x]=Choice{Gate{},0.f,0};
                best[x+1]=Choice{inverter(x,inv),inv,1};
                continue;
            }
            for(int s=x;s<=x+1;s++){
                Choice win;
                for(const Gate& g:opts[s]){
                    float value=g.cost;
                    int h=0;
                    for(int i=0;i<g.n;i++){
                        int z=g.src[i];
                        value+=best[z].flow/estimate[z];
                        h=std::max(h,best[z].height);
                    }
                    if(prefer(win,value,h+1,penalty))win=Choice{g,value,h+1};
                }
                best[s]=win;
            }
            for(int s=x;s<=x+1;s++){
                const auto& r=best[s^1];
                if(prefer(best[s],r.flow+inv,r.height+1,penalty))
                    best[s]=Choice{inverter(s^1,inv),r.flow+inv,r.height+1};
            }
        }
        std::fill(use.begin(),use.end(),0);
        for(int k=0;k<m;k++)use[outputs[k]]++;
        for(int v=size-1;v>0;v--){
            int x=v*2;
            // Visit the local inversion first so the other phase is activated.
            x+=int(best[x+1].gate.n==1);
            for(int p=0;p<2;p++){
                int s=x^p;
                const auto& g=best[s].gate;
                if(use[s]>0)for(int j=0;j<g.n;j++)use[g.src[j]]++;
            }
        }
        for(int s=0;s<l;s++)estimate[s]=.3f*estimate[s]+.7f*std::max(1,use[s]);
    }
    for(int s=2;s<l;s++){
        float* x=features+s*D;
        const auto& b=best[s];
        const auto& g=b.gate;
        x[0]=use[s]>0?g.cost:0;
        x[1]=use[s]>0;
        x[2]=g.cost;
        x[3]=logcount(use[s]);
        x[4]=logcount(b.flow);
        x[5]=logcount(float(b.height));
        x[6]=logcount(float(opts[s].size()));
        x[7]=g.n*.25f;
        for(int i=1;i<=6;i++)x[7+i]=(g.type==i);
        x[14]=logcount(estimate[s]);
        x[15]=0;
        for(int j=0;j<g.n;j++){
            selected[s*4+j]=g.src[j];
            x[15]+=(g.src[j]&1)*.25f;
        }
    }
    return 1;
}
