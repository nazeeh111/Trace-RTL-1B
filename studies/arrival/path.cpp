// Local cut statistics and an exact reverse pass through a smooth
// longest-path computation. Only the latter has trainable arguments.
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>

namespace {
constexpr int F=44;
constexpr int k=4;
constexpr int cap=18;
struct Cut {
    std::array<int,k> leaf{};
    int n=0;
    uint16_t table=0;
    void add(int x){
        int i=0;
        while(i<n&&leaf[i]<x)++i;
        if(i<n&&leaf[i]==x)return;
        if(n==k){n++;return;}
        for(int j=n;j>i;--j)leaf[j]=leaf[j-1];
        leaf[i]=x;
        ++n;
    }
    // Lift the child to the (sorted) boundary of the union.
    uint16_t lift(const Cut& c)const{
        if(c.n==n)return c.table;
        int diff=0;
        for(int i=0,j=0;i<n;i++){
            if(j<c.n&&leaf[i]==c.leaf[j])j++;
            else diff|=1<<i;
        }
        uint16_t z=0;
        for(int i=0;i<(1<<n);i++){
            int u=0;
            for(int j=n-1;j>=0;j--)if(!(diff&(1<<j)))u=2*u+((i>>j)&1);
            z|=((c.table>>u)&1)<<i;
        }
        return z;
    }
    void measure(float* x)const{
        int size=1<<n;
        int w=__builtin_popcount(table);
        float bias=std::abs(2*w-size)/float(size);
        float m=0;
        int binate=0,essential=0;
        // Count both phases of every nonzero Boolean derivative.
        for(int j=0;j<n;j++){
            int a=0,b=0;
            for(int t=0;t<size;t++)if(!(t&(1<<j))){
                int q=((table>>t)&1)-((table>>(t|(1<<j)))&1);
                a+=q>0;b+=q<0;
            }
            m+=a+b;
            binate+=(a>0&&b>0);
            essential+=(a+b>0);
        }
        float* y=x+20+(n-2)*8;
        y[0]=1;
        y[1]=std::max(y[1],bias);
        y[2]=std::max(y[2],1.f-bias);
        y[3]=std::max(y[3],m*2/float(n*size));
        y[4]=std::max(y[4],binate/float(n));
        y[5]=std::max(y[5],float(binate==0&&essential==n));
        y[6]=std::max(y[6],float(essential<n));
        y[7]+=1.f/cap;
    }
};
struct Local {
    int out[2]{},pins[2]{},level=0,reverse=0,sinks=0;
    int total()const{return out[0]+out[1];}
    std::vector<Cut> cuts;
    void trivial(int i){
        Cut a;
        a.add(i);a.table=2;
        cuts.push_back(a);
    }
};
void add_cut(int i,int j,int a,int b,Local& here,const std::vector<Local>& nodes,float* x){
    const auto& p=nodes[a>>1].cuts[i];
    const auto& q=nodes[b>>1].cuts[j];
    Cut r=p;
    for(int t=0;t<q.n;t++){
        r.add(q.leaf[t]);
        if(r.n>k)return;
    }
    if(r.n<2)return;
    for(const auto& u:here.cuts)if(u.leaf==r.leaf&&r.n==u.n)return;
    int mask=(1<<(1<<r.n))-1;
    r.table=(r.lift(p)^(a&1?mask:0))&(r.lift(q)^(b&1?mask:0));
    r.measure(x);
    here.cuts.push_back(r);
}
inline float f(int d){return std::log1p(float(d))*.4f;}
bool valid(int n,int batches,int signals){
    return n>=1&&n<=2000000&&batches>=1&&batches<=n&&signals>=1&&signals<=16;
}
}

extern "C" int features(int n,int inputs,const int* src,float* output){
    if(n<=inputs||n>200000||inputs<0)return -1;
    std::vector<Local> nodes(n);
    for(int i=0;i<n;i++){
        const int* s=src+4*i;
        for(int j=0;j<2;j++){
            if(s[2+j]<0||s[2+j]>2000000)return -2;
            nodes[i].pins[j]=nodes[i].out[j]=s[2+j];
            if(i<=inputs)continue;
            int u=s[j]>>1;
            if(u<0||u>=i)return -3;
            nodes[u].out[s[j]&1]++;
            nodes[i].level=std::max(nodes[i].level,nodes[u].level+1);
        }
    }
    for(int i=n-1;i>inputs;i--){
        for(int j=0;j<2;j++){
            auto& p=nodes[src[4*i+j]>>1];
            p.reverse=std::max(p.reverse,nodes[i].reverse+1);
            p.sinks+=nodes[i].total()>1;
        }
    }
    std::fill(output,output+n*F,0.f);
    for(int i=0;i<n;i++){
        float* x=output+F*i;
        auto& h=nodes[i];
        h.trivial(i);
        x[0]=i<=inputs;
        x[1]=f(h.total());
        x[2]=f(h.out[0]);
        x[3]=f(h.out[1]);
        x[4]=h.total()==1;
        x[5]=h.out[0]&&h.out[1];
        x[6]=h.pins[0]>0;
        x[7]=h.pins[1]>0;
        x[8]=h.level/32.f;
        x[9]=h.reverse/32.f;
        x[10]=f(h.sinks);
        x[11]=std::min(h.total(),128)/32.f;
        if(i<=inputs)continue;
        int a=src[4*i],b=src[4*i+1];
        auto& l=nodes[a>>1];
        auto& r=nodes[b>>1];
        x[12]=std::abs(l.level-r.level)/16.f;
        x[13]=((a&1)+(b&1))*.5f;
        x[14]=(a&1)&&(b&1);
        x[15]=f(std::max(l.total(),r.total()));
        x[16]=f(std::min(l.total(),r.total()));
        x[17]=(l.total()==1)+(r.total()==1);
        x[18]=(l.level==0)+(r.level==0);
        x[19]=float(l.level==r.level);
        // Favor small joint cut sizes and include both orientations.
        int s=l.cuts.size(),t=r.cuts.size();
        for(int m=0;m<s+t-1&&(int)h.cuts.size()<cap;m++)
            for(int j=std::max(0,m-t+1);j<s&&j<=m&&(int)h.cuts.size()<cap;j++)
                add_cut(j,m-j,a,b,h,nodes,x);
    }
    return 0;
}


// A gate has at most two predecessors. Outputs are a set, so driving
// several ports affects the load model without duplicating a path.
extern "C" int sweep(int n,int batches,int signals,float tau,
           const int* ends,const int* edges,const float* cost,float* value,
           float* delay,float* tap,float* result) {
    if(!valid(n,batches,signals)||ends[batches-1]!=n||!(tau>0))return -1;
    for(int b=0,start=0;b<batches;start=ends[b++]){
        int end=ends[b];
        if(end<=start||end>n)return -2;
        std::array<float,16> worst{};
        worst.fill(-1e20f);
        int count=0;
        for(int i=start;i<end;i++){
            int a=edges[3*i],c=edges[3*i+1];
            bool leaf=a==-1;
            if(leaf?(c!=-1):(std::min(a,c)<start||std::max(a,c)>=i))return -3;
            int m=i*signals;
            for(int h=0;h<signals;h++){
                float d=cost[m+h];
                float g=0;
                if(!leaf){
                    float x=delay[a*signals+h],y=delay[c*signals+h];
                    float u=std::exp(-std::abs(x-y)/tau);
                    g=(x>y?1.f:u)/(1.f+u);
                    d+=std::max(x,y)+tau*std::log1p(u);
                }
                value[m+h]=g;
                delay[m+h]=d;
                if(edges[3*i+2])worst[h]=std::max(worst[h],d);
            }
            count+=edges[3*i+2]!=0;
        }
        if(!count)return -4;
        std::array<float,16> sum{};
        for(int i=start;i<end;i++)for(int h=0;h<signals;h++){
            int j=i*signals+h;
            tap[j]=edges[3*i+2]?std::exp((delay[j]-worst[h])/tau):0.f;
            sum[h]+=tap[j];
        }
        for(int h=0;h<signals;h++)
            result[b*signals+h]=worst[h]+tau*std::log(sum[h]);
        for(int i=end-1;i>=start;i--){
            int a=edges[3*i],c=edges[3*i+1];
            if(a<0)continue;
            for(int h=0;h<signals;h++){
                int m=i*signals+h;
                float x=tap[m]*value[m];
                tap[a*signals+h]+=x;
                tap[c*signals+h]+=tap[m]-x;
            }
        }
        for(int i=start;i<end;i++)for(int h=0;h<signals;h++)
            tap[i*signals+h]/=sum[h];
    }
    return 0;
}

