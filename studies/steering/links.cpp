// Directed candidate-switch features. Count reuse across distinct vectors,
// including simultaneous inversion, never depending on literal numbering.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
using std::vector;
using u64=uint64_t;
static inline u64 edge(int a,int b){
    return (u64(a>>1)<<32)|unsigned(b^(a&1));
}
struct Use{int total=0,distinct=0,last=-1;};
struct Degree{int from=-1,to=-1,rows=0;};
extern "C" int links(int n,int w,const int* matrix,int dims,float* feature){
    if(n<2||n>128||w<1||w>512||dims!=24||!matrix||!feature)return 0;
    int m=0;
    for(int i=0;i<n*w;i++){if(matrix[i]<0||matrix[i]>=400000)return 0;m=std::max(m,matrix[i]>>1);}
    vector<Degree> deg(m+1);
    std::unordered_map<u64,Use> used;
    used.reserve(std::min(n*n*w,524288));
    // Bound unique keys to control memory for pathologically wide inputs.
    for(int i=0;i<n;i++){
        const int* a=matrix+i*w;
        for(int k=0;k<w;k++){
            auto& d=deg[a[k]>>1];
            if(d.from!=i){d.from=i;d.rows++;}
        }
        for(int j=0;j<n;j++)if(i!=j){
            int h=i*n+j;
            const int* b=matrix+j*w;
            for(int k=0;k<w;k++)if(a[k]!=b[k]){
                auto& t=used[edge(a[k],b[k])];
                t.total++;
                if(t.last!=h){t.distinct++;t.last=h;}
            }
            if(used.size()>1500000)return 0;
        }
    }
    for(auto& entry:used)entry.second.last=-1;
    std::fill(feature,feature+n*n*dims,0.f);
    for(auto& d:deg)d.from=-1;
    for(int i=0;i<n;i++){
        const int* a=matrix+i*w;
        for(int j=0;j<n;j++)if(i!=j){
            const int* b=matrix+j*w;
            int h=i*n+j;
            float* x=feature+h*dims;
            float minimum=1e9f,best=0,shared=0,active=0;
            for(int k=0;k<w;k++){
                int u=a[k],v=b[k];
                auto& du=deg[u>>1];auto& dv=deg[v>>1];
                if(du.from!=h){du.from=h;x[0]++;}
                if(dv.to!=h){dv.to=h;x[1]++;}
                x[2]+=u<2;x[3]+=v<2;
                x[4]+=u==v;x[5]+=u==(v^1);
                x[6]+=float(du.rows)/n;x[7]+=float(dv.rows)/n;
                if(u==v)continue;
                x[8]+=u<2;x[9]+=v<2;
                auto& use=used.at(edge(u,v));
                if(use.last==h)continue;
                use.last=h;
                x[10]++;
                x[11]+=use.distinct>1;
                x[12]+=use.distinct>=n/4.f;
                x[13]+=std::log1p(float(use.total)/n);
                x[14]+=std::log1p(float(use.distinct));
                x[15]+=1.f/use.distinct;
                x[16]+=1.f/use.total;
                x[17]+=u<2||v<2;
                float scale=float(use.distinct)/std::sqrt(float(du.rows)*dv.rows);
                x[18]+=scale;
                x[19]+=scale*scale;
                minimum=std::min(minimum,float(use.distinct));
                best=std::max(best,float(use.distinct));
                if(u>=2&&v>=2){active++;shared+=use.distinct>1;}
            }
            float count=std::max(1.f,x[10]);
            for(int k=0;k<11;k++)x[k]/=w;
            for(int k=11;k<20;k++)x[k]/=count;
            x[20]=std::log1p(minimum==1e9f?0.f:minimum);
            x[21]=std::log1p(best);
            x[22]=shared/std::max(1.f,active);
            x[23]=active/w;
        }
    }
    return 1;
}
