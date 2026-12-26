// Fused two-sweep inference. Signed literals use separate production and
// consumption aggregates. All transient arrays are scoped to one request.
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace {
struct Matrix {
    const float* next;
    const float* take(int size){const float* start=next;next+=size;return start;}
};

template<int D,int H> inline void linear(const float* w,const float* x,float* y){
    for(int i=0;i<H;i++)y[i]=w[D*H+i];
    for(int d=0;d<D;d++)for(int i=0;i<H;i++)y[i]+=x[d]*w[d*H+i];
}
template<int N> inline float dot(const float* w,const float* a){
    float x=w[N];
    for(int i=0;i<N;i++)x+=w[i]*a[i];
    return x;
}
template<int H> inline void gate(const int* op,int dst,const std::vector<std::array<float,2*H>>& table,float* x){
    std::array<float,H> m{};
    for(int i=0;i<op[2];i++){
        const auto& pin=table[op[3+i]];
        for(int j=0;j<H;j++)m[j]+=pin[j];
    }
    float scale=1.f/std::sqrt(float(std::max(1,op[2])));
    for(int j=0;j<H;j++)x[j]=std::max(0.f,x[j]+(m[j]*scale+table[dst][H+j]));
}

template<int H> int run(int n,int m,int cells,int isolated,int cost,const int* offset,
        const int* ops,const int* chosen,const int* seed,const int* price,
        const int* refs,const int* outputs,int ports,const std::int64_t* ids,
        const float* weights,int length,float* logits,float* load) {
    constexpr int R=14,D=13;
    int expected=(R+1)*2*H+(D+1+cells)*H+(5*H+1)*2*H+(H+1)*H+2*(2*H+1);
    if(expected!=length || offset[0]!=0 || offset[1]!=0 || offset[n]!=m)return 0;
    Matrix q{weights};
    const auto *port=q.take((R+1)*2*H),*proj=q.take((D+1)*H),*kind=q.take(cells*H);
    const auto *dual=q.take((5*H+1)*2*H),*second=q.take((H+1)*H);
    const auto *score=q.take(2*H+1),*aux=q.take(2*H+1);
    using A=std::array<float,H>;
    using V=std::array<float,2*H>;
    std::vector<int> active(2*n),out(2*n),in(2*n),required(2*n),free(n,1);
    std::vector<A> offers(2*n),requests(2*n),values(m);
    std::vector<V> state(2*n),labels(2*n);
    for(int p=0;p<ports;p++){
        if(outputs[p]<0||outputs[p]>=2*n)return 0;
        required[outputs[p]]=1;
    }
    auto live=[&](int j){return refs[2*j]!=0 || refs[2*j+1]!=0;};
    for(int j=1;j<n;j++){
        int lo=offset[j],hi=offset[j+1];
        if(lo<0||lo>=hi||hi>m||chosen[j]<lo||chosen[j]>=hi||seed[j]<lo||seed[j]>=hi)return 0;
        for(int i=lo;i<hi;i++){
            const int* g=ops+9*i;
            if(g[0]<0||g[0]>1||g[2]<0||g[2]>6||ids[i]<0||ids[i]>=cells)return 0;
            if(g[2])free[j]=0;
            ++in[2*j+g[0]];
            for(int k=0;k<g[2];k++){
                int u=g[3+k];
                if(u<0||u>=2*n)return 0;
                ++out[u];
                if(chosen[j]==i&&live(j))++active[u];
            }
        }
    }
    for(int i=0;i<2*n;i++){
        int a=i^1;
        if(refs[i]<0||refs[a]<0)return 0;
        float need=refs[i]>0;
        float supply=(i>=2 && ops[9*chosen[i/2]]==(i&1));
        float v[R]={float(i&1),need,float(refs[a]>0),std::log1p(float(refs[i])),
            std::log1p(float(refs[a])),supply,supply*need,float(free[i/2]),float(required[i]),
            float(required[a]),std::log1p(float(out[i]))*.25f,std::log1p(float(in[i]))*.25f,
            std::log1p(float(active[i]))*.5f,std::log1p(float(out[a]))*.25f};
        linear<R,2*H>(port,v,state[i].data());
        for(float& z:state[i])z=std::max(z,0.f);
    }
    for(int j=1;j<n;j++){
        int lo=offset[j],hi=offset[j+1];
        int minp=cost?*std::min_element(price+lo,price+hi):0;
        for(int i=lo;i<hi;i++){
            const int* g=ops+9*i;
            int d=2*j+g[0];
            float raw=cost?float(price[i]):0.f,rel=raw-minp;
            float x[D]={float(g[0]),g[1]/5.f,g[2]/4.f,float(i==chosen[j]),float(live(j)),
                float(live(j)&&i==chosen[j]),float(i==seed[j]),float(refs[d]>0),float(refs[d^1]>0),
                std::copysign(std::log1p(std::abs(raw))/3.f,raw),std::log1p(rel)/3.f,
                float(cost&&raw==0.f),float(cost&&rel==0.f)};
            auto& v=values[i];
            linear<D,H>(proj,x,v.data());
            for(int k=0;k<H;k++)v[k]+=kind[ids[i]*H+k];
            gate<H>(g,d,state,v.data());
            for(int k=0;k<H;k++)offers[d][k]+=v[k];
            for(int k=0;k<g[2];k++){
                auto& request=requests[g[3+k]];
                for(int t=0;t<H;t++)request[t]+=v[t];
            }
        }
    }
    for(int i=0;i<2*n;i++){
        float a=1.f/std::sqrt(float(std::max(1,in[i])));
        float b=1.f/std::sqrt(float(std::max(1,out[i])));
        for(int j=0;j<H;j++){offers[i][j]*=a;requests[i][j]*=b;}
    }
    for(int i=0;i<2*n;i++){
        float features[5*H]={};
        std::copy_n(state[i].data(),2*H,features);
        if(!isolated){
            std::copy_n(offers[i].data(),H,features+2*H);
            std::copy_n(offers[i^1].data(),H,features+3*H);
            std::copy_n(requests[i].data(),H,features+4*H);
        }
        linear<5*H,2*H>(dual,features,labels[i].data());
        for(float& x:labels[i])x=std::max(x,0.f);
        load[i]=dot<2*H>(aux,labels[i].data());
    }
    for(int j=1;j<n;j++)for(int i=offset[j];i<offset[j+1];i++){
        const int* g=ops+9*i;
        int d=2*j+g[0];
        float x[2*H];
        std::copy_n(values[i].data(),H,x);
        linear<H,H>(second,x,x+H);
        gate<H>(g,d,labels,x+H);
        logits[i]=dot<2*H>(score,x);
    }
    return 1;
}
}

extern "C" int infer_rapid(int width,int n,int m,int k,int isolated,int cost,
        const int* offset,const int* ops,const int* chosen,const int* seed,const int* price,
        const int* refs,const int* outputs,int ports,const std::int64_t* ids,
        const float* weights,int length,float* logits,float* load){
    if(n<2||n>100000||m<1||m>500000||k<1||k>128||ports<1||ports>100000||!offset||
       !ops||!chosen||!seed||!price||!refs||!outputs||!ids||!weights||!logits||!load)return 0;
    try {
#define DISPATCH(H) case H:return run<H>(n,m,k,isolated,cost,offset,ops,chosen,seed,price,refs,outputs,ports,ids,weights,length,logits,load)
        switch(width){DISPATCH(8);DISPATCH(16);DISPATCH(32);default:return 0;}
#undef DISPATCH
    }catch(...){return 0;}
}
