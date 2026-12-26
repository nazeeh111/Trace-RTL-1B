// FP32 inference for the cofactor policy. Weights are packed by input.
// Preserve operation order inside each independent output accumulator.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int W=72;
constexpr int MAX=128;
struct Arena {
    float z[140*MAX],group[28*MAX],global[MAX],top[MAX],h[MAX],v[MAX];
    const float *offset,*scale,*A,*a,*B,*b,*C,*D,*E,*e,*F,*f;
    int width;
    const float* load(const float* w,int n){
        offset=w;w+=W;scale=w;w+=W;
        A=w;w+=W*n;a=w;w+=n;
        B=w;w+=n*n;b=w;w+=n;
        C=w;w+=n*n;
        D=w;w+=n*n;
        E=w;w+=n;e=w;w+=1;
        F=w;w+=n*8;f=w;w+=8;
        width=n;
        return w;
    }
    static void linear(const float* in,const float* mat,const float* bias,int n,int m,float* __restrict out){
        if(bias)std::copy_n(bias,m,out);
        else std::fill_n(out,m,0.f);
        for(int i=0;i<n;i++){
            for(int j=0;j<m;j++)out[j]+=mat[j]*in[i];
            mat+=m;
        }
    }
    void infer(int reps,const float* in,float* scores,float* length,bool point){
        int n=width;
        std::fill_n(global,n,0.f);
        for(int r=0;r<reps;r++){
            float* u=group+r*n;
            std::fill_n(u,n,0.f);
            for(int k=0;k<5;k++){
                float local[W];
                for(int j=0;j<W;j++)local[j]=(in[j]-offset[j])*scale[j];
                float* t=z+(5*r+k)*n;
                linear(local,A,a,W,n,t);
                for(int j=0;j<n;j++){
                    t[j]=std::max(0.f,t[j]);
                    u[j]=std::max(u[j],t[j]);
                }
                in+=W;
            }
            for(int j=0;j<n;j++)global[j]=std::max(global[j],u[j]);
        }
        std::fill_n(top,n,0.f);
        if(!point)linear(global,D,nullptr,n,n,v);
        for(int r=0;r<reps;r++){
            float p[MAX]={};
            if(!point){
                linear(group+r*n,C,nullptr,n,n,p);
                for(int j=0;j<n;j++)p[j]+=v[j];
            }
            for(int k=0;k<5;k++){
                linear(z+(5*r+k)*n,B,b,n,n,h);
                for(int j=0;j<n;j++){
                    h[j]=std::max(0.f,h[j]+p[j]);
                    top[j]=std::max(top[j],h[j]);
                }
                linear(h,E,e,n,1,scores++);
            }
        }
        linear(top,F,f,n,8,length);
    }
};
}

extern "C" int infer_cofactor(int batch,int n,int width,int point,int count,const float* weights,
                                const float* in,float* scores,float* duration){
    if(batch<1||batch>1024||n<2||n>8||width<8||width>MAX||!weights||!in||!scores||!duration)return 0;
    if(count!=2*W+W*width+3*width*width+11*width+9)return 0;
    Arena a;
    if(a.load(weights,width)!=weights+count)return 0;
    int pair=n*(n-1)/2;
    for(int i=0;i<batch;i++){
        a.infer(pair,in,scores,duration,point);
        scores+=pair*5;
        duration+=8;
        in+=pair*5*W;
    }
    return 1;
}
