// Bounded generator. Unlike the exact teacher it can release a replayed
// valid program from an incomplete horizon. No costs or optimality labels
// are inferred from termination. Use lifetime's table and projection code.
#include "lifetime.cpp"
#include <algorithm>

namespace {
constexpr int CHANNELS=24;
constexpr int NSTAT=10;
constexpr int DRAW=64;
struct Tour : Enumerator {
    const int *ranks;
    int* out;
    int quota,extra,first=-1,count=0,level=0;
    U64 history[DRAW];
    bool full=false;

    static inline U64 mix(U64 x){
        x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;
        x^=x>>27;x*=0x94d049bb133111ebULL;
        return x^(x>>31);
    }
    // Hashes only suppress repeated proposals. Finite collisions can
    // reduce coverage, never authorize acceptance or change a proof.
    U64 signature(int a,int b){
        U64 marks[PORTS+BOUND];
        for(int i=0;i<n;i++)marks[i]=mix(3+i);
        for(int t=0;t<d;t++){
            int op=ops[t*3+2];
            U64 x=marks[ops[t*3]]^(op==4?0:op&1);
            U64 y=marks[ops[t*3+1]]^(op==4?0:op>>1);
            if(y<x)std::swap(x,y);
            marks[n+t]=mix(x+mix(y+2)+(op==4?9:7));
        }
        auto leaf=[&](int z)->U64{return (z>=0?marks[z/2]:0)^(z&1);};
        return mix(leaf(a)+13)+mix(leaf(b)+17);
    }
    void offer(int a,int b){
        stats[4]++;
        U64 h=signature(a,b);
        for(int i=0;i<count;i++)if(history[i]==h)return;
        if(first<0){first=d;stats[5]=stats[0];}
        history[count++]=h;
        out[0]=d;
        std::copy_n(ops,d*3,out+1);
        out[22]=a;out[23]=b;
        out+=CHANNELS;
        // Split the budget between shortest and longer alternatives.
        full=(++level>=quota||count>=DRAW);
    }
    void terminal(int m,const Row& r){
        if(m>2)return;
        auto track=[&](int z){return z<0?z:2*ids[d][z/2]+(z&1);};
        for(int a=-2;a<2*m;a++)for(int b=-2;b<2*m;b++){
            if(m==2&&(a<0||b<0||a/2==b/2))continue;
            if(m==1&&a<0&&b<0)continue;
            bool ok=true;
            for(int x=0;x<(1<<m);x++){
                int index=bit(x,a)+2*bit(x,b);
                if(!(r.at[x]&(1<<index))){ok=false;break;}
            }
            if(ok)offer(track(a),track(b));
            if(full)return;
        }
    }
    int key(int i,int j,int k)const{
        if(j<n)return ranks[(i*(2*n-1-i)/2+j-i-1)*5+k];
        return 256+(i*32+j)*5+k;
    }
    void walk(int t,int m,const Row& r){
        if(t==d){terminal(m,r);return;}
        int slack=d-t+2-m;
        if(m<2||slack<0||m>8||t<0||t>=BOUND)return;
        const int* curr=ids[t];
        int* next=ids[t+1];
        int* op=ops+t*3;
        int end=cache->ends[m][std::min(slack,2)];
        int prev=t?key(op[-3],op[-2],op[-1]):-1;
        int order[560];
        if(!t){
            int q=0;
            for(;q<end;q++){
                auto &s=cache->table[m][q];
                order[q]=1024*key(curr[s.i],curr[s.j],s.k)+q;
            }
            std::sort(order,order+end);
        }
        for(int q=0;q<end;q++){
            const auto& s=cache->table[m][t?q:(order[q]&1023)];
            int i=curr[s.i],j=curr[s.j];
            if(t&&j<n+t-1&&key(i,j,s.k)<=prev)continue;
            if(stats[0]==cap){cutoff=true;return;}
            ++stats[0];
            Row child;
            if(!s.project(r,child,m))continue;
            ++stats[1];
            for(int h=0;h<s.width-1;h++)next[h]=curr[s.old[h]];
            next[s.width-1]=n+t;
            op[0]=i;op[1]=j;op[2]=s.k;
            walk(t+1,s.width,child);
            if(cutoff||full)return;
        }
    }
    void roots(int m,int bits,int begin,const Row& r){
        if(m<=d+2&&(!d||m>=2)){
            int size=0;
            for(int i=0;i<n;i++)if(bits>>i&1)ids[0][size++]=i;
            ++stats[3];
            walk(0,m,r);
            if(cutoff||full)return;
        }
        if((d&&m<=2)||!m)return;
        int j=0;
        for(int i=0;i<n;i++)if(bits>>i&1){
            if(i>=begin){
                Row sub;
                ++stats[2];
                if(r.shrink(m,j,sub)){
                    roots(m-1,bits^(1<<i),i+1,sub);
                    if(cutoff||full)return;
                }
            }
            ++j;
        }
    }
    bool run(const Octet* src,int limit){
        Row r;
        for(int x=0;x<(1<<n);x++){
            if(!src[x]||src[x]>15)return false;
            r.at[x]=src[x];
        }
        for(d=0;d<=limit&&(first<0||d<=first+extra);d++){
            level=0;full=false;
            stats[8]=d;
            roots(n,(1<<n)-1,0,r);
            stats[9]+=full;
            if(cutoff||count==DRAW)break;
        }
        stats[6]=count;
        stats[7]=cutoff;
        return true;
    }
};
}

extern "C" int alternatives(int b,int n,int extra,int quota,U64 cap,const Octet* src,
                             const int* limits,const int* ranks,int* out,U64* stats){
    if(b<1||b>1024||n<2||n>PORTS||extra<0||extra>2||quota<1||quota>DRAW||!cap||
       !src||!limits||!ranks||!out||!stats)return 0;
    static const Precompute cache;
    int actions=n*(n-1)*5/2;
    for(int i=0;i<b;i++){
        if(limits[i]<0||limits[i]>BOUND)return 0;
        bool seen[140]={};
        for(int k=0;k<actions;k++){
            int v=ranks[k];
            if(v<0||v>=actions||seen[v])return 0;
            seen[v]=true;
        }
        Tour a{};
        a.n=n;a.cache=&cache;a.cap=cap;a.out=out;a.ranks=ranks;
        a.extra=extra;a.quota=quota;a.stats=stats;
        std::fill_n(stats,NSTAT,U64(0));
        if(!a.run(src,limits[i]))return 0;
        src+=1<<n;ranks+=actions;out+=DRAW*CHANNELS;stats+=NSTAT;
    }
    return 1;
}
