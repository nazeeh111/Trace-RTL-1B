// Fast non-neural comparator for the bounded relation task.
// One inverted list of satisfying program ids per truth function.
// Each list is a bitvector in (cost, pins, depth, string) order.
#include "trident.cpp"

namespace {
inline U remainder(int n){return n%64?(U(1)<<(n%64))-1:~U(0);}
}

extern "C" int postings3(int programs,const Clause* lang,U* table){
    if(programs<1||programs>5000000)return -1;
    int stride=(programs+63)/64;
    std::fill_n(table,256*stride,0);
    for(int i=0;i<programs;i++)for(int j=0;j<4;j++){
        U t=lang[i].f[j];
        while(t){
            int k=j*64+__builtin_ctzll(t);
            table[k*stride+i/64]|=U(1)<<(i%64);
            t&=t-1;
        }
    }
    return programs;
}

extern "C" int lookup3(int programs,int m,int n,int k,const U* table,
              const Clause* queries,int* results,U* stats){
    if(programs<1||programs>5000000||m<1||m>64||n<1||k<1||k>512)return -1;
    int stride=(programs+63)/64;
    U words=0,unions=0;
    for(int i=0;i<n;i++){
        const Clause* q=queries+i*m;
        int* ans=results+i*k;
        std::fill_n(ans,k,-1);
        int f[64][256],used=0,indices[64];
        int size[64]={};
        for(int j=0;j<m;j++){
            if(!q[j].any()||q[j].full())continue;
            indices[used++]=j;
            for(int z=0;z<4;z++){
                U x=q[j].f[z];
                while(x){f[j][size[j]++]=z*64+__builtin_ctzll(x);x&=x-1;}
            }
        }
        std::sort(indices,indices+used,[&](int u,int v){return size[u]<size[v];});
        int count=0;
        for(int block=0;block<stride&&count<k;block++){
            words++;
            U live=(block==stride-1?remainder(programs):~U(0));
            for(int a=0;a<used&&live;a++){
                int id=indices[a];
                U hit=0;
                for(int h=0;h<size[id];h++){
                    hit|=table[f[id][h]*stride+block];
                    unions++;
                    if((hit&live)==live)break;
                }
                live&=hit;
            }
            while(live&&count<k){
                ans[count++]=block*64+__builtin_ctzll(live);
                live&=live-1;
            }
        }
    }
    stats[0]=words;stats[1]=unions;
    return n;
}

