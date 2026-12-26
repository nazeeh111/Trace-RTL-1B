// Construct whole programs. Each move consumes the chosen operands,
// intersects their observable constraints, then exposes a fresh gate.
// Scoring is repeated on the residual relation, without an incumbent.
#include "portfolio.cpp"
#include "cofactor.cpp"
#include "racer_native.cpp"
#include <ctime>
#include <limits>

namespace {
constexpr int METRICS=18;
U64 timer(){
    timespec t{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))return 0;
    return U64(t.tv_sec)*1000000000+t.tv_nsec;
}

struct Support {
    Row row{};
    int set,m;
};

struct Author: Tour {
    int mode,fan,iterate;
    Arena* model;
    bool point;
    U64 begin,allowance;
    Support supports[256];
    int number=0;
    int perm[BOUND][140]{};
    float scores[140],terms[8],obs[WIDTH*140];

    bool expired(){
        if(allowance && timer()-begin>=allowance){
            cutoff=true;stats[12]=1;return true;
        }
        return false;
    }
    // Every feasible restriction is a sound space for search. Here
    // choose only irreducible supports, an incomplete heuristic when a
    // larger support would permit a shorter or cheaper circuit.
    void covers(const Row& r,int m,int bits,int start){
        bool minimal=true;
        int index=0;
        for(int i=0;i<n;i++)if(bits>>i&1){
            Row sub{};
            stats[2]++;
            if(r.shrink(m,index,sub)){
                minimal=false;
                if(i>=start)covers(sub,m-1,bits^(1<<i),i+1);
            }
            index++;
        }
        if(minimal){
            auto& s=supports[number++];
            s.set=bits;s.m=m;s.row=r;
        }
    }
    void order(int t,int m,const Row& r){
        int count=m*(m-1)*5/2;
        int* ids=perm[t];
        for(int i=0;i<count;i++)ids[i]=i;
        if(!mode||(mode==3&&t))return;
        if(!build(m,r.at,obs)){cutoff=true;return;}
        stats[14]+=count;
        if(mode==1){
            for(int i=0;i<count;i++){
                auto f=obs+WIDTH*i;
                float cost=std::min(f[67],f[68])+std::min(f[69],f[70]);
                scores[i]=2*f[6]+f[5]+.4f*f[1]-3*f[2]-2*f[3]-.15f*f[12]-.3f*cost;
            }
        }else{
            model->infer(count/5,obs,scores,terms,point);
            stats[10]++;stats[11]+=count;
        }
        std::sort(ids,ids+count,[&](int a,int b){
            return scores[a]==scores[b]?a<b:scores[a]>scores[b];
        });
    }
    void emit(int t,int m,const Row& r,int remaining){
        if(m<=2){
            d=t;
            terminal(m,r);
            if(full)return;
        }
        int slack=remaining+2-m;
        if(m<2||slack<0||m>8||!remaining||t>=BOUND||expired())return;
        order(t,m,r);
        int used=0;
        const int* live=ids[t];
        int* next=ids[t+1];
        int* op=ops+3*t;
        stats[15]++;
        for(int keep=0;keep<=std::min(2,slack);keep++){
            int start=keep?cache->ends[m][keep-1]:0;
            int size=keep==1?2:1;
            if(start==cache->ends[m][keep])continue;
            for(int i=0;i<m*(m-1)*5/2;i++)for(int side=0;side<size;side++){
                const auto& a=cache->table[m][start+perm[t][i]*size+side];
                int u=live[a.i],v=live[a.j];
                if(t&&op[-3]==u&&op[-2]==v&&op[-1]==a.k)continue;
                if(stats[0]>=cap){cutoff=true;return;}
                if(!(++stats[0]%256)&&expired())return;
                Row sub;
                if(!a.project(r,sub,m))continue;
                stats[1]++;
                for(int h=0;h<a.width-1;h++)next[h]=live[a.old[h]];
                next[a.width-1]=n+t;
                op[0]=u;op[1]=v;op[2]=a.k;
                emit(t+1,a.width,sub,remaining-1);
                if(full||cutoff)return;
                if(++used>=fan){stats[16]++;return;}
            }
        }
    }
    bool write(const Octet* src,int limit){
        begin=timer();
        if(!begin)return false;
        Row r{};
        for(int i=0;i<(1<<n);i++){
            if(!src[i]||src[i]>15)return false;
            r.at[i]=src[i];
        }
        covers(r,n,(1<<n)-1,0);
        if(!number)return false;
        std::sort(supports,supports+number,[](const Support& a,const Support& b){
            return a.m==b.m?a.set<b.set:a.m<b.m;
        });
        stats[17]=number;
        int least=iterate?std::max(0,supports[0].m-2):limit;
        for(int h=least;h<=limit&&!full&&!cutoff;h++){
            stats[8]=h;
            for(int z=0;z<number;z++){
                const auto& s=supports[z];
                if(s.m>h+2)break;
                int m=0;
                for(int i=0;i<n;i++)if(s.set>>i&1)ids[0][m++]=i;
                stats[3]++;
                emit(0,m,s.row,h);
                if(full||cutoff||fan==1)break;
            }
        }
        stats[13]=timer()-begin;
        if(allowance&&stats[13]>=allowance){stats[12]=1;cutoff=true;}
        stats[6]=cutoff?0:count;
        stats[7]=cutoff;
        stats[9]=count;
        return true;
    }
};
}

extern "C" int write_programs(int b,int n,int mode,int fan,int iter,U64 cap,U64 allowance,int width,
                 int point,int size,const float* weights,const Octet* src,const int* limits,int* dst,U64* metrics){
    if(n<2||n>8||b<1||b>1024||mode<0||mode>3||fan<1||fan>560||iter<0||iter>1||
       cap<1||!src||!dst||!limits||!metrics||!weights)return 0;
    static const Precompute table;
    Arena net;
    if(mode>=2){
        if(width<8||width>MAX||size!=2*W+W*width+3*width*width+11*width+9)return 0;
        if(net.load(weights,width)!=weights+size)return 0;
    }
    for(int i=0;i<b;i++){
        if(limits[i]<0||limits[i]>BOUND)return 0;
        Author a{};
        a.n=n;a.cache=&table;a.cap=cap;a.out=dst;a.quota=1;a.extra=0;a.stats=metrics;
        a.model=&net;a.mode=mode;a.fan=fan;a.iterate=iter;a.point=point;a.allowance=allowance;
        std::fill_n(metrics,METRICS,U64(0));
        std::fill_n(dst,CHANNELS,0);
        if(!a.write(src,limits[i]))return 0;
        src+=1<<n;dst+=CHANNELS;metrics+=METRICS;
    }
    return 1;
}
