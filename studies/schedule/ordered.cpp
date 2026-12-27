// Gates that commute can be assigned a canonical topological order by
// a policy fixed before enumeration. Retention is still a search variable.
// Native trial caps stop proposals. They never authorize acceptance.
#include "../expert/lifetime.cpp"
#include <cmath>
#include <ctime>

namespace {
constexpr int CHANNELS=29, METRICS=12;
inline U64 timer(){
    timespec ts{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts))return 0;
    return U64(ts.tv_sec)*1000000000ULL+U64(ts.tv_nsec);
}

struct Domain {
    Row row;
    unsigned set;
    int m;
};
struct Guide {
    const Precompute* tables;
    const float* score;
    const int* lib;
    U64* stats;
    U64 cap,deadline;
    int n,limit,priority,canonical,sweeps,monotone;
    int cheapest,parity;
    int gates[3*BOUND]={};
    int active[BOUND+1][8]={};
    int keys[BOUND]={};
    int root[140]={};
    Domain supports[256];
    int count=0;
    int charge=INT_MAX;
    int* best;
    bool stopped=false;
    int horizon=0;
    int last=-1;
    bool exhausted(){
        if(stats[0]>=cap)return true;
        if(!deadline||(stats[0]&31))return false;
        U64 now=timer();
        if(!now||now>=deadline){
            stats[11]++;
            return true;
        }
        return false;
    }
    int first=-1;

    int primary(int i,int j,int k)const{
        return 5*(i*(2*n-i-1)/2+j-i-1)+k;
    }
    int order(int i,int j,int k)const{
        if(j<n)return root[primary(i,j,k)];
        return 140+(j*16+i)*5+k;
    }
    void ranks(){
        int length=5*n*(n-1)/2;
        int rank[140];
        for(int i=0;i<length;i++)rank[i]=i;
        if(priority){
            float z[140];
            for(int i=0;i<length;i++)
                z[i]=*std::max_element(score+4*i,score+4*i+4);
            std::sort(rank,rank+length,[&](int a,int b){
                return z[a]==z[b]?a<b:z[a]>z[b];
            });
        }
        for(int i=0;i<length;i++)root[rank[i]]=i;
    }
    // Include redundant supports. Discarding an unneeded coordinate
    // can increase the price of realizing the remaining function.
    void domains(int m,unsigned bits,int start,const Row& r){
        if(m<=limit+2)supports[count++]=Domain{r,bits,m};
        int axis=0;
        for(int i=0;i<n;i++)if((bits>>i)&1){
            if(i>=start){
                Row next{};
                if(r.shrink(m,axis,next))domains(m-1,bits^(1u<<i),i+1,next);
                stats[6]++;
            }
            axis++;
        }
    }
    void terminal(int t,int m,const Row& r){
        auto literal=[&](int v){return v<0?v:2*active[t][v>>1]+(v&1);};
        for(int a=-2;a<2*m;a++)for(int b=-2;b<2*m;b++){
            if(m==2&&(a<0||b<0||a/2==b/2))continue;
            if(m==1&&a<0&&b<0)continue;
            bool ok=true;
            for(int x=0;x<(1<<m);x++){
                int p=Enumerator::bit(x,a)+2*Enumerator::bit(x,b);
                if(!(r.at[x]&(1<<p))){ok=false;break;}
            }
            if(!ok)continue;
            int roots[2]={literal(a),literal(b)};
            int out[12];
            Plan plan{n,t,gates,lib,roots,out};
            if(!plan.solve()){stats[11]=2;stopped=true;return;}
            stats[3]++;
            if(out[0]<charge||(out[0]==charge&&best[0]>t)){
                if(charge==INT_MAX){stats[7]=stats[0];best[26]=t;best[27]=out[0];}
                stats[8]=stats[0];stats[9]++;
                charge=out[0];
                best[0]=t;best[1]=charge;
                std::copy_n(gates,3*t,best+2);
                best[23]=roots[0];best[24]=roots[1];best[25]=first;
            }
        }
    }
    static int retirement(const Transition& s){
        if(!s.keep)return 0;
        if(s.keep==2)return 3;
        for(int i=0;i<s.width-1;i++)if(s.old[i]==s.i)return 1;
        return 2;
    }
    bool canonical_move(int t,int j,int key)const{
        if(!canonical||t<=0)return true;
        int first=std::max(0,j-n+1);
        if(canonical==1)first=std::max(first,t-1);
        for(int u=t;u>0;--u){
            if(u<=first)break;
            if(keys[u-1]>key)return false;
        }
        return true;
    }
    int action(int t,const Transition& s)const{
        int i=active[t][s.i],j=active[t][s.j];
        return primary(i,j,s.k)*4+retirement(s);
    }


    void search(int t,int m,const Row& r,int paid,unsigned used){
        if(t==horizon||!sweeps){
            if(m<=2)terminal(t,m,r);
            if(stopped||t==horizon)return;
        }
        int slack=horizon-t+2-m;
        if(slack<0||m<2||t>=BOUND)return;
        // The charge of every instruction and every disjoint mixed-phase
        // primary pair is unavoidable in this particular reduced program.
        int left=sweeps?horizon-t:std::max(1,m-2);
        if(paid+left*cheapest>=charge){stats[4]++;return;}
        int end=tables->ends[m][std::min(monotone?1:2,slack)];
        int* current=active[t],*next=active[t+1],*op=gates+3*t;
        auto table=tables->table[m];
        int perm[560];
        if(!t&&priority){
            float weights[560];
            for(int a=0;a<end;a++){
                perm[a]=a;
                weights[a]=score[action(t,table[a])];
            }
            std::sort(perm,perm+end,[&](int a,int b){
                return weights[a]==weights[b]?a<b:weights[a]>weights[b];
            });
        }
        for(int a=0;a<end;a++){
            const auto& s=table[(!t&&priority)?perm[a]:a];
            int i=current[s.i],j=current[s.j],key=order(i,j,s.k);
            if(!canonical_move(t,j,key)){stats[5]++;continue;}
            if(exhausted()){stopped=true;return;}
            ++stats[0];
            int q=paid+(s.k==4?parity:cheapest);
            unsigned mask=used;
            if(j<n&&(s.k==1||s.k==2)){
                unsigned pair=(1u<<i)|(1u<<j);
                if(!(pair&mask)){q+=lib[0];mask|=pair;}
            }
            int lower=sweeps?horizon-t-1:std::max(0,int(s.width)-2);
            if(q+lower*cheapest>=charge){stats[4]++;continue;}
            Row child;
            if(!s.project(r,child,m))continue;
            stats[1]++;
            for(int x=0;x<s.width-1;x++)next[x]=current[s.old[x]];
            next[s.width-1]=n+t;
            op[0]=i;op[1]=j;op[2]=s.k;
            keys[t]=key;
            if(!t)first=action(t,s);
            search(t+1,s.width,child,q,mask);
            if(stopped)return;
        }
    }
    bool run(const Octet* data){
        std::fill_n(stats,METRICS,U64(0));
        std::fill_n(best,CHANNELS,-1);
        for(int i=0;i<10*n*(n-1);i++)if(!std::isfinite(score[i]))return false;
        Row r{};
        for(int i=0;i<(1<<n);i++){
            if(!data[i]||data[i]>15)return false;
            r.at[i]=data[i];
        }
        domains(n,(1u<<n)-1,0,r);
        std::sort(supports,supports+count,[](const Domain& a,const Domain& b){
            return std::tie(a.m,a.set)<std::tie(b.m,b.set);
        });
        ranks();
        for(horizon=sweeps?0:limit;horizon<=limit;horizon++){
            if(horizon*cheapest>=charge&&sweeps){last=limit;break;}
            for(int i=0;i<count;i++){
                auto& s=supports[i];
                if(s.m>horizon+2)break;
                if(sweeps&&horizon&&s.m<2)continue;
                stats[2]++;
                int c=0;
                for(int j=0;j<n;j++)if((s.set>>j)&1)active[0][c++]=j;
                first=-1;
                search(0,s.m,s.row,0,0);
                if(stopped)break;
            }
            if(stopped)break;
            last=horizon;
        }
        stats[10]=stopped;
        best[28]=last;
        return stats[11]<=1;
    }
};
}

extern "C" int scheduled_v2(int size,int n,int limit,int priority,int canonical,int sweeps,
        int monotone,U64 cap,U64 allowance,const Octet* data,const float* scores,const int* lib,int* out,U64* ledger){
    if(size<1||size>1024||n<2||n>8||limit<0||limit>7||canonical<0||canonical>2||
       !data||!scores||!lib||!out||!ledger||!cap)return 0;
    for(int k=0;k<7;k++)if(lib[k]<1||lib[k]>8)return 0;
    int low=*std::min_element(lib+1,lib+7);
    static const Precompute tables;
    for(int row=0;row<size;row++){
        Guide job{};
        job.tables=&tables;job.score=scores;job.lib=lib;job.stats=ledger;job.cap=cap;
        if(allowance){
            U64 stamp=timer();
            if(!stamp||allowance>1000000000000ULL)return 0;
            job.deadline=stamp+allowance;
        }else job.deadline=0;
        job.n=n;job.limit=limit;job.priority=priority;job.canonical=canonical;
        job.sweeps=sweeps;job.monotone=monotone;
        job.cheapest=low;job.parity=std::min(lib[5],lib[6]);job.best=out;
        if(!job.run(data))return 0;
        out+=CHANNELS;ledger+=METRICS;data+=(1<<n);scores+=10*n*(n-1);
    }
    return 1;
}
