// Enumerate complete, reduced two-output programs. A joint action records
// a signed gate and which of its operands must survive its first use.
// The two teachers differ only in the order of the optimization criteria.
// Never use a partly explored layer for training.
#include "lifetime.cpp"

namespace {
struct Candidate {
    int cost=INT_MAX;
    int gates=-1;
    int data[3*BOUND+2]={};
    Octet actions[560]={};
};

struct Alternatives {
    const Precompute* shared;
    const int *lib;
    int n,low,parity;
    U64 cap,extension;
    U64 *stats;
    int ops[3*BOUND]={},ids[BOUND+1][8]={};
    int d=0;
    bool cut=false;
    Candidate winner{},layer{};

    void record(int a,int b){
        int roots[2]={a,b},out[12];
        ++stats[3];
        Plan plan{n,d,ops,lib,roots,out};
        if(!plan.solve()){cut=true;return;}
        if(out[0]>layer.cost || out[0]>=winner.cost)return;
        if(out[0]<layer.cost){
            layer.cost=out[0];layer.gates=d;
            std::copy_n(ops,3*d,layer.data);
            layer.data[21]=a;layer.data[22]=b;
            std::fill_n(layer.actions,560,Octet(0));
        }
        // Any primary-only gate can be the first instruction. Its inputs
        // survive exactly when they have further consumers (including pins).
        int uses[15]={};
        for(int j:roots)if(j>=0)uses[j>>1]++;
        for(int t=0;t<d;t++){
            ++uses[ops[3*t]];++uses[ops[3*t+1]];
        }
        for(int t=0;t<d;t++){
            int i=ops[3*t],j=ops[3*t+1],k=ops[3*t+2];
            if(j>=n)continue;
            int pos=5*(i*(2*n-i-1)/2+j-i-1)+k;
            int keep=(uses[i]>1)+2*(uses[j]>1);
            layer.actions[4*pos+keep]=1;
        }
    }

    void finish(int m,const Row& r){
        if(m>2)return;
        auto literal=[&](int x){return x<0?x:2*ids[d][x>>1]+(x&1);};
        for(int a=-2;a<2*m;a++)for(int b=-2;b<2*m;b++){
            if(m==2&&(a<0||b<0||a/2==b/2))continue;
            if(m==1&&a<0&&b<0)continue;
            bool ok=true;
            for(int x=0;x<(1<<m);x++){
                int index=Enumerator::bit(x,a)+2*Enumerator::bit(x,b);
                if(!(r.at[x]&(1<<index))){ok=false;break;}
            }
            if(ok)record(literal(a),literal(b));
        }
    }

    void visit(int t,int m,const Row& r,int bound,unsigned covered){
        if(t==d){finish(m,r);return;}
        int slack=d-t+2-m;
        if(m<2||slack<0||m>8||t<0||t>=BOUND)return;
        auto current=ids[t],next=ids[t+1],op=ops+3*t;
        int end=shared->ends[m][std::min(slack,2)];
        for(int jx=0;jx<end;jx++){
            const auto& step=shared->table[m][jx];
            int i=current[step.i],j=current[step.j];
            // Adjacent independent instructions admit a sorted order.
            if(t&&j<n+t-1&&std::tie(i,j,step.k)<=std::tie(op[-3],op[-2],op[-1]))continue;
            if(++stats[0]>cap){cut=true;return;}
            int q=bound+(step.k==4?parity-low:0);
            unsigned used=covered;
            if(j<n&&(step.k==1||step.k==2)){
                // A mixed-polarity AND on two primaries needs at least
                // one inverter on those pins, also under De Morgan.
                // Disjoint pairs give an additive lower bound.
                unsigned pair=(1u<<i)|(1u<<j);
                if(!(pair&used)){q+=lib[0];used|=pair;}
            }
            if(q>layer.cost||q>=winner.cost){++stats[4];continue;}
            Row child;
            if(!step.project(r,child,m))continue;
            ++stats[1];
            for(int y=0;y<step.width-1;y++)next[y]=current[step.old[y]];
            next[step.width-1]=n+t;
            op[0]=i;op[1]=j;op[2]=step.k;
            visit(t+1,step.width,child,q,used);
            if(cut)return;
        }
    }

    void supports(int m,unsigned bits,int begin,const Row& r){
        if(m<=d+2&&(!d||m>=2)){
            int size=0;
            for(int i=0;i<n;i++)if((bits>>i)&1)ids[0][size++]=i;
            ++stats[2];
            visit(0,m,r,low*d,0);
            if(cut)return;
        }
        if((d&&m<=2)||m<1)return;
        int j=0;
        for(int i=0;i<n;i++)if((bits>>i)&1){
            if(i>=begin){
                Row sub;
                if(r.shrink(m,j,sub)){
                    supports(m-1,bits^(1u<<i),i+1,sub);
                    if(cut)return;
                }
            }
            j++;
        }
    }

    int solve(const Octet* input,int limit,int* status,Octet* mask){
        Row r;
        int count=10*n*(n-1);
        std::fill_n(mask,count,Octet(0));
        std::fill_n(status,29,-1);
        std::fill_n(stats,6,U64(0));
        for(int i=0;i<(1<<n);i++){
            if(input[i]<1||input[i]>15)return 0;
            r.at[i]=input[i];
        }
        for(d=0;d<=limit;d++){
            if(d*low>=winner.cost){status[4]=limit;break;}
            layer=Candidate{};
            supports(n,(1u<<n)-1,0,r);
            if(cut)break;
            status[4]=d;
            if(layer.cost>=winner.cost)continue;
            if(winner.gates<0){
                status[0]=d;status[1]=layer.cost;
                std::copy_n(layer.actions,count,mask);
                stats[5]=stats[0];
                cap=stats[0]+extension;
            }
            winner=layer;
        }
        status[5]=cut;
        if(winner.gates>=0){
            status[2]=winner.gates;status[3]=winner.cost;
            std::copy_n(winner.data,23,status+6);
            for(int j=0;j<count;j++)mask[j]|=2*winner.actions[j];
        }
        return 1;
    }
};
}

extern "C" int alternative_frontier(int b,int n,int limit,U64 cap,U64 extension,
        const Octet* rows,const int* lib,int* status,Octet* mask,U64* stats){
    if(b<1||b>1024||n<2||n>8||limit<0||limit>7||!cap||cap>(1ULL<<48)||
       extension>(1ULL<<48)||!rows||!lib||!status||!mask||!stats)return 0;
    for(int k=0;k<7;k++)if(lib[k]<=0||lib[k]>8)return 0;
    int low=*std::min_element(lib+1,lib+7),parity=std::min(lib[5],lib[6]);
    static const Precompute tables;
    for(int i=0;i<b;i++){
        Alternatives a{&tables,lib,n,low,parity,cap,extension,stats};
        if(!a.solve(rows,limit,status,mask))return 0;
        rows+=1<<n;status+=29;mask+=10*n*(n-1);stats+=6;
    }
    return 1;
}
