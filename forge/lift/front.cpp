// Enumerate inverse images of all admissible shared-datapath instructions.
// Every selected path is reconstructed and rechecked by a separate Python solver.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
using namespace std;
namespace {
using U=uint32_t;
using L=uint64_t;
constexpr int MAX=32, NC=32, WIDTH=48;
int pop(U x){return __builtin_popcount(x);}
struct Cube {
    U p,n;
    L key() const {return (L(n)<<32)|p;}
    bool sub(Cube b) const {return !(p&~b.p)&&!(n&~b.n);}
    bool ok(U x) const {return !(p&~x)&&!(n&x);}
    int distance(U x) const {return pop((p&~x)|(n&x));}
};
struct Row {
    Cube cubes[NC];
    int len;
    int diff(U a) const {
        int best=33;
        for(int j=0;j<len;j++)best=min(best,cubes[j].distance(a));
        return best;
    }
    bool admit(Cube x) {
        for(int j=0;j<len;j++)if(cubes[j].sub(x))return true;
        for(int j=0;j<len;){
            if(x.sub(cubes[j]))cubes[j]=cubes[--len];
            else j++;
        }
        if(len==NC)return false;
        cubes[len++]=x;
        return true;
    }
};
U plane(U bin,U x,U m) {return ((bin&1)?(m^x):0)|((bin&2)?x:0);}
L mix(L v){
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
    v=(v^(v>>27))*0x94d049bb133111ebULL;
    return v^(v>>31);
}
L fingerprint(Row *a,int n) {
    L hash=371;
    for(int k=0;k<n;k++){
        L one=0;
        for(int j=0;j<a[k].len;j++)one+=mix(a[k].cubes[j].key()+192349);
        hash=mix(hash+one);
    }
    return hash;
}

struct Stat {
    float sum=0,lo=1e6,hi=-1e6;
    void add(float value){sum+=value;lo=min(lo,value);hi=max(hi,value);}
    void put(float *x,int denom) const { x[0]=sum/denom;x[1]=lo;x[2]=hi; }
};
bool terminal(Row *r,int m,U z){
    for(int i=0;i<m;i++)if(r[i].diff(z))return false;
    return true;
}
bool solved(Row *r,int m,const U *list,int n,U mask) {
    bool scalar=true;
    for(int k=0;k<m;k++){
        if(r[k].diff(0)&&r[k].diff(mask)){scalar=false;break;}
    }
    if(scalar)return true;
    for(int j=0;j<n;j++)
        if(terminal(r,m,list[j])||terminal(r,m,mask^list[j]))return true;
    return false;
}
void describe(Row *r,int m,const U *list,int n,U mask,float *f){
    float size=pop(mask);
    Stat dist,uniform,forced,possible,polarity,clause;
    Stat fit[4];
    float zeros=0,independent=0,active=0,complements=0;
    int residual[MAX];
    for(int k=0;k<m;k++){
        int a=r[k].diff(0),b=r[k].diff(mask);
        zeros+=(!a||!b);uniform.add(min(a,b)/size);polarity.add(abs(a-b)/size);
        int lo=99,hi=-1;
        for(int i=0;i<r[k].len;i++){
            int w=pop(r[k].cubes[i].p|r[k].cubes[i].n);
            lo=min(lo,w);hi=max(hi,w);
        }
        forced.add(lo/size);possible.add(hi/size);
        active+=lo!=0;
        clause.add(log2f(r[k].len)/5);
        residual[k]=min(a,b);
    }
    for(int j=0;j<n;j++){
        int spike1=0,spike2=0,cost=0,reverse=0,hits=0,remainder=0;
        for(int i=0;i<m;i++){
            int a=r[i].diff(list[j]),b=r[i].diff(mask^list[j]);
            cost+=a;reverse+=b;
            spike1+=!a;spike2+=!b;
            hits+=!a||!b;
            remainder+=min(a,b);
            residual[i]=min(residual[i],min(a,b));
        }
        fit[0].add(min(cost,reverse)/(size*m));
        fit[1].add(max(spike1,spike2)/float(m));
        fit[2].add(hits/float(m));
        fit[3].add(remainder/(size*m));
    }
    for(int i=0;i<m;i++){
        dist.add(residual[i]/size);
        independent+=!residual[i];
    }
    Stat conflicts;
    int pairs=0,conflict=0,opposite=0;
    for(int i=0;i<m;i++) {
        int cnt=0;
        for(int j=0;j<m;j++)if(j!=i){
            pairs++;
            bool incompatible=true,contrary=true;
            for(int a=0;a<r[i].len&&(incompatible||contrary);a++)for(int b=0;b<r[j].len;b++){
                auto x=r[i].cubes[a],y=r[j].cubes[b];
                if(!(x.p&y.n)&&!(x.n&y.p))incompatible=false;
                if(!(x.p&y.p)&&!(x.n&y.n))contrary=false;
            }
            if(incompatible){cnt++;conflict++;}
            if(contrary)opposite++;
        }
        conflicts.add(cnt/float(max(1,m-1)));
    }
    Stat* items[]={&dist,&uniform,&forced,&possible,&polarity,&clause,&conflicts};
    for(int i=0;i<7;i++)items[i]->put(f+3*i,m);
    for(int i=0;i<4;i++)fit[i].put(f+21+3*i,n);
    f[33]=zeros/m;f[34]=independent/m;f[35]=active/m;
    f[36]=log2f(size)/5;f[37]=m/12.f;f[38]=n/12.f;
    f[39]=conflict/float(max(1,pairs));f[40]=opposite/float(max(1,pairs));
    f[41]=log2f(1+conflict)/8;f[42]=log2f(1+active)/4;
    f[43]=fit[0].lo*size;f[44]=dist.hi*size;
    f[45]=(1-fit[1].hi)*m;f[46]=(1-zeros/m)*m;f[47]=(1-independent/m)*m;
}
}
// input state layout [mode][length, packed_cube...]. action fields are
// divisor, instruction membership bitset and integer cost.
extern "C" int expand(int m,int n,U mask,int na,const U *xs,const U *act,const L *state,
                      L *ids,float *feat,int *labels,int ceiling){
    if(!mask||m<1||m>MAX||n<1||n>MAX||na<0||na>16384)return -1;
    Row parent[MAX],next[MAX];
    for(int i=0;i<m;i++){
        auto arr=state+i*(NC+1);
        if(!arr[0]||arr[0]>NC)return -2;
        auto& row=parent[i];row.len=int(arr[0]);
        for(int j=0;j<row.len;j++){
            L z=arr[j+1];row.cubes[j]={U(z),U(z>>32)};
        }
    }
    L before=fingerprint(parent,m);
    int count=0;
    describe(parent,m,xs,n,mask,feat);
    for(int a=0;a<na;a++){
        int idx=act[3*a],cost=act[3*a+2];
        if(idx<0||idx>=n)return -3;
        if(cost>ceiling)continue;
        U x=xs[idx],family=act[3*a+1];
        U off[16],on[16];
        int cardinal=0;
        for(U t=family&65535;t;t&=t-1){
            int k=__builtin_ctz(t);
            off[cardinal]=plane(k,x,mask);
            on[cardinal++]=plane(k>>2,x,mask);
        }
        bool valid=true;
        for(int i=0;i<m;i++){
            auto& r=parent[i];auto& z=next[i];z.len=0;
            for(int j=0;j<r.len&&valid;j++){
                auto q=r.cubes[j];
                for(int t=0;t<cardinal;t++){
                    U p=(q.p&~off[t])|(q.n&off[t]);
                    U neg=(q.p&~on[t])|(q.n&on[t]);
                    if((p&neg)==0&&!z.admit({p,neg})){valid=false;break;}
                }
            }
            if(!valid||!z.len){valid=false;break;}
        }
        if(!valid)continue;
        L stamp=fingerprint(next,m);
        if(stamp==before)continue;
        bool hit=solved(next,m,xs,n,mask);
        if(!hit&&cost+10>ceiling)continue;
        labels[count*2]=a;
        labels[count*2+1]=hit;
        ids[count]=stamp;
        if(!hit)describe(next,m,xs,n,mask,feat+(count+1)*WIDTH);
        count++;
    }
    return count;
}
