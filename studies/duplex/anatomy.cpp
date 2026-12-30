// Static first-edit features. Price thresholds over operation sets are
// external. The graph attributes here look at dependency, sharing and
// release effects. Nothing in this file expands the second neighborhood.
#include "spectrum.cpp"
namespace {
int pop(U v){return __builtin_popcountll(v);}
U bit(int x){return U(1)<<x;}
constexpr int channels=32;
struct Anatomy {
    U cone[H]={},routes[H]={};
    int uses[H]={},age[H]={},cost[H]={};
    int descend(const Net& a,int stop)const{
        // Charge of *all* logic paid for exclusively by the stopped wire.
        U live=bit(a.roots[0]/2)|bit(a.roots[1]/2);
        int savings=0;
        for(int j=a.n-1;j>=0;j--){
            int i=j+a.start();
            Gate e=a.g[j];
            if(i!=stop&&(live&bit(i)))live|=bit(e.a/2)|bit(e.b/2)|bit(e.c/2);
            else savings+=charges[e.k];
        }
        return savings;
    }
    void extract(const Net& a,float* x,float* nodes){
        int f=a.start(),l=f+a.n;
        U pin=bit(f)-16;
        for(int j=0;j<f;j++)cone[j]=bit(j);
        for(int i=f;i<l;i++){
            Gate e=a.g[i-f];
            int b=e.a/2,c=e.b/2,d=e.c/2;
            uses[b]++;uses[c]++;if(e.k==2)uses[d]++;
            cone[i]=bit(i)|cone[b]|cone[c]|cone[d];
            age[i]=delay[e.k]+std::max({age[b],age[c],age[d]});
            cost[i]=charges[e.k];
        }
        for(int j=0;j<2;j++){
            int k=a.roots[j]/2;
            uses[k]++;
            routes[k]|=bit(j);
        }
        for(int i=l-1;i>=f;i--){
            Gate e=a.g[i-f];
            routes[e.a/2]|=routes[i];
            routes[e.b/2]|=routes[i];
            if(e.k==2)routes[e.c/2]|=routes[i];
        }
        int idx=0,sum=0,axis=0;
        std::fill(x,x+channels,0.f);
        for(int i=f;i<l;i++){
            Gate e=a.g[i-f];
            int b=e.a/2,c=e.b/2;
            int level=pop(cone[i]&14),controls=pop(cone[i]&pin);
            bool shared=routes[i]==3;
            bool redundant=(cone[b]&cone[c]&~U(1))!=0;
            x[e.k]++;
            x[3+level]++;
            x[7+routes[i]]++;
            x[11]+=controls==1;
            x[12]+=controls==0;
            x[13]+=controls>=3;
            x[14]+=uses[i]>1;
            x[15]+=redundant;
            x[16]+=redundant&&shared;
            x[17]+=shared&&level==2&&controls>0;
            x[18]+=(cone[i]&8)&&controls;
            x[19]+=pop(cone[i]>>f);
            x[20]+=controls;
            x[21]+=level&&controls&&(age[b]==0||age[c]==0);
            x[22]+=level&&(cone[i]&8)==0&&controls;
            x[23]+=level==3&&shared;
            x[24]+=level==0&&controls>=2;
            x[25]+=pop(cone[b]&cone[c]&pin);
            x[26]+=pop((cone[b]^cone[c])&pin);
            if(nodes){
                int vis=descend(a,i);
                float* p=nodes+(i-f)*channels;
                p[e.k]=1;p[3+routes[i]]=1;
                p[7]=age[i];p[8]=level;p[9]=controls;p[10]=uses[i];
                p[11]=redundant;p[12]=vis;p[13]=cone[i]&8?1:0;
                p[14]=pop(cone[i]>>f);
                p[15]=pop((cone[b]|cone[c])&pin);
                p[16]=pop(cone[b]&cone[c]&pin);
                p[17]=pop((cone[b]^cone[c])&14);
                p[18]=std::min(age[b],age[c]);p[19]=std::max(age[b],age[c]);
                p[20]=std::min(uses[b],uses[c]);p[21]=std::max(uses[b],uses[c]);
                p[22]=std::abs(cost[b]-cost[c]);p[23]=std::min(cost[b],cost[c]);
                p[24]=int(b<4)+int(c<4);p[25]=int(b<f)+int(c<f);
                p[26]=int(b==3)+int(c==3);
                p[27]=a.roots[0]/2==i;
                p[28]=a.roots[1]/2==i;
                p[29]=(e.a%2)+(e.b%2)+(e.c%2);
                p[30]=level>0&&controls==0;
                p[31]=1;
            }
        }
        for(int i=4;i<f;i++){
            x[27]+=uses[i]==1;
            x[28]+=routes[i]==3;
            if(uses[i]>idx)idx=uses[i];
            sum+=uses[i];
        }
        for(int i=1;i<=3;i++)axis+=uses[i];
        x[29]=idx;x[30]=sum;x[31]=axis;
    }
};
}
extern "C" int anatomy(int n,const B* words,float* pooled,float* nodes){
    if(n<=0)return 0;
    if(nodes)std::fill(nodes,nodes+size_t(n)*channels*K,0.f);
    for(int i=0;i<n;i++){
        Net a;
        if(!a.load(words+i*SIZE))return 0;
        Anatomy data;
        data.extract(a,pooled+channels*i,nodes?nodes+i*channels*K:nullptr);
    }
    return n;
}
