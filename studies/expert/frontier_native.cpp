// Project a relation onto arbitrary live columns. The input rows may
// be sparse and the columns correlated. Keep the entire joint domain.
#include "cofactor.cpp"
#include <cstring>

namespace {
using Byte=unsigned char;
constexpr int MAXN=12, EXTRA=16;

struct Domain{
    Byte table[1<<MAXN];
    int values[256];
    int size=0;

    bool read(int n,int words,const Word* data){
        std::memset(table,15,1<<n);
        for(int j=0;j<words;j++)for(int bit=0;bit<64;bit++){
            int codes=0;
            for(int o=0;o<4;o++)codes|=int((data[words*o+j]>>bit)&1)<<o;
            if(!codes)continue;
            int label=0;
            for(int i=0;i<n;i++)label|=int((data[(i+4)*words+j]>>bit)&1)<<i;
            if(table[label]==15&&codes!=15)values[size++]=label;
            if(!(table[label]&=codes))return false;
        }
        return true;
    }
    bool sufficient(int m,int n)const{
        Byte part[1<<MAXN];
        std::memset(part,15,1<<n);
        for(int i=0;i<size;i++){
            int k=values[i];
            if(!(part[k&m]&=table[k]))return false;
        }
        return true;
    }
    // Any superset of a sufficient subset is sufficient. A failed
    // deletion can never become feasible after deleting more columns.
    void subsets(int bits,int lo,int n,Byte* out)const{
        bool minimal=true;
        for(int i=0;i<n;i++)if((bits>>i)&1){
            int z=bits^(1<<i);
            if(!sufficient(z,n))continue;
            minimal=false;
            if(i>=lo)subsets(z,i+1,n,out);
        }
        if(minimal)out[bits]=1;
    }
};

struct Sums{
    int total=0,fail=0,single=0,amount=0,coupled=0;
    int count0=0,count1=0,pure=0;
    void push(int d,int val){
        if(d==15)return;
        total++;
        amount+=count(d);
        fail+=d==0;
        single+=count(d)==1;
        bool f=(d&5)&&(d&10),s=(d&3)&&(d&12);
        coupled+=bool(d)&&count(d)<(int(1+f)*int(1+s));
        pure+=count(d)==2&&!f;
        count0+=val==0;
        count1+=val==1;
    }
    void write(float* row,int h,int k,int n,int size){
        float q=1.f/std::max(total,1);
        row[0]=fail==0;row[1]=fail*q;
        row[2]=total/float(std::max(size,1));
        row[3]=single*q;
        row[4]=amount*q/4;
        row[5]=coupled*q;
        row[6]=pure*q;
        row[7]=std::min(count0,count1)*q;
        row[8]=n*.125f;
        row[9]=k==4;
        row[10]=k==4?0:count(k);
        row[11]=count(h);
        row[12]=h==0;
        row[13]=h==3;
        row[14]=k==4?0:count(h&k);
        row[15]=std::min(1.f,size/float(1<<n));
    }
};

// For each pair the four cofactor domains are the only data needed to
// price the information loss of every signed binary gate. An unreachable
// code contributes the unrestricted set 15 in the intersections below.
void evaluate(const Domain& d,int n,float* out){
    int centers[256],mark[1<<MAXN]={};
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
        int amt=0,l=1<<i,r=1<<j;
        for(int a=0;a<d.size;a++){
            int x=d.values[a]&~(l|r);
            if(mark[x]!=(l|r)){centers[amt++]=x;mark[x]=l|r;}
        }
        Sums ag[5][4]{};
        for(int a=0;a<amt;a++){
            int base=centers[a];
            int s[4]={d.table[base],d.table[base|l],d.table[base|r],d.table[base|r|l]};
            for(int k=0;k<4;k++){
                int x=s[k],u=s[k^1],v=s[k^2],w=s[k^3];
                ag[k][0].push(x&u&v,0);
                ag[k][1].push(x&v,0);ag[k][1].push(u,0);
                ag[k][2].push(x&u,0);ag[k][2].push(v,0);
                ag[k][3].push(x,0);ag[k][3].push(u,0);ag[k][3].push(v,0);
                for(int h=0;h<4;h++)ag[k][h].push(w,1);
            }
            ag[4][0].push(s[0]&s[3],0);ag[4][0].push(s[1]&s[2],1);
            for(int h=1;h<4;h++){
                for(int t=0;t<4;t++)ag[4][h].push(s[t],t==1||t==2);
            }
        }
        for(int k=0;k<5;k++)for(int h=0;h<4;h++,out+=EXTRA)
            ag[k][h].write(out,h,k,n,d.size);
    }
}
}

extern "C" int supports_frontier(int b,int n,int words,const Word* data,Byte* sets){
    if(!sets||!data||b<1||b>512||n<2||n>MAXN||words<1||words>4)return 0;
    for(int t=0;t<b;t++){
        Domain d;
        if(!d.read(n,words,data))return 0;
        std::memset(sets,0,1<<n);
        d.subsets((1<<n)-1,0,n,sets);
        sets+=1<<n;
        data+=words*(n+4);
    }
    return 1;
}

extern "C" int frontier_features(int b,int n,int words,const Word* data,
                                 float* gates,float* retain,int dim,int other){
    if(!data||!gates||!retain||b<1||b>512||n<2||n>MAXN||
       words<1||words>4||dim!=WIDTH||other!=EXTRA)return 0;
    int actions=n*(n-1)*5/2;
    for(int t=0;t<b;t++){
        Domain d;
        if(!d.read(n,words,data))return 0;
        // The cofactor embedding is exact on the training domain.
        // On wider frontiers we keep the retention statistics only.
        if(n<=8){
            if(!build(n,d.table,gates))return 0;
        }else std::fill_n(gates,actions*WIDTH,0.f);
        evaluate(d,n,retain);
        gates+=actions*WIDTH;
        retain+=actions*4*EXTRA;
        data+=words*(n+4);
    }
    return 1;
}
