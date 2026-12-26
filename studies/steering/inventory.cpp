// Group occurrences by local cut function, polarity demand, and sharing.
// No placement, library mapping, design name or technology label is read.
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>

extern "C" int inventory(int n,int data,int m,int o,const int* gates,const int* outputs,
                         int bands,int fields,float* rows,float* context) {
    if(n<1||data<1||data>=n||m<0||n+m>=200000||o<1||o>512||
        !gates||!outputs||!rows||!context||bands!=48||fields!=16)return 0;
    std::fill(rows,rows+fields*bands,0.f);
    std::fill(context,context+16,0.f);
    const int total=n+m+1;
    struct Site{
        int a=-1,b=-1,fan=0,phase=0,depth=0,down=0,pattern=0;
        int seq=0,select=0,port=0;
        float time=0;
        bool ctrl=false,inside=false;
    };
    std::vector<Site> z(total);
    for(int i=0;i<=n;i++)z[i].ctrl=i==0||i>data;
    auto use=[&](int k,int top) {
        if(k<0||k>=2*top)return false;
        auto& r=z[k>>1];
        r.fan++;
        r.phase|=1<<(k&1);
        return true;
    };
    int greatest=0;
    for(int i=n+1;i<total;i++){
        Site& root=z[i];
        int a=root.a=gates[2*(i-n-1)],b=root.b=gates[2*(i-n-1)+1];
        if(!use(a,i)||!use(b,i))return 0;
        const Site &left=z[a>>1],&right=z[b>>1];
        root.ctrl=left.ctrl&&right.ctrl;
        root.depth=std::max(left.depth,right.depth)+1;
        root.seq=std::max((a&1)?0:left.seq,(b&1)?0:right.seq)+1;
        greatest=std::max(greatest,root.depth);
    }
    for(int i=0;i<o;i++){
        int sig=outputs[i];
        if(!use(sig,total))return 0;
        z[sig>>1].port++;
    }
    for(int i=total-1;i>n;i--){
        Site& r=z[i];
        Site &x=z[r.a>>1],&y=z[r.b>>1];
        x.down=std::max(x.down,r.down+1);
        y.down=std::max(y.down,r.down+1);
        if(r.inside)continue;
        int inv=(r.a&1)+(r.b&1);
        int flex=(x.a>=0&&x.fan==1)+(y.a>=0&&y.fan==1);
        r.pattern=inv*3+flex;
        if(inv!=2||x.a<0||y.a<0)continue;
        int match=0,s=0;
        for(int p:{x.a,x.b})for(int q:{y.a,y.b})if((p^q)==1){match++;s=p>>1;}
        if(match){
            r.pattern=match==2?11:(flex==2?10:9);
            r.select=s;
            if(flex==2)x.inside=y.inside=true;
        }
    }
    float base=0;
    for(int i=1;i<total;i++){
        const Site& r=z[i];
        context[0]=float(m);context[1]=float(n);context[2]=float(o);
        context[3]=float(n-data);context[4]=float(greatest);
        context[5]=std::max(context[5],float(r.fan));
        context[6]+=std::max(0,r.fan-4);
        if(!r.fan)continue;
        if(i<=n){context[7]+=r.phase==3;continue;}
        Site &x=z[r.a>>1],&y=z[r.b>>1];
        float delay=std::log1p(float(r.fan))*.5f+1.f;
        z[i].time=delay+std::max(x.time,y.time);
        context[8]=std::max(context[8],r.time);
        context[9]+=r.pattern>=9;
        context[10]+=r.ctrl;
        context[11]+=r.inside;
        context[12]+=r.phase==3;
        context[13]+=r.fan>1;
        context[14]=std::max(context[14],float(r.seq));
        if(r.inside)continue;
        int addr=r.pattern+12*(r.ctrl?1:0)+24*(r.fan>1);
        if(addr<0||addr>=bands)return 0;
        float* f=rows+addr*fields;
        f[0]+=1;f[1]+=r.fan;
        f[2]+=r.phase==2;f[3]+=r.phase==3;
        f[4]+=r.depth;f[5]+=r.down;
        f[6]+=r.depth+r.down==greatest;
        f[7]+=std::abs(x.depth-y.depth);
        f[8]+=std::min(x.fan,y.fan);
        f[9]+=std::max(x.fan,y.fan);
        f[10]+=r.port!=0;
        f[11]+=r.seq;
        f[12]+=x.ctrl!=y.ctrl;
        f[13]+=r.time;
        f[14]+=std::log1p(float(z[r.select].fan));
        f[15]=std::max(f[15],float(r.fan));
        base+=r.pattern>=10?7:3;
    }
    context[15]=base;
    return 1;
}
