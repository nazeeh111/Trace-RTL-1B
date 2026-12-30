// Approximate Liberty cover for a single AIG. No external mapper is called.
// Enumerate four-leaf cuts and input phases. Track area flow and timing
// to select a cover, count actual references, then propagate rise and fall
// slews on that cover. Export numeric features only. A predicted timing
// margin never replaces a timing check.
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>

namespace {
constexpr int MAXCUT=24, K=4, MAXCELL=22, B=12, FEATURES=20+MAXCELL*B;
using std::max; using std::min;
using Pins=std::array<int,K>;

struct Arc {
    float x[7],y[7],t[49],slew[49];
    bool valid;
    void read(const float *&src) {
        valid=src[0]>0;
        std::copy_n(src,7,x);src+=7;
        std::copy_n(src,7,y);src+=7;
        std::copy_n(src,49,t);src+=49;
        std::copy_n(src,49,slew);src+=49;
    }
    static int lower(const float *a,float v){
        int i=0;
        while(i<5&&v>a[i+1])++i;
        return i;
    }
    std::array<float,2> get(float tr,float load)const{
        int i=lower(x,tr),j=lower(y,load);
        float a=(max(x[0],tr)-x[i])/(x[i+1]-x[i]);
        float b=(max(y[0],load)-y[j])/(y[j+1]-y[j]);
        auto interp=[&](const float *v) {
            const float *p=v+7*i+j;
            float l=p[0]+b*(p[1]-p[0]);
            float h=p[7]+b*(p[8]-p[7]);
            return max(0.0f,l+a*(h-l));
        };
        return {interp(t),interp(slew)};
    }
};

struct Cell {
    int n,truth;
    float area,cap[K],flat[K];
    Arc ab[K][2][2];
    void read(const float *&src){
        n=int(src[0]);truth=int(src[1]);area=src[2];src+=3;
        std::copy_n(src,K,cap);src+=K;
        for(int pin=0;pin<K;pin++){
            float delay=0;
            for(auto &row:ab[pin])for(Arc &a:row){
                a.read(src);
                if(a.valid)delay=max(delay,a.get(.04f,3.2f)[0]);
            }
            flat[pin]=delay;
        }
    }
};

struct Match {
    int model;
    Pins order; // In cell pin order. 2*j selects the j-th sorted leaf.
};

Cell cell[MAXCELL];
std::vector<Match> hits[K+1][65536];
int inv=-1;

int encode(const Cell &c,const Pins &perm,int phase) {
    int table=0;
    for(int m=0;m<(1<<c.n);++m){
        int in=0;
        for(int j=0;j<c.n;++j)
            in|=(((m^phase)>>perm[j])&1)<<j;
        table|=((c.truth>>in)&1)<<m;
    }
    return table;
}

void populate(int t){
    const auto &c=cell[t];
    if(c.n==1){inv=t;return;}
    int n=c.n;
    Pins ix={0,1,2,3};
    do{
        for(int m=0;m<(1<<n);++m){
            auto &list=hits[n][encode(c,ix,m)];
            // Equal inputs of a symmetric gate have slightly different
            // pin delays. Keep one representative per Boolean symmetry.
            bool seen=false;
            for(const auto &v:list)if(v.model==t){
                int a=0;
                for(int j=0;j<n;j++)a|=(v.order[j]&1)<<(v.order[j]>>1);
                if(a==m){seen=true;break;}
            }
            if(seen)continue;
            Match u{t,{}};
            for(int j=0;j<n;j++)u.order[j]=2*ix[j]+((m>>ix[j])&1);
            list.push_back(u);
        }
    }while(std::next_permutation(ix.begin(),ix.begin()+n));
}

struct Cut {
    Pins leaf{};
    int n=0, tt=0;
    int lift(const Cut &c)const{
        if(c.n==n)return c.tt;
        int missing=0;
        for(int i=0,j=0;i<n;++i){
            if(j<c.n&&leaf[i]==c.leaf[j])j++;
            else missing|=1<<i;
        }
        int value=0;
        for(int m=0;m<(1<<n);m++){
            int ix=0;
            for(int i=n-1;i>=0;i--)if(!(missing&(1<<i)))ix=2*ix+((m>>i)&1);
            value|=((c.tt>>ix)&1)<<m;
        }
        return value;
    }
};

struct Menus {
    int size=0,degree=0;
    Cut menu[MAXCUT];
    void trivial(int i){
        menu[0].n=1;menu[0].tt=2;menu[0].leaf[0]=i;size=1;
    }
    void join(const Cut &a,const Cut &b,int x,int y){
        if(size>=MAXCUT)return;
        int i=0,j=0;
        Cut u;
        while(i<a.n||j<b.n){
            if(u.n==K)return;
            if(j==b.n||(i<a.n&&a.leaf[i]<b.leaf[j]))u.leaf[u.n++]=a.leaf[i++];
            else if(i==a.n||b.leaf[j]<a.leaf[i])u.leaf[u.n++]=b.leaf[j++];
            else {u.leaf[u.n++]=a.leaf[i++];++j;}
        }
        if(u.n<2)return;
        for(int k=1;k<size;k++)if(menu[k].n==u.n&&u.leaf==menu[k].leaf)return;
        int mask=(1<<(1<<u.n))-1;
        u.tt=(u.lift(a)^(x&1?mask:0))&(u.lift(b)^(y&1?mask:0));
        menu[size++]=u;
    }
};

struct Binding {
    int model=-1;
    Pins pin{};
    float flow=0,depth=0;
    float price(float beta)const{return flow+depth*beta;}
    void improve(int t,Pins p,float f,float d,float beta){
        float total=f+beta*d;
        if(model<0||total<price(beta)||(total==price(beta)&&d<depth)){
            model=t;pin=p;flow=f;depth=d;
        }
    }
};

struct Signals {
    int refs=0;
    float load=0;
    int previous[2]={-1,-1};
    int edge[2]={-1,-1};
    float arrival[2]={.1f,.1f};
    float slew[2]={.05f,.05f};
    int levels[2]={0,0};
    float press[2]={0,0};
};

struct Solver {
    int n,m,count;
    const int *outputs;
    std::vector<Menus> terms;
    std::vector<Binding> binding;
    std::vector<Signals> s;
    std::vector<int> order;
    std::vector<float> refs;
    Solver(int size,int inputs,int pins,const int *out):
        n(size),m(inputs),count(pins),outputs(out),terms(n),binding(2*n),s(2*n),refs(2*n){}
    bool build(const int *aig){
        for(int i=0;i<n;++i){
            Menus &t=terms[i];
            t.trivial(i);
            if(i<=m)continue;
            int x=aig[2*(i-m-1)],y=aig[2*(i-m-1)+1];
            if(x<0||y<0||x>=i*2||y>=i*2||x/2==y/2)return false;
            auto &a=terms[x>>1],&b=terms[y>>1];
            a.degree++;b.degree++;
            for(int p=0;p<a.size&&t.size<MAXCUT;++p)
                for(int q=0;q<b.size&&t.size<MAXCUT;++q)t.join(a.menu[p],b.menu[q],x,y);
        }
        for(int k=0;k<count;k++){
            if(outputs[k]<0||outputs[k]>=2*n)return false;
            terms[outputs[k]>>1].degree++;
        }
        return true;
    }
    void reset(){
        for(int i=0;i<2*n;i++)refs[i]=max(1,terms[i>>1].degree);
    }
    bool choose(float beta){
        const auto &inverter=cell[inv];
        std::fill(binding.begin(),binding.end(),Binding{});
        for(int i=0;i<=m;i++)binding[2*i+1]=Binding{inv,{2*i},inverter.area,inverter.flat[0]};
        for(int i=m+1;i<n;i++){
            Menus &t=terms[i];
            for(int j=1;j<t.size;j++){
                const Cut &c=t.menu[j];
                for(int sign=0;sign<2;sign++){
                    int literal=2*i+sign;
                    int tt=c.tt^(sign?(1<<(1<<c.n))-1:0);
                    for(const Match &z:hits[c.n][tt]){
                        const Cell &p=cell[z.model];
                        Pins pin{};
                        float a=p.area,d=0;
                        for(int r=0;r<c.n;r++){
                            int u=z.order[r];
                            int v=2*c.leaf[u>>1]+(u&1);
                            pin[r]=v;
                            a+=binding[v].flow/refs[v];
                            d=max(d,binding[v].depth+p.flat[r]);
                        }
                        binding[literal].improve(z.model,pin,a,d,beta);
                    }
                }
            }
            for(int sign=0;sign<2;++sign){
                int v=2*i+sign;
                const auto &other=binding[v^1];
                if(other.model<0||other.model==inv)continue;
                binding[v].improve(inv,Pins{v^1},other.flow/refs[v^1]+inverter.area,
                                   other.depth+inverter.flat[0],beta);
            }
            if(binding[2*i].model<0||binding[2*i+1].model<0)return false;
        }
        return true;
    }
    void visit(int v,float load){
        auto &h=s[v];
        h.load+=load;
        if(h.refs++||binding[v].model<0)return;
        const auto &b=binding[v];
        const Cell &c=cell[b.model];
        for(int k=0;k<c.n;k++)visit(b.pin[k],c.cap[k]);
        order.push_back(v);
    }
    bool sweep(float beta,int rounds){
        reset();
        for(int q=0;q<rounds;q++){
            if(!choose(beta))return false;
            order.clear();
            std::fill(s.begin(),s.end(),Signals{});
            for(int j=0;j<count;j++)visit(outputs[j],5.f);
            for(int i=0;i<2*n;++i)refs[i]=.35f*refs[i]+.65f*max(1,s[i].refs);
        }
        return true;
    }
    float time(int literal,int edge)const{return s[literal].arrival[edge];}
    bool stats(float *f){
        std::fill_n(f,FEATURES,0.f);
        double area=0;
        for(int v:order){
            auto &q=s[v];
            const auto &b=binding[v];
            const Cell &c=cell[b.model];
            area+=c.area;
            int base=20+b.model*B;
            for(int e=0;e<2;++e){
                float latest=-1;
                for(int j=0;j<c.n;++j){
                    int fan=b.pin[j];
                    for(int u=0;u<2;u++){
                        const Arc &a=c.ab[j][u][e];
                        if(!a.valid)continue;
                        auto val=a.get(s[fan].slew[u],q.load);
                        float arrival=time(fan,u)+val[0];
                        if(arrival>latest){
                            latest=arrival;
                            q.previous[e]=fan;
                            q.edge[e]=u;
                            q.arrival[e]=arrival;
                            q.slew[e]=val[1];
                            q.levels[e]=1+s[fan].levels[u];
                        }
                    }
                }
                if(latest<0)return false;
            }
            f[base]+=1;
            f[base+1]+=q.load;
            f[base+2]+=q.refs>1;
            f[base+3]+=q.refs>=8;
            f[base+4]+=max(q.slew[0],q.slew[1]);
            f[base+5]+=max(q.arrival[0],q.arrival[1]);
            f[base+6]+=q.refs;
            f[base+7]=max(f[base+7],q.load);
            f[2]+=q.refs;
            f[3]+=q.load;
            f[4]=max(f[4],q.load);
            f[5]+=q.refs>1;
            f[6]+=q.refs>=8;
        }
        f[0]=float(area);
        f[7]=order.size();
        float best=-1;
        int last=-1,e=-1;
        for(int j=0;j<count;j++){
            int v=outputs[j];
            auto &p=s[v];
            float t=max(time(v,0),time(v,1));
            if(t>best){best=t;last=v;e=time(v,1)>time(v,0);}
            f[8]+=t;
            f[9]+=t*t;
            f[10]+=max(p.levels[0],p.levels[1]);
            f[11]=max(f[11],float(max(p.levels[0],p.levels[1])));
        }
        if(last<0)return false;
        f[1]=best+.1f;
        f[12]=s[last].levels[e];
        for(int j=0;j<count;j++){
            int v=outputs[j],edge=time(v,1)>time(v,0);
            float b=std::exp((time(v,edge)-best)*12.f);
            s[v].press[edge]+=b;
            f[13]+=b;
        }
        for(int i=int(order.size())-1;i>=0;i--){
            int v=order[i];
            auto &a=s[v];
            const int base=20+binding[v].model*B;
            for(int u=0;u<2;u++){
                int w=a.previous[u],h=a.edge[u];
                float p=a.press[u];
                s[w].press[h]+=p;
                float elapsed=time(v,u)-time(w,h);
                f[base+8]+=p/f[13];
                f[base+9]+=p*elapsed/f[13];
                if(v==last&&u==e){
                    f[base+10]+=1;
                    f[base+11]+=elapsed;
                    f[14]=max(f[14],elapsed);
                    f[15]=max(f[15],a.load);
                    f[16]+=a.refs;
                    f[17]+=a.load;
                    last=w;e=h;
                }
            }
        }
        f[18]=count;f[19]=m;
        return std::isfinite(area)&&std::isfinite(best);
    }
};
}

extern "C" int configure(int count,int stride,const float *src){
    if(count!=MAXCELL||stride!=7+16*112)return -1;
    if(inv!=-1)return -2;
    for(int i=0;i<count;i++){
        cell[i].read(src);
        if(cell[i].n<1||cell[i].n>K||cell[i].area<=0)return -3;
        populate(i);
    }
    return inv>=0 ? FEATURES : -4;
}

extern "C" int describe(int n,int m,int count,const int *aig,const int *out,
                        int modes,const float *beta,const int *rounds,float *dest){
    if(inv<0||m<=0||n<=m||n>16384||count<1||count>1024||modes<1||modes>6)return -1;
    Solver z(n,m,count,out);
    if(!z.build(aig))return -2;
    for(int i=0;i<modes;i++){
        if(beta[i]<0||rounds[i]<1||rounds[i]>8)return -3;
        if(!z.sweep(beta[i],rounds[i]))return -4;
        if(!z.stats(dest+FEATURES*i))return -5;
    }
    return 0;
}

