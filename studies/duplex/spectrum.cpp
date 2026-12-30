// Costed local surgery on a programmable one-bit state machine.
// Each free pin has one value for all eight (A,B,S) combinations.
// A machine that misses a requested instruction is allowed in a search,
// never as the answer. Matching is independently repeated before lowering.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <vector>

namespace {
using U=uint64_t;
using B=uint8_t;
constexpr int K=20, Q=11, H=4+Q+K+1;
constexpr int SIZE=4+4*K;
constexpr int WIDTH=8;
constexpr int meta=16;
constexpr int attrs=4;
constexpr int charges[]={3,6,7};
constexpr int delay[]={1,2,2};
constexpr int POS=120;  // guard against byte overflow
constexpr int extra=2*H+2;
static_assert(extra+2<POS,"reserve replacement");
struct Gate {
    B k=0,a=0,b=0,c=0;
    B get(int j) const {return j==0?a:j==1?b:c;}
    void set(int j,B x){if(j==0)a=x;else if(j==1)b=x;else c=x;}
    bool operator==(const Gate& g) const {return k==g.k&&a==g.a&&b==g.b&&c==g.c;}
};
static_assert(sizeof(Gate)==4,"packed gate");

struct Net {
    B q=0,n=0,roots[2]={0,0};
    Gate g[K+1];
    int start() const {return q+4;}
    bool load(const B* p){
        q=p[0];n=p[1];roots[0]=p[2];roots[1]=p[3];
        if(q>Q||n>K)return false;
        for(int t=0;t<n;t++){
            Gate e={p[4+t*4],p[5+t*4],p[6+t*4],p[7+t*4]};
            if(e.k>2||std::max({e.a,e.b,e.c})>=2*(t+start())||(e.k!=2&&e.c))return false;
            g[t]=e;
        }
        return std::max(roots[0],roots[1])<2*(start()+n);
    }
    void store(B* p) const {
        p[0]=q;p[1]=n;p[2]=roots[0];p[3]=roots[1];
        std::memcpy(p+4,g,sizeof(Gate)*n);
    }
    U hash() const {
        U h=1469598103934665603ULL;
        auto add=[&](B v){h=(h^v)*1099511628211ULL;};
        add(q);add(n);add(roots[0]);add(roots[1]);
        for(int i=0;i<n;i++){
            add(g[i].k);add(g[i].a);add(g[i].b);add(g[i].c);
        }
        return h;
    }
    void cost(int* p) const {
        int d[H]={},s[H]={},uses[H]={};
        std::fill(s,s+H,-99);s[3]=0;
        int fee=0,through=0,both=0;
        for(int j=0;j<n;j++){
            Gate e=g[j];
            int a=e.a/2,b=e.b/2,c=e.c/2,i=j+start();
            uses[a]++;uses[b]++;if(e.k==2)uses[c]++;
            fee+=charges[e.k];
            d[i]=delay[e.k]+std::max({d[a],d[b],d[c]});
            s[i]=delay[e.k]+std::max({s[a],s[b],s[c]});
            through+=s[i]>=0;
        }
        B used[H]={};
        used[roots[0]/2]=1;used[roots[1]/2]|=2;
        for(int i=n-1;i>=0;i--){
            Gate e=g[i];
            B x=used[start()+i];
            both+=x==3;
            used[e.a/2]|=x;used[e.b/2]|=x;used[e.c/2]|=x;
        }
        p[0]=fee;p[1]=q;p[2]=n;
        p[3]=d[roots[0]/2];p[4]=d[roots[1]/2];
        p[5]=std::max(0,s[roots[0]/2]);p[6]=std::max(0,s[roots[1]/2]);
        p[7]=through;p[8]=both;p[9]=*std::max_element(uses+1,uses+H);
    }
};

struct Builder {
    // Work at a fixed input offset. Recover compact pin ids and remove
    // unused gates after every simplification, even below both roots.
    Net a;
    bool bad=false;
    B add(B k,B x,B y,B z=0){
        int inv=0;
        if(k==2){
            if(x<2)return x?z:y;
            if(y==z)return y;
            if((y^z)==1)return add(1,x,y);
            if(y==0)return add(0,x,z);
            if(z==0)return add(0,x^1,y);
            if(y==1)return add(0,x,z^1)^1;
            if(z==1)return add(0,x^1,y^1)^1;
            if(x&1){x^=1;std::swap(y,z);}
            if(x==y||x==(y^1))return add(2,x,x==y?0:1,z);
            if(x==z||x==(z^1))return add(2,x,y,x==z?1:0);
            inv=y&1;y^=inv;z^=inv;
        } else {
            if(x>y)std::swap(x,y);
            if(k==0){
                if(!x||(x^y)==1)return 0;
                if(x==1||x==y)return y;
            } else {
                if(x<2)return B(y^x);
                if((x>>1)==(y>>1))return B(x^y);
                inv=(x^y)&1;x&=254;y&=254;
            }
        }
        Gate e={k,x,y,z};
        for(int j=0;j<a.n;j++)if(a.g[j]==e)return B(2*(4+Q+1+j)+inv);
        if(a.n>K){bad=true;return 0;}
        a.g[a.n]=e;
        return B(2*(4+Q+1+a.n++)+inv);
    }
    bool finish(Net& b,B x,B y){
        if(bad)return false;
        // Node Q+4 is an optional new input. Include slot space even
        // for transformations that briefly exceed the output gate cap.
        constexpr int base=4+Q+1;
        B mark[H+1]={},link[H+1]={};
        mark[x/2]=mark[y/2]=1;
        for(int j=a.n-1;j>=0;j--)if(mark[base+j]){
            Gate e=a.g[j];mark[e.a/2]=mark[e.b/2]=mark[e.c/2]=1;
        }
        b.q=b.n=0;
        for(int i=0;i<4;i++)link[i]=B(2*i);
        for(int i=4;i<base;i++)if(mark[i])link[i]=B(2*(4+b.q++));
        if(b.q>Q)return false;
        auto get=[&](B k){return B(link[k/2]^(k&1));};
        for(int j=0;j<a.n;j++)if(mark[base+j]){
            if(b.n>=K)return false;
            Gate e=a.g[j];
            b.g[b.n]={e.k,get(e.a),get(e.b),get(e.c)};
            link[base+j]=B(2*(b.start()+b.n++));
        }
        b.roots[0]=get(x);b.roots[1]=get(y);
        return true;
    }
};

struct Evidence {
    // v[8*t]..v[8*t+7] are correlated truth-table rows for one
    // configuration. Eight configurations per word. No sampled inputs.
    U pins[Q][(1<<Q)/WIDTH];
    Evidence(){
        for(int i=0;i<Q;i++)for(int j=0;j<(1<<Q)/WIDTH;j++){
            U v=0;
            for(int k=0;k<WIDTH;k++)if(((j*WIDTH+k)>>i)&1)v|=255ULL<<(8*k);
            pins[i][j]=v;
        }
    }
    void run(const Net& a,const U* lookup,U* scores,uint16_t* words=nullptr) const {
        int size=std::max(1,(1<<a.q)/WIDTH);
        U coverage[attrs]={};
        U v[2*H]={};
        v[0]=0;v[1]=~0ULL;
        v[2]=0xAAAAAAAAAAAAAAAAULL;v[3]=~v[2];
        v[4]=0xCCCCCCCCCCCCCCCCULL;v[5]=~v[4];
        v[6]=0xF0F0F0F0F0F0F0F0ULL;v[7]=~v[6];
        for(int t=0;t<size;t++){
            for(int i=0;i<a.q;i++){
                v[8+2*i]=pins[i][t];v[9+2*i]=~pins[i][t];
            }
            for(int j=0;j<a.n;j++){
                Gate e=a.g[j];
                U x=v[e.a],y=v[e.b];
                U z=e.k==0?x&y:e.k==1?x^y:(~x&y)|(x&v[e.c]);
                v[2*(a.start()+j)]=z;
                v[2*(a.start()+j)+1]=~z;
            }
            U y=v[a.roots[0]],n=v[a.roots[1]];
            for(int i=0;i<WIDTH;i++){
                int k=int((y&255)|((n&255)<<8));
                y>>=8;n>>=8;
                if(words){words[WIDTH*t+i]=uint16_t(k);continue;}
                const U* p=lookup+attrs*k;
                for(int d=0;d<attrs;d++)coverage[d]|=p[d];
            }
        }
        if(scores)for(int d=0;d<attrs;d++)scores[d]=coverage[d];
    }
};
const Evidence test;


struct Output {
    int size=0,cap;
    const U* lookup;
    B* packed;
    U* flags;
    int* desc;
    std::unordered_set<U> handled;
    Output(int n,const U* p,B* a,U* b,int* d):cap(n),lookup(p),packed(a),flags(b),desc(d){
        handled.reserve(std::min(cap,5000));
    }
    void add(const Net& r,int type,int index,int spot,Gate op,int direct,int inv){
        // Collisions can only discard proposals, never grant validity.
        if(!handled.insert(r.hash()).second)return;
        if(size<cap){
            int* p=desc+size*meta;
            r.cost(p);p[10]=type;p[11]=index;p[12]=spot;p[13]=op.k;
            p[14]=direct<0?inv:direct;p[15]=op.a|(int(op.b)<<8)|(int(op.c)<<16);
            r.store(packed+size*SIZE);
            test.run(r,lookup,flags+size*attrs);
        }
        size++;
    }
};

struct Explore {
    const Net& orig;
    Output& out;
    void propose(int type,int index,int spot,Gate op,int direct=-1,int inv=0){
        // type 0: bypass a gate. 1: replace a gate. 2: reconnect
        // one edge. 3: insert a gate at one edge. 4: common insert.
        Builder b;
        B v[H]={};
        for(int j=0;j<orig.start();j++)v[j]=2*j;
        auto get=[&](int t){return B(((t&-2)==extra?2*(4+Q):v[t/2])^(t&1));};
        auto apply=[&](Gate e){return b.add(e.k,get(e.a),get(e.b),get(e.c));};
        auto repl=[&](){return direct<0?B(apply(op)^inv):get(direct);};
        for(int j=0;j<orig.n;j++){
            Gate e=orig.g[j];int i=orig.start()+j;
            if(j==index&&(type==0||type==1)){v[i]=repl();continue;}
            B x[3]={get(e.a),get(e.b),get(e.c)};
            if(j==index&&type<4&&spot>=0&&spot<3)x[spot]=repl();
            v[i]=b.add(e.k,x[0],x[1],x[2]);
            if(j==index&&type==4)v[i]=repl();
        }
        B x[2]={get(orig.roots[0]),get(orig.roots[1])};
        if(index==orig.n&&spot>=0&&spot<2)x[spot]=repl();
        Net r;
        if(b.finish(r,x[0],x[1]))out.add(r,type,index,spot,op,direct,inv);
    }

    void for_edge(int j,int spot,int lim,int here,int mask){
        if(mask&4){
            for(int a=0;a<lim*2;a++)if(a!=here)propose(2,j,spot,{},a);
            if(orig.q<Q)propose(2,j,spot,{},extra);
        }
        if(!(mask&8))return;
        for(int i=1;i<=lim;i++){
            int a=i<lim?2*i:extra;
            if(i==lim&&orig.q==Q)continue;
            if(a/2==here/2)continue;
            for(int flip=0;flip<4;flip++)
                propose(3,j,spot,{0,B(here^(flip&1)),B(a^(flip>>1)),0},-1,flip&1);
            propose(3,j,spot,{1,B(here),B(a),0});
        }
    }

    void search(int mask){
        for(int j=0;j<orig.n;j++){
            int limit=j+orig.start();
            if(mask&1){
                for(int k=0;k<limit*2;k++)propose(0,j,-1,{},k);
                if(orig.q<Q)propose(0,j,-1,{},extra);
            }
            const Gate& e=orig.g[j];
            for(int h=0;h<(e.k==2?3:2);h++)for_edge(j,h,limit,e.get(h),mask);
            if(mask&2){
                for(int x=1;x<limit;x++)for(int y=x+1;y<=limit;y++){
                    int a=2*x,b=y==limit?extra:2*y;
                    if(y==limit&&orig.q==Q)continue;
                    for(int s=0;s<8;s++)
                        propose(1,j,-1,{0,B(a+(s&1)),B(b+((s>>1)&1)),0},-1,s>>2);
                    for(int s=0;s<2;s++)propose(1,j,-1,{1,B(a),B(b),0},-1,s);
                }
            }
            if(mask&16)for(int i=1;i<=limit+1;i++){
                int a=i==limit+1?extra:i*2;
                if(i==limit||(a==extra&&orig.q==Q))continue;
                for(int k=0;k<4;k++)propose(4,j,-1,{0,B(2*limit+(k&1)),B(a+(k>>1)),0},-1,k&1);
                propose(4,j,-1,{1,B(2*limit),B(a),0});
            }
        }
        for(int i=0;i<2;i++)for_edge(orig.n,i,orig.n+orig.start(),orig.roots[i],mask);
    }
};
} // namespace

extern "C" int spectrum(int count,const B* words,const U* lookup,U* flags,int* costs){
    for(int i=0;i<count;i++){
        Net x;
        if(!x.load(words+i*SIZE))return 0;
        test.run(x,lookup,flags+i*attrs);
        x.cost(costs+i*meta);
    }
    return 1;
}

extern "C" int relate(const B* words,uint16_t* table){
    Net x;
    if(!x.load(words))return 0;
    test.run(x,nullptr,nullptr,table);
    return 1<<x.q;
}

extern "C" int search(int mask,int cap,const B* words,const U* lookup,B* packed,U* flags,int* desc){
    if(cap<1||cap>1000000||mask<1||mask>31)return -1;
    Net x;
    if(!x.load(words))return -1;
    Output out(cap,lookup,packed,flags,desc);
    out.handled.insert(x.hash());
    Explore{x,out}.search(mask);
    return out.size;
}

