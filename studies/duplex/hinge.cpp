// Exact inverse semantics of replacing a shared gate by an arbitrary
// programmable function on two non-descendant wires. Controls tied
// outside the replacement use one setting across all data/state rows.
#include "spectrum.cpp"

namespace {
using M=uint16_t;
constexpr int modes=64, sizepins=1<<Q, attributes=8;
constexpr M all=65535;
struct Wires {
    B v[H]={};
    B lit(B x) const {return (x&1)?(255^v[x/2]):v[x/2];}
    void init(const Net& n,int w){
        v[0]=0;v[1]=170;v[2]=204;v[3]=240;
        for(int i=0;i<n.q;i++)v[i+4]=(w>>i)&1?255:0;
        run(n,n.start());
    }
    unsigned run(const Net& n,int first){
        for(int j=first;j<n.start()+n.n;j++){
            const Gate& e=n.g[j-n.start()];
            B a=lit(e.a),b=lit(e.b);
            v[j]=e.k==0?(a&b):e.k==1?(a^b):((~a&b)|(a&lit(e.c)));
        }
        return lit(n.roots[0])|(int(lit(n.roots[1]))<<8);
    }
};

struct Cube { B force0,force1; int assignment; };
struct Term {
    M care,target;
    int bad(int a) const {
        int z=(a^target)&care;
        return (z&255)|(z>>8);
    }
};
struct Rule {
    Term c[3];
    int count;
    void make(int y,int next){
        auto exch=[](int w){return (w>>4)|((w&15)<<4);};
        if(next){
            c[0]={all,M(y+(next<<8))};
            c[1]={all,M(exch(y)+((255^exch(next))<<8))};
            count=2;
        }else{
            c[0]={0x0f0f,M(y&15)};
            c[1]={0xf0f0,M((y&240)|0xf000)};
            c[2]={0x00ff,M(y)};
            count=3;
        }
    }
};

// A four-bit truth function is acceptable iff it sets all required
// ones and clears all required zeros. The mask indexes functions by
// their actual truth tables, rather than vector position in a library.
inline M legal(int x,int y,int zeros,int ones){
    int pt=(x&y);
    int a=(~x&~y), b=(x&~y), c=(~x&y);
    int pos=(!!(a&ones))|((!!(b&ones))<<1)|((!!(c&ones))<<2)|((!!(pt&ones))<<3);
    int neg=(!!(a&zeros))|((!!(b&zeros))<<1)|((!!(c&zeros))<<2)|((!!(pt&zeros))<<3);
    if(pos&neg)return 0;
    M m=all;
    if(pos&1)m&=0xaaaa;
    if(pos&2)m&=0xcccc;
    if(pos&4)m&=0xf0f0;
    if(pos&8)m&=0xff00;
    if(neg&1)m&=0x5555;
    if(neg&2)m&=0x3333;
    if(neg&4)m&=0x0f0f;
    if(neg&8)m&=0x00ff;
    return m;
}

struct Context {
    Net a;
    int len,m,cap,used=0;
    Wires states[sizepins];
    Rule rules[modes];
    std::vector<Cube> needs[modes];
    B* elements;
    M* out;
    bool skip;
    U upstream[H]={};
    U leaves=0;
    Context(int n,int k,B* s,M* v,bool keep):m(n),cap(k),elements(s),out(v),skip(!keep){}
    bool construct(const B* key,const B* desired){
        if(m<1||m>modes||!a.load(key))return false;
        len=a.start()+a.n;
        for(int i=0;i<m;i++)rules[i].make(desired[2*i],desired[2*i+1]);
        for(int j=0;j<len;j++){
            upstream[j]=U(1)<<j;
            if(j<a.start())continue;
            Gate g=a.g[j-a.start()];
            upstream[j]|=upstream[g.a/2]|upstream[g.b/2]|upstream[g.c/2];
        }
        for(int u=4;u<a.start();u++)leaves|=U(1)<<u;
        for(int u=0;u<(1<<a.q);u++)states[u].init(a,u);
        return true;
    }
    bool demands(int cut){
        for(int j=0;j<m;j++)needs[j].clear();
        for(int w=0;w<(1<<a.q);w++){
            Wires p=states[w];
            p.v[cut]=0;
            int lo=p.run(a,cut+1);
            p.v[cut]=255;
            int hi=p.run(a,cut+1);
            for(int i=0;i<m;i++){
                for(int j=0;j<rules[i].count;j++){
                    const Term& t=rules[i].c[j];
                    int ones=t.bad(lo),zeros=t.bad(hi);
                    if(!(ones&zeros))needs[i].push_back(Cube{B(zeros),B(ones),w});
                }
            }
        }
        for(int i=0;i<m;i++)if(needs[i].empty())return false;
        return true;
    }

    U outside(int t){
        // Gates that remain when the cut is replaced by a free leaf.
        U mark=U(1)<<(a.roots[0]/2)|U(1)<<(a.roots[1]/2);
        for(int j=len-1;j>=a.start();j--)if(j!=t&&(mark>>j&1)){
            Gate g=a.g[j-a.start()];
            mark|=U(1)<<(g.a/2)|U(1)<<(g.b/2)|U(1)<<(g.c/2);
        }
        return mark&~(U(1)<<t);
    }
    void project(int t,int x,int y,U remaining){
        if(used>=cap){used++;return;}
        M* row=out+used*m;
        for(int i=0;i<m;i++){
            M values=0;
            for(const auto& d:needs[i]){
                const auto& v=states[d.assignment].v;
                values|=legal(v[x],v[y],d.force0,d.force1);
                if(values==all)break;
            }
            if(!values&&skip)return;
            row[i]=values;
        }
        U keep=remaining|upstream[x]|upstream[y];
        int count=0,pay=0,drop=0;
        for(int j=a.start();j<len;j++){
            int units=charges[a.g[j-a.start()].k];
            if((keep>>j)&1){count++;pay+=units;}
            else drop+=units;
        }
        B* attr=elements+used*attributes;
        attr[0]=t-a.start();attr[1]=x;attr[2]=y;
        attr[3]=(x>0)+(y>0);attr[4]=count;attr[5]=__builtin_popcountll(keep&leaves);
        attr[6]=pay;attr[7]=drop;
        used++;
    }
    int extract(){
        for(int t=a.start();t<len;t++){
            if(!demands(t)&&skip)continue;
            U left=outside(t);
            project(t,0,0,left);
            for(int x=1;x<len;x++)if(!(upstream[x]>>t&1)){
                project(t,x,0,left);
                for(int y=x+1;y<len;y++)if(!(upstream[y]>>t&1))
                    project(t,x,y,left);
            }
        }
        return used;
    }
};
} // namespace

extern "C" int cut_language(int requested,int cap,int include_impossible,
                             const B* packed,const B* demand,B* slots,M* masks){
    if(cap<0||cap>30000)return -1;
    Context x(requested,cap,slots,masks,include_impossible);
    if(!x.construct(packed,demand))return -1;
    return x.extract();
}

extern "C" int cover_cells(int n,int requested,int nlib,int limit,int fee,
                            const B* slots,const M* languages,const M* book,int* picks){
    // The final cost is verified after rebuilding and exact matching.
    // Here count external gates and syntactic macro size before common
    // subexpression recovery. Empty languages make a slot infeasible.
    if(n<0||n>30000||requested<1||requested>modes||nlib<1||limit<1||limit>128)return -1;
    int count=0;
    std::array<std::vector<int>,3> by;
    for(int i=0;i<nlib;i++){
        int a=book[5*i+1];
        if(a>2)return -1;
        by[a].push_back(i);
    }
    for(int i=0;i<n;i++){
        const M* row=languages+i*requested;
        const B* info=slots+i*attributes;
        int rest=limit;
        if(info[3]>2)return -1;
        for(const int j:by[info[3]]){
            auto x=book+5*j;
            if(info[6]+x[2]>fee)break;
            if(info[4]+x[3]>K||info[5]+x[4]>Q)continue;
            int k=0;
            while(k<requested&&(x[0]&row[k]))k++;
            if(k!=requested)continue;
            picks[count*2]=i;picks[count*2+1]=j;count++;
            if(!--rest)break;
        }
    }
    return count;
}
