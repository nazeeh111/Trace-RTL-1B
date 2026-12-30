// Invert an arbitrary site against THREE independent observations.
// A possible replacement is an eight-row truth function. A program is
// a subset of the 256 functions. The old and new controls may each vary
// with the instruction but must be scalar across data and state rows.
#include "hinge.cpp"
#include <numeric>

namespace {
struct Clause {
    U f[4]={};
    bool any()const{return f[0]|f[1]|f[2]|f[3];}
    bool full()const{return (f[0]&f[1]&f[2]&f[3])==~U(0);}
    void merge(const Clause& q){for(int i=0;i<4;i++)f[i]|=q.f[i];}
    int count()const{
        int n=0;
        for(auto x:f)n+=__builtin_popcountll(x);
        return n;
    }
};
static_assert(sizeof(Clause)==4*sizeof(U),"clauses");

struct Algebra {
    Clause match[256][256]={};
    Algebra(){
        for(int i=0;i<256;i++)for(int j=0;j<256;j++){
            if(i&j)continue;
            Clause& m=match[i][j];
            int spare=(~(i|j))&255;
            for(int k=spare;;k=(k-1)&spare){
                int z=j|k;
                m.f[z>>6]|=U(1)<<(z&63);
                if(!k)break;
            }
        }
    }
};
const Algebra logic;

struct Projections : public Context {
    Projections(int m,int cap,B* p,M* q):Context(m,cap,p,q,false){}
    int records=0;
    int considered=0;
    int count=0;
    int order[modes]={};
    int maxpay=0;
    Clause* fields=nullptr;

    bool triple(int t,int x,int y,int z,U left){
        considered++;
        if(records>=cap)return false;
        U keep=left|upstream[x]|upstream[y]|upstream[z];
        int gates=0,pay=0,drop=0;
        for(int j=a.start();j<len;j++){
            int units=charges[a.g[j-a.start()].k];
            if((keep>>j)&1){gates++;pay+=units;}
            else drop+=units;
        }
        // At least two binary gates or a ternary gate to use 3 probes.
        if(pay+6>maxpay)return true;
        count++;
        Clause* row=fields+records*m;
        for(int k=0;k<m;k++){
            int i=order[k];
            Clause choices{};
            for(const auto& d:needs[i]){
                const auto& v=states[d.assignment].v;
                int zeros=0,ones=0,r=d.force0|d.force1;
                while(r){
                    int h=__builtin_ctz(r);
                    int j=((v[x]>>h)&1)|(((v[y]>>h)&1)<<1)|(((v[z]>>h)&1)<<2);
                    (((d.force0>>h)&1)?zeros:ones)|=1<<j;
                    r&=r-1;
                }
                if(!(zeros&ones))choices.merge(logic.match[zeros][ones]);
                if(choices.full())break;
            }
            if(!choices.any())return true;
            row[i]=choices;
        }
        B* attr=elements+records*attributes;
        attr[0]=t-a.start();attr[1]=x;attr[2]=y;attr[3]=z;
        attr[4]=gates;attr[5]=__builtin_popcountll(keep&leaves);
        attr[6]=pay;attr[7]=drop;
        records++;
        return true;
    }

    bool gather(){
        for(int t=a.start();t<len;t++){
            if(!demands(t))continue;
            std::iota(order,order+m,0);
            std::sort(order,order+m,[&](int i,int j){
                auto p=needs[i].size(),q=needs[j].size();
                return p!=q?p<q:i<j;
            });
            U left=outside(t);
            for(int x=1;x<len;x++)if(!(upstream[x]>>t&1))
                for(int y=x+1;y<len;y++)if(!(upstream[y]>>t&1))
                    for(int z=y+1;z<len;z++)if(!(upstream[z]>>t&1)){
                        if(!triple(t,x,y,z,left))return false;
                    }
        }
        return true;
    }
};
} // namespace


extern "C" int triple_language(int requested,int cap,int price,const B* packed,
             const B* demand,B* slots,Clause* masks,int* counts){
    if(requested<1||requested>modes||cap<1||cap>150000||price<0||price>255)return -1;
    Projections p(requested,cap,slots,nullptr);
    if(!p.construct(packed,demand))return -1;
    p.maxpay=price;
    p.fields=masks;
    if(!p.gather())return -2;
    counts[0]=p.considered;counts[1]=p.count;
    return p.records;
}

namespace {
inline bool hits(const Clause& a,const Clause& b){
    return (a.f[0]&b.f[0])|(a.f[1]&b.f[1])|(a.f[2]&b.f[2])|(a.f[3]&b.f[3]);
}
}

extern "C" int triple_cover(int n,int requested,int nlib,int limit,int price,
           const B* slots,const Clause* terms,const B* book,const Clause* masks,int* result,U* stats){
    if(n<0||n>150000||requested<1||requested>modes||nlib<1||limit<1||limit>128)return -1;
    int count=0;
    U tried=0,verified=0;
    for(int i=0;i<n;i++){
        const Clause* row=terms+i*requested;
        const B* slot=slots+i*attributes;
        int top=0;
        int location[modes],sizes[modes];
        for(int k=0;k<requested;k++){
            sizes[k]=row[k].count();
            if(sizes[k]<256)location[top++]=k;
        }
        std::sort(location,location+top,[&](int x,int y){
            return sizes[x]!=sizes[y]?sizes[x]<sizes[y]:x<y;
        });
        int hits_here=0;
        for(int j=0;j<nlib;j++){
            auto r=book+j*4;
            if(slot[6]+r[0]>price)break;
            if(slot[4]+r[1]>K||slot[5]+r[2]>Q)continue;
            tried++;
            if(top&&!hits(masks[j],row[location[0]]))continue;
            verified++;
            int k=1;
            while(k<top&&hits(masks[j],row[location[k]]))k++;
            if(k<top)continue;
            result[2*count]=i;result[2*count+1]=j;count++;
            if(++hits_here==limit)break;
        }
    }
    stats[0]=tried;stats[1]=verified;
    return count;
}
