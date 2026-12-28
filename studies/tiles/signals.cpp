// Repeated logic and timing contexts. No floorplan, output name, recipe,
// implementation observation or parent identity is accessible here.
#include <array>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cmath>

namespace {
using U=uint64_t;
struct Mask {
    U low=0,high=0;
    void mark(int i) {
        if(i&64)high|=U(1)<<(i&63);
        else low|=U(1)<<(i&63);
    }
    Mask operator|(Mask other)const {return {low|other.low,high|other.high};}
    Mask operator&(Mask other)const {return {low&other.low,high&other.high};}
    int size()const {return __builtin_popcountll(low)+__builtin_popcountll(high);}
};
struct Vertex {
    int level=0,after=0;
    int refs=0,neg=0,ports=0;
    int a=0,b=0;
    int order=0,cell=0,internal=0;
    int longest=0,load=0,sources=0,down=0;
    int neighbors=0,opposite=0,mux=0;
    Mask inputs,outputs;
};
static int bucket(int x) {
    return x<4?x:4+int(std::log2(x*.25)*2.);
}
}
extern "C" int signals(int n,int m,int k,const int* gates,const int* ends,uint8_t* info) {
    if(n<1||m<0||k<1||n+m>200000||k>10000)return -1;
    std::vector<Vertex> nodes(n+m+1);
    for(int i=1;i<=n;i++)nodes[i].inputs.mark(i-1);
    int longest=0,vertical=0;
    auto used=[&](int t) {
        auto& u=nodes[t/2];
        ++u.refs;u.neg+=t&1;
    };
    for(int i=n+1;i<=n+m;i++) {
        int a=*gates++,b=*gates++;
        if(a<0||b<0||std::max(a,b)/2>=i)return -2;
        used(a);used(b);
        auto& u=nodes[i];
        auto& f=nodes[a/2];auto& g=nodes[b/2];
        u.inputs=f.inputs|g.inputs;
        u.a=a;u.b=b;
        u.level=1+std::max(f.level,g.level);
        u.order=1+std::max(f.order,g.order);
        u.cell=1;
        if((a&b&1)&&f.level&&g.level) {
            // Two negated products share complementary literals.
            // Distinguish exclusive-or from a select. Keep all original
            // gates in the graph to preserve sharing and polarity.
            int shared=0;
            for(int x:{f.a,f.b})for(int y:{g.a,g.b})if((x^y)==1)shared++;
            if(shared) {
                u.cell=1+shared;
                u.order=1+std::max({nodes[f.a/2].order,nodes[f.b/2].order,
                                    nodes[g.a/2].order,nodes[g.b/2].order});
                f.internal=u.cell;g.internal=u.cell;
            }
        }
        u.sources=(f.inputs&g.inputs).size();
    }
    for(int j=0;j<k;j++) {
        int x=ends[j];
        if(x<0||x/2>n+m)return -3;
        used(x);
        auto& u=nodes[x/2];
        ++u.ports;u.outputs.mark(j);
        longest=std::max(longest,u.level);
        vertical=std::max(vertical,u.order);
    }
    for(int i=n+m;i>n;i--) {
        auto& u=nodes[i];
        u.longest=u.level+u.after;
        for(int t:{u.a,u.b}) {
            auto& x=nodes[t/2];
            x.outputs=x.outputs|u.outputs;
            x.after=std::max(x.after,1+u.after);
            x.down=std::max(x.down,u.down+int(!u.internal||u.refs>1));
            x.load+=u.refs;
            x.neighbors+=u.cell==1;
            x.opposite+=u.internal!=0;
            x.mux+=u.cell==2;
        }
    }
    for(int i=n+1;i<=n+m;i++) {
        auto& u=nodes[i];
        int a=u.a,b=u.b;
        auto key=[&](int t) {
            auto& f=nodes[t/2];
            return std::array<int,6>{f.level,f.cell,f.refs,f.inputs.size(),f.outputs.size(),t&1};
        };
        if(key(a)>key(b))std::swap(a,b);
        auto& f=nodes[a/2];auto& g=nodes[b/2];
        auto start=info;
        auto add=[&](int x){*info++=uint8_t(std::min(255,std::max(x,0)));};
        add(u.cell==1);add(u.cell==2);add(u.cell==3);
        add(u.internal==2);add(u.internal==3);
        add(u.ports>0);add(u.neg>0);add(u.neg<u.refs);
        add(u.refs==1);add(u.refs>2);add(bucket(u.refs));add(bucket(u.load));
        add(bucket(u.inputs.size()));add(bucket(u.outputs.size()));
        add(bucket(u.sources));add(bucket((g.outputs&f.outputs).size()));
        add(bucket(u.level));add(bucket(u.after));add(bucket(u.order));add(bucket(u.down));
        add(longest-u.longest==0);add(bucket(longest-u.longest));
        add(bucket(g.level-f.level));add(bucket(std::abs(g.order-f.order)));
        add(bucket(u.neighbors));add(bucket(u.opposite));add(bucket(u.mux));
        add(bucket(longest));add(bucket(vertical));add(bucket(n));add(bucket(k));add(u.ports==0&&u.refs==0);
        for(int t:{a,b}) {
            auto& v=nodes[t/2];
            add(t&1);add(!v.level);add(v.cell==2);add(v.cell==3);
            add(v.refs<=1);add(bucket(v.refs));add(bucket(v.inputs.size()));add(bucket(v.outputs.size()));
        }
        if(info-start!=48)return -4;
    }
    return m;
}
