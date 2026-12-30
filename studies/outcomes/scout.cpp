// A shared observation for both offline fitting and online construction.
// The learner sees the semantic effect of a move on two jointly allowed
// outputs. No row permutations, gate names, or witness paths are exposed.
#include "../grafts/packed256.cpp"
#include <limits>
#include <cstring>

namespace {
using I=int8_t;
using J=int32_t;
constexpr int F=64, H=32;
using Obs=std::array<I,F>;

int ratio(int v,int n) { return std::min(64,(v*64+n/2)/std::max(1,n)); }
int value(int v) { return std::min(120,4*v); }
int control(V x,V m) {
    static const V rows=[](){V a;for(int i=0;i<CAP;i++)a[i]=(i%4)!=3;return a;}();
    return ((x^(x>>1))&m&rows).none();
}

struct View : Target {
    int certain;
    int prepare(const U *src) {
        auto get=[&](int i) {
            V x;
            for(int j=0;j<4;j++)x|=V(src[4*i+j])<<(64*j);
            return x;
        };
        for(int a=0;a<4;a++)allow[a]=get(a);
        mask=allow[0]|allow[1]|allow[2]|allow[3];
        rows=pop(mask);
        if(!rows||(rows<256&&mask[rows]))return -1;
        for(int j=0;j<rows;j++)if(!mask[j])return -1;
        for(int i=0;i<3;i++) {
            int a=i==0?2:i==1?1:3;
            zero[i]=mask^(i==2?(allow[1]|allow[2]):(allow[3-a]|allow[3]));
            one[i]=mask^(allow[0]|allow[a]);
            total[i]=pop(zero[i]|one[i]);
        }
        certain=0;
        for(int j=0;j<rows;j++) {
            allowed[j]=0;
            for(int a=0;a<4;a++)allowed[j]|=int(allow[a][j])<<a;
            certain+=pop(U(allowed[j]))==1;
        }
        auto& root=pool[0];
        for(int j=0;j<n;j++) {
            V x=get(4+j);
            if((x&~mask).any())return -1;
            root.add(wire(x,j));
        }
        // grow assumes consistent responses on identical valuations.
        std::array<int,1<<MAX> seen{};
        std::fill_n(seen.begin(),1<<n,15);
        for(int j=0;j<rows;j++) {
            int x=0;
            for(int i=0;i<n;i++)x|=int(root.live[i].value[j])<<i;
            if(!(seen[x]&=allowed[j]))return 0;
        }
        length=1;
        return 1;
    }

    void encode(const Child& h,Obs& dst) const {
        const auto& s=pool[h.src];
        const auto& a=s.live[h.a];
        const auto& b=s.live[h.b];
        V x=a.value,y=b.value,v=h.value;
        int ka=h.keep&1,kb=h.keep>>1;
        int pa=h.op&1,pb=(h.op>>1)&1;
        int ca=control(x,mask),cb=control(y,mask),cv=control(v,mask);
        int va=pop(x),vb=pop(y),vv=pop(v);
        int p=0;
        auto put=[&](int z) { assert(-127<=z&&z<=127);dst[p++]=I(z); };
        put(s.size*6);put(std::min(96,rows/2));put(ratio(certain,rows));put(64);
        put((h.op==4)*64);put(32*(pa+pb));put(64*pa*pb);put(32*(ka+kb));
        put(64*ka*kb);put(32*(ka*pa+kb*pb));put(32*(ca+cb));put(64*ca*cb);
        put(32*(ca*ka+cb*kb));put(32*(ca*pa+cb*pb));put(64*cv);put((rows%4==0)*64);
        put(ratio(vv,rows));put(ratio(std::min(vv,rows-vv),rows));
        put(ratio(va+vb,2*rows));put(ratio(std::abs(va-vb),rows));
        put(ratio(ka*va+kb*vb,2*rows));put(ratio(pa*va+pb*vb,2*rows));
        put(ratio(pop(x^y),rows));put(ratio(pop(x&y),rows));

        int early[3]={CAP,CAP,CAP},kept[3]={CAP,CAP,CAP};
        for(int i=0;i<s.size;i++) {
            bool stay=!(i==h.a&&!ka)&&!(i==h.b&&!kb);
            for(int axis=0;axis<3;axis++) {
                int d=s.live[i].dist[axis];
                early[axis]=std::min(early[axis],d);
                if(stay)kept[axis]=std::min(kept[axis],d);
            }
        }
        // Two marginals and the parity constraint. A hit on a marginal
        // does not by itself settle the conditional requirement.
        for(int j=0;j<3;j++) {
            int z=pop(v&zero[j])+pop((mask^v)&one[j]);
            int d=std::min(z,total[j]-z);
            int next=std::min(kept[j],d);
            put(ratio(total[j],rows));put(value(d));put(ratio(z,total[j]));put(ratio(d,total[j]));
            put(64*(d==0));put(64*(d<early[j]));put(value(early[j]));put(value(next));
            put(value(std::min(a.dist[j],b.dist[j])));
            put(value(std::max(a.dist[j],b.dist[j])));
            put(value(a.dist[j]*ka+b.dist[j]*kb));
            put(value(a.dist[j]*pa+b.dist[j]*pb));
        }
        int u=0,t=0,r=0;
        for(int j=0;j<4;j++) {
            int vj=pop(v&allow[j]),q=pop(allow[j]);
            u+=std::min(vj,q-vj);
            t+=std::max(vj,q-vj);
            r+=vj==0||vj==q;
        }
        put(ratio(u,u+t));put(16*r);
        put(value(std::abs(early[0]-early[1])));
        put(value(std::min(early[2],early[0]+early[1])));
        assert(p==F);
    }

    int address(const Child& h) const {
        int m=pool[h.src].size;
        int pair=h.a*(2*m-1-h.a)/2+h.b-h.a-1;
        return pair*20+h.op*4+h.keep;
    }
};
}

extern "C" int observe_moves(int batch,int n,const U* src,I* out,J* rank) {
    if(n<2||n>MAX||batch<1||batch>4096||!src||!out||!rank)return -1;
    int k=n*(n-1)*10;
    for(int j=0;j<batch;j++) {
        View q;
        q.n=n;q.width=1;q.mode=0;q.limit=10;
        int answer[4+3*DEPTH]{};
        U counts[5]{};
        q.ans=answer;q.tally=counts;
        if(q.prepare(src)!=1)return -2;
        q.grow(0,0);
        for(auto& h:q.next) {
            int pos=q.address(h);
            Obs x;
            q.encode(h,x);
            if(pos<0||pos>=k||rank[pos]!=-1)return -3;
            rank[pos]=h.rank;
            std::copy(x.begin(),x.end(),out+F*pos);
        }
        src+=4*(n+4);
        rank+=k;
        out+=k*F;
    }
    return 1;
}

