// Address an edit by both its location and its operator class. 0 is
// bypass, 1/2 replace with AND/XOR, 3 replace a single fan-in, 4/5
// insert AND/XOR at that pin, 6/7 change all uses of a common gate.
// Reuse the unmodified builder, simplifier, checker and cost model.
#include "spectrum.cpp"

namespace {
struct Selected {
    Explore e;
    const B* filter;
    const Net& net;
    void edge(int j,int h,int n,int here,const B *m){
        if(m[3])e.for_edge(j,h,n,here,4);
        if(!m[4]&&!m[5])return;
        for(int i=1;i<=n;i++){
            int a=i<n?2*i:extra;
            if((i==n&&net.q==Q)||a/2==here/2)continue;
            if(m[4])for(int s=0;s<4;s++)
                e.propose(3,j,h,{0,B(here^(s&1)),B(a^(s>>1)),0},-1,s&1);
            if(m[5])e.propose(3,j,h,{1,B(here),B(a),0});
        }
    }
    void search(){
        for(int j=0;j<net.n;j++){
            const B* m=filter+8*j;
            int n=j+net.start();
            if(m[0]){
                for(int k=0;k<n*2;k++)e.propose(0,j,-1,{},k);
                if(net.q<Q)e.propose(0,j,-1,{},extra);
            }
            Gate g=net.g[j];
            if(m[3]||m[4]||m[5])
                for(int h=0;h<(g.k==2?3:2);h++)edge(j,h,n,g.get(h),m);
            if(m[1]||m[2]){
                for(int u=1;u<n;u++)for(int v=u+1;v<=n;v++){
                    if(v==n&&net.q==Q)continue;
                    int a=2*u,b=v<n?2*v:extra;
                    if(m[1])for(int s=0;s<8;s++)
                        e.propose(1,j,-1,{0,B(a+(s&1)),B(b+((s>>1)&1)),0},-1,s>>2);
                    if(m[2])for(int s=0;s<2;s++)
                        e.propose(1,j,-1,{1,B(a),B(b),0},-1,s);
                }
            }
            if(m[6]||m[7])for(int i=1;i<=n+1;i++){
                if(i==n||(i>n&&net.q==Q))continue;
                int a=i>n?extra:2*i;
                if(m[6])for(int k=0;k<4;k++)
                    e.propose(4,j,-1,{0,B(2*n+(k&1)),B(a+(k>>1)),0},-1,k&1);
                if(m[7])e.propose(4,j,-1,{1,B(2*n),B(a),0});
            }
        }
        for(int j=0;j<2;j++)edge(net.n,j,net.start()+net.n,net.roots[j],filter+8*net.n);
    }
};
}

extern "C" int focus(int cap,const B* words,const U* lookup,const B* mask,
                      B* packed,U* flags,int* desc){
    if(cap<1||cap>1000000)return -1;
    Net x;
    if(!x.load(words))return -1;
    Output out(cap,lookup,packed,flags,desc);
    out.handled.insert(x.hash());
    Selected{Explore{x,out},mask,x}.search();
    return out.size;
}
