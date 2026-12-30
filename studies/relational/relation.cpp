// Keep the JOINT relation of two live wires over all possible opcode pins.
// Each occurrence of a fresh pin is a separate scalar, constant across
// all operand rows. Intermediate correlations must survive fanout.
// The bound is on the live frontier, not on how often a value is reused.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <unordered_map>
#include <vector>
#include <tuple>
#include <map>
#include <ctime>
#include <stdexcept>
#include <cassert>
namespace rel {
using B=uint8_t;
using Bits=std::array<uint64_t,4>;
using Gate=std::array<B,4>;
using namespace std;
constexpr B fees[]={3,6,7},depth[]={1,2,2};
constexpr int wire=32;
void add(Bits& a,B x){a[x>>6]|=uint64_t(1)<<(x&63);}
template<class T> void each(const Bits& a,T f){
    for(int i=0;i<4;i++){
        auto v=a[i];
        while(v){f(B(64*i+__builtin_ctzll(v)));v&=v-1;}
    }
}
struct Hash {
    size_t operator()(const Bits& a)const{
        size_t h=0;
        for(auto v:a)h^=(v+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2));
        return h;
    }
};
struct Node {
    Bits masks{};
    int parent=-1;
    Gate gate{};
    B n=0,cost=0,pins=0;
    B line[2]{},height[2]{};
    B wires=0;
    auto attr()const{return make_tuple(cost,max(height[0],height[1]),height[0]+height[1],pins);}
};
struct Final {
    unsigned score=~0u;
    int id=0;
    B kind=0,inv=0,guard=0,perm=0,p=0,g=0;
};
struct Options {
    Gate ref{};
    B drop=0,pins=0;
    int count=0;
    B table[4][256]{};
};
B flip(B val,int tr){
    if(val/2!=1&&val/2!=2)return val;
    int w=val/2-1;
    return B(2*(1+(w^(tr>>2)))+((val&1)^((tr>>w)&1)));
}
B bit(int t){return t?15:0;}
B swap_xy(B v,int k){
    B t=0;
    for(int i=0;i<4;i++){
        int j=(k>=4?(i>>1)+2*(i&1):i)^(k&3);
        t|=((v>>j)&1)<<i;
    }
    return t;
}
B op(int k,B a,B b,B c){
    switch(k){
        case 0:return a&b;
        case 1:return a^b;
        case 2:return (a&c)|((15^a)&b);
        default:throw runtime_error("gate");
    }
}
struct Space {
    // 1 and 2 are X and Y, 3 an anonymous pin, 4 and 5 the live pair.
    // The first live value occupies the low four bits.
    vector<Options> slots[3];
    B images[64][256]{};
    unsigned marks[3][2][16][16]{};
    vector<Node> db;
    unordered_map<Bits,int,Hash> index[3];
    map<unsigned,Final> best;
    vector<vector<int>> queues;
    size_t visits=0,discard=0,evaluated=0;
    int cap,limit,pin_limit;
    Space(int c,int l,int p):queues(c+1),cap(c),limit(l),pin_limit(p){
        for(int t=0;t<64;t++)for(int v=0;v<256;v++){
            int a=swap_xy(v&15,t%8)^bit(t&8);
            int b=swap_xy(v>>4,t%8)^bit(t&16);
            images[t][v]=t&32?16*a+b:16*b+a;
        }
        for(int k=0;k<3;k++)for(int inv=0;inv<2;inv++)
        for(int p=0;p<16;p++)for(int g=0;g<16;g++){
            int lo=k==0?(g&~p):k==1?g:g&p;
            int hi=k==0?(g|p):k==1?(g|p):g;
            int h=lo+16*hi,f=p^bit(inv);
            unsigned m=0;
            if(lo==0)m|=1u<<f;
            if(hi==15)m|=1u<<(15-f);
            if((f==9&&h==113)||(f==6&&h==232))m|=1u<<16;
            if((f==9&&h==178)||(f==6&&h==212))m|=1u<<17;
            if(h==144||h==246)m|=1u<<18;
            if(h==178||h==212)m|=1u<<19;
            marks[k][inv][p][g]=m;
        }
        for(int n=0;n<=2;n++)enumerate(n);
        Node init;
        add(init.masks,0);
        db.push_back(init);
        queues[0].push_back(0);
    }
    void enumerate(int n){
        int m=n+3;
        for(int k=0;k<3;k++)for(int i=1;i<=m;i++)for(int j=1;j<=m;j++)
        for(int h=(k==2);h<=(k==2?m:0);h++){
            if(i==j&&j!=3)continue;
            if(k<2&&i>j)continue;
            if(k==2&&((i==h&&i!=3)||(j==h&&j!=3)))continue;
            int count=(i==3)+(j==3)+(h==3);
            if(count==2+(k==2))continue;
            for(int phase=0;phase<(k==0?4:k==1?1:8);phase++){
                if(k==2&&(phase&3))continue;
                if((i==3&&(phase&1))||(j==3&&(phase&2))||(h==3&&(phase&4)))continue;
                if(k==2&&j==3&&(phase&4))continue;
                Options q;
                q.ref={B(k),B(2*i+(phase&1)),B(2*j+((phase>>1)&1)),B(2*h+((phase>>2)&1))};
                q.pins=count;
                q.count=1<<count;
                for(int v:{i,j,h})if(v>=4)q.drop|=1<<(v-4);
                for(int v=0;v<(1<<(4*n));v++){
                    for(int w=0;w<q.count;w++){
                        int b=0;
                        auto get=[&](int r)->B{
                            switch(r){
                            case 0:return 0;
                            case 1:return 10;
                            case 2:return 12;
                            case 3:return bit((w>>b++)&1);
                            case 4:return v&15;
                            case 5:return v>>4;
                            }
                            throw runtime_error("index");
                        };
                        B a=get(i)^bit(phase&1),d=get(j)^bit(phase&2),e=get(h)^bit(phase&4);
                        q.table[w][v]=op(k,a,d,e);
                    }
                }
                slots[n].push_back(q);
            }
        }
        stable_sort(slots[n].begin(),slots[n].end(),[](auto& a,auto& b){
            return a.ref[0]<b.ref[0];
        });
    }
    // Coordinates can be complemented and exchanged freely. A pin
    // permutation does not change the set of possible assignments.
    Bits representative(const Node& z)const{
        Bits result=z.masks;
        int last=z.n==1?16:64;
        for(int t=1;t<last;t++){
            Bits x{};
            each(z.masks,[&](B u){add(x,images[t][u]);});
            if(x<result)result=x;
        }
        return result;
    }
    void record(int i,const Node& from,const Options& q,int keep){
        B k=q.ref[0];
        if(from.pins+q.pins>pin_limit)return;
        Node z;
        z.parent=i;
        z.pins=from.pins;
        z.cost=from.cost+fees[k];
        z.wires=from.wires+1;
        z.gate[0]=k;
        B h=0;
        for(int t=1;t<4;t++){
            B a=q.ref[t],r=a/2;
            if(r==3)a=B(8+2*z.pins++);
            if(r>=4){
                h=max(h,from.height[r-4]);
                a=from.line[r-4]^(a&1);
            }
            z.gate[t]=a;
        }
        z.n=keep<0?1:2;
        z.line[0]=wire+2*from.wires;
        z.height[0]=h+depth[k];
        if(keep>=0){
            z.line[1]=from.line[keep];
            z.height[1]=from.height[keep];
        }
        each(from.masks,[&](B u){
            B old=keep<0?0:keep==0?(u&15)<<4:u&240;
            for(int j=0;j<q.count;j++)add(z.masks,q.table[j][u]|old);
        });
        ++visits;
        auto c=representative(z);
        auto [it,made]=index[z.n].emplace(c,db.size());
        int id=it->second;
        if(made){
            db.push_back(z);
            queues[z.cost].push_back(id);
        }else if(z.attr()<db[id].attr()){
            if(z.cost!=db[id].cost)queues[z.cost].push_back(id);
            db[id]=z;
        }else discard++;
    }
    void extend(int i,const Node& z){
        for(const auto& q:slots[z.n]){
            if(z.cost+fees[q.ref[0]]>cap)break;
            int left=((1<<z.n)-1)&~q.drop;
            if(!left)record(i,z,q,-1);
            for(int j=0;j<z.n;j++)if((left&~(1<<j))==0)record(i,z,q,j);
        }
    }
    void pay(int i,const Node& z,int tr,B p,B g,int hp,int hg,int np,const Bits& m){
        for(int shape=0;shape<3;shape++){
            // The MUX carries propagate in two ticks. The two-gate
            // alternatives also depend on state for exactly two.
            int rate=z.cost+(shape?12:13);
            int carry=shape?(max(hg,hp+1)+1):(max(hp,hg)+2);
            for(int inv=0;inv<2;inv++){
                unsigned q=0;
                each(m,[&](B y){q|=marks[shape][inv][y&15][y>>4];});
                if((q&196608)!=196608)continue;
                ++evaluated;
                for(int guard=0;guard<=1;guard++){
                    if(np+guard>pin_limit)continue;
                    int raw=rate+3*guard;
                    unsigned supported=guard?(q|1u):(q&262143);
                    unsigned score=raw*1024+192+8*(carry+hp+2+guard)+np+guard;
                    auto& v=best[supported];
                    if(score<v.score)
                        v=Final{score,i,B(shape),B(inv),B(guard),B(tr),p,g};
                }
            }
        }
    }
    void finish(int i,const Node& z){
        if(!z.n||!z.pins)return;
        bool parity[2]{};
        each(z.masks,[&](B x){
            parity[0]|=(x&15)==9||(x&15)==6;
            parity[1]|=(x>>4)==9||(x>>4)==6;
        });
        for(int swap=0;swap<z.n;swap++){
            if(!parity[swap])continue;
            for(int t=0;t<32;t++){
                int inv=(t>>3)&1,invg=(t>>4)&1;
                B p=z.line[swap]^inv;
                int hp=z.height[swap];
                if(z.n==2){
                    Bits m{};
                    int tr=(t&7)|(swap?(inv<<4)|(invg<<3)|32:(inv<<3)|(invg<<4));
                    each(z.masks,[&](B u){add(m,images[tr][u]);});
                    pay(i,z,t&7,p,z.line[1-swap]^invg,hp,z.height[1-swap],z.pins,m);
                }else{
                    for(int w=1;w<=3;w++){
                        if(w==3&&invg)continue;
                        B g=w==3?8+2*z.pins:(w*2+invg);
                        Bits m{};
                        each(z.masks,[&](B u){
                            B y=images[t&15][u];
                            if(w==3){add(m,y);add(m,240+y);}
                            else add(m,y+16*((w==1?10:12)^bit(invg)));
                        });
                        pay(i,z,t&7,p,g,hp,0,z.pins+(w==3),m);
                    }
                }
            }
        }
    }
    void output()const{
        for(auto [mask,v]:best){
            const Node& z=db[v.id];
            vector<Gate> gates;
            for(int j=v.id;j;j=db[j].parent){
                auto g=db[j].gate;
                for(int k=1;k<4;k++)g[k]=flip(g[k],v.perm);
                gates.push_back(g);
            }
            reverse(gates.begin(),gates.end());
            // Pin counts may exceed seven, so derive from the graph.
            int pins=z.pins+(v.g>=8&&v.g<wire)+v.guard;
            auto push=[&](B op,B a,B b,B c=0)->B{
                gates.push_back(Gate{op,a,b,c});
                return B(wire+2*(gates.size()-1));
            };
            B p=v.p,g=v.g;
            B y=push(1,p^v.inv,6);
            if(v.guard)y=push(0,y,8+2*(pins-1));
            B h=v.kind==0?push(2,p,g,6):
              v.kind==1?push(0,g^1,push(0,p,6)^1)^1:
                        push(0,g,push(0,p^1,7)^1);
            auto wire_id=[=](B a){return a>=wire?a-wire+8+2*pins:int(a);};
            cout<<mask<<" "<<v.score<<" "<<pins<<" "<<wire_id(y)<<" "<<wire_id(h);
            for(auto gate:gates){
                cout<<" "<<int(gate[0]);
                for(int j=1;j<4;j++)cout<<" "<<wire_id(gate[j]);
            }
            cout<<"\n";
        }
    }
    void solve(){
        for(int c=0;c<=cap;c++){
            for(int i:queues[c]){
                Node item=db.at(i);
                if(item.cost!=c)continue;
                finish(i,item);
                extend(i,item);
                if(int(db.size())>limit)throw runtime_error("state cap");
            }
            if(!queues[c].empty())cerr<<"level "<<c<<" records "<<db.size()
                  <<" single "<<index[1].size()<<" visited "<<visits<<" eligible "<<evaluated
                  <<" sets "<<best.size()<<" cpu "<<double(clock())/CLOCKS_PER_SEC<<endl;
        }
        output();
    }
};
}
int main(int argc,char** argv){
    if(argc!=4)return 2;
    int limit=std::stoi(argv[1]),slots=std::stoi(argv[2]),pins=std::stoi(argv[3]);
    if(limit<6||limit>36||slots<200||slots>4000000||pins<1||pins>11)return 2;
    rel::Space m(limit,slots,pins);
    try {m.solve();}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
    return std::cout?0:1;
}
