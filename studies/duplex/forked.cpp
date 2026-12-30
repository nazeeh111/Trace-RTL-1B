// Build a two-output programmable cell as a formula with a live tap.
// The outer formula can mention the tap repeatedly. Its value and all
// its control settings must agree at every mention, including carry.
#define main standalone_formulas
#include "formulas.cpp"
#undef main
#include <map>
struct Ignore:std::streambuf {int overflow(int c) override{return c;}};

// W is shared sum/propagate. G is the tap or its dependent formula.
// Two orientations for the emitted parity and three choices for carry:
// W ? S : G, G | (W & S), and G & (W | S).
struct Costs {
    int bill=1000,pins=1000,shape=0,swap=0;
    std::string x,y;
};

struct Domains {
    unsigned cover[6][16][16]{};
    std::map<unsigned,Costs> database;
    uint64_t pairs=0;
    Domains(){
        for(int k=0;k<6;k++)for(int w=0;w<16;w++)for(int g=0;g<16;g++){
            const int inv=k%2,op=k/2;
            int lo=op==0?(g&~w):op==1?g:(g&w);
            int hi=op==0?(g|w):op==1?(g|w):g;
            int total=lo+16*hi;
            int f=w^(inv?15:0);
            unsigned mask=1U; // the gated result can always be zero
            if(!lo)mask|=1U<<f;
            if(hi==15)mask|=1U<<(15^f);
            if((f==9&&total==113)||(f==6&&total==232))mask|=1U<<16;
            if((f==9&&total==178)||(f==6&&total==212))mask|=1U<<17;
            if(total==144||total==246)mask|=1U<<18;
            if(total==178||total==212)mask|=1U<<19;
            cover[k][w][g]=mask;
        }
    }
    void attempt(const Entry& x,const Entry& y,int limit){
        int pins=x.pins+y.pins+1;
        int sum=x.cost+y.cost;
        if(pins>11||sum+15>limit||x.bits.size()*y.bits.size()<2)return;
        ++pairs;
        unsigned seen[2][6]={};
        for(int a:x.bits)for(int b:y.bits){
            int p=a&15;
            int q=((b&~p)|((b>>4)&p))&15;
            for(int i=0;i<6;i++){
                seen[0][i]|=cover[i][p][q];
                seen[1][i]|=cover[i][q][p];
            }
        }
        for(int d=0;d<2;d++)for(int i=0;i<6;i++){
            int money=sum+(i<2?16:15);
            if(money>limit)continue;
            unsigned supported=seen[d][i];
            if((supported&196608)!=196608)continue;
            Costs& r=database[supported];
            if(std::tie(money,pins)<std::tie(r.bill,r.pins))
                r=Costs{money,pins,i,d,x.expr,y.expr};
        }
    }
};
int main(int argc,char** argv){
    if(argc!=4)return 1;
    int cap=std::stoi(argv[1]),pins=std::stoi(argv[2]),limit=std::stoi(argv[3]);
    Generate build(cap,pins);
    Ignore ignore;
    auto before=std::cout.rdbuf(&ignore);
    build.generate();
    std::cout.rdbuf(before);
    Domains d;
    size_t bases=0;
    for(int i=0;i<=cap;i++)for(const Entry& x:build.price[i]){
        bool valid=true;
        for(int a:x.bits)if((a>>4)!=(a&15))valid=false;
        if(!valid)continue;
        ++bases;
        for(int j=0;j<=std::min(cap,limit-15-i);j++)for(const Entry& y:build.price[j])
            d.attempt(x,y,limit);
    }
    for(auto& item:d.database){
        const Costs& v=item.second;
        std::cout<<item.first<<" "<<v.bill<<" "<<v.pins<<" "<<v.shape<<" "<<v.swap<<" "
                 <<v.x<<" "<<v.y<<"\n";
    }
    std::cerr<<"done "<<bases<<" "<<d.pairs<<" "<<d.database.size()<<" "
             <<double(clock())/CLOCKS_PER_SEC<<std::endl;
    if(!std::cout)return 1;
    return 0;
}
