// Exact signed binary-cell implementation cost for a given short program.
// Keep one producer per instruction. A wire with clients in two different
// polarities needs one local inverter, however many clients it has.
#include <algorithm>
#include <array>
#include <cstdint>
#include <climits>
#include <tuple>

namespace {
struct Option {
    int price,code;
    unsigned inv,phase;
    bool operator<(const Option& b)const{
        return std::tie(price,code)<std::tie(b.price,b.code);
    }
};
struct Plan {
    int n,d;
    const int* gate;
    const int* lib;
    const int* roots;
    int* output;
    int floor[11]={};
    int selected[10]={};
    int best=INT_MAX;
    static unsigned flip(int p,unsigned phase){
        if(p<0)return 0;
        return ((unsigned(p)^(phase>>(p>>1)))&1u)<<(p>>1);
    }
    void visit(int t,unsigned phase,unsigned inv,int cost){
        if(cost+floor[t]>=best)return;
        if(t==d){
            unsigned active=inv|flip(roots[0],phase)|flip(roots[1],phase);
            int total=cost+lib[0]*__builtin_popcount(active^inv);
            if(total<best){
                best=total;
                output[0]=best;
                output[1]=static_cast<int>(active);
                std::copy_n(selected,d,output+2);
            }
            return;
        }
        if(t<0||t>=10)return;
        int i=gate[3*t],j=gate[3*t+1],k=gate[3*t+2];
        Option opts[8];
        int count=0;
        for(int rotation=0;rotation<4;rotation+=k==4?1:3){
            int input=(k==4?0:k)^rotation;
            unsigned opposite=flip(i*2+(input&1),phase)|flip(j*2+(input>>1),phase);
            unsigned needed=opposite|inv;
            int level=cost+lib[0]*__builtin_popcount(needed^inv);
            int cell=k==4?5:(rotation?3:1);
            int phase_out=k==4?((rotation^(rotation>>1))&1):(rotation!=0);
            for(int b=0;b<2;b++){
                unsigned value=phase|(unsigned(b^phase_out)<<(n+t));
                int code=(cell+b)*8+input*2+(phase_out^b);
                Option row{level+lib[cell+b],code,needed,value};
                if(row.price+floor[t+1]>=best)continue;
                int at=count++;
                while(at && row<opts[at-1]){opts[at]=opts[at-1];--at;}
                opts[at]=row;
            }
        }
        for(int i=0;i<count;i++){
            auto& current=opts[i];
            selected[t]=current.code;
            visit(t+1,current.phase,current.inv,current.price);
        }
    }
    int solve(){
        if(n<1||n>20||d<0||d>10)return 0;
        for(int j=0;j<2;j++)if(roots[j]<-2||roots[j]>=2*(n+d))return 0;
        for(int t=d-1;t>=0;t--){
            int i=gate[t*3],j=gate[t*3+1],k=gate[t*3+2];
            if(i<0||j<=i||j>=n+t||k<0||k>4)return 0;
            int low=k==4?std::min(lib[5],lib[6]):*std::min_element(lib+1,lib+5);
            floor[t]=floor[t+1]+low;
        }
        visit(0,0,0,0);
        return best!=INT_MAX;
    }
};
}

extern "C" int phases(int b,const int* src,const int* lib,int* out){
    if(!src||!lib||!out||b<1||b>262144)return 0;
    for(int j=0;j<7;j++)if(lib[j]<1||lib[j]>1024)return 0;
    for(int k=0;k<b;k++){
        Plan solve{src[0],src[1],src+4,lib,src+2,out};
        if(!solve.solve())return 0;
        src+=34;out+=12;
    }
    return 1;
}
