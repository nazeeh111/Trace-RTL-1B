// Reverse an arbitrary readout, allowing logic instructions to use a
// stationary state or a readout invariant under either incoming state.
// Reuse the ordered relation solver. No synthesis cost enters legality.
#include "../weave/contracts.cpp"
#include <cstring>
#include <unordered_map>

namespace {
U spread(int i){
    U v=0;
    for(int j=0;j<4;j++) if(i>>j&1) v|=U(255)<<(8*j);
    return v;
}
struct Mode {
    U data[2]{},step[2]{},carry[2]{};
    bool recurrent=false;
    void initialize(const int* rule,const int* alphabet){
        recurrent=rule[0]!=0;
        for(int i=0;i<2;i++){
            data[i]=spread(rule[1]>>(4*i));
            step[i]=spread(rule[0]>>(4*i));
            for(int j=0;j<8;j++){
                int x=alphabet[j&3];
                if(x==2||(x==1&&i))carry[i]|=U(1)<<j;
            }
            carry[i]*=0x01010101u;
        }
    }
    bool project(const U* f,U* dst)const{
        bool active=false;
        for(int j=0;j<2;j++){
            U low=f[2*j],high=f[2*j+1];
            if(recurrent){
                // Mode zero is the mathematical carry, mode one its
                // complement at all boundaries, including the initial bit.
                dst[3*j]=~((low^data[0])|(high^data[1])|
                           (carry[0]^step[0])|(carry[1]^step[1]));
                dst[3*j+1]=~((high^data[0])|(low^data[1])|
                           (~carry[1]^step[0])|(~carry[0]^step[1]));
                dst[3*j+2]=0;
            }else{
                dst[3*j]=~((low^data[0])|carry[0]);
                dst[3*j+1]=~((high^data[0])|~carry[1]);
                dst[3*j+2]=~((low^data[0])|(high^data[0]));
            }
            for(int k=0;k<3;k++){
                U& mask=dst[3*j+k];
                if(!valid(mask)) mask=0;
                else active=true;
            }
        }
        return active;
    }
};

struct Circuit {
    std::array<Mode,Max> mode;
    int n;
    Circuit(int n,const int* rules,const int* alphabet):n(n){
        for(int i=0;i<n;i++)mode[i].initialize(rules+2*i,alphabet);
    }
    bool evaluate(const U* f,U* dst)const{
        for(int j=0;j<n;j++)if(!mode[j].project(f,dst+6*j))return false;
        return true;
    }
};
}

extern "C" int filter(int n,int count,const int* rules,const int* alphabet,
                     const U* functions,int* idx){
    if(n<=0||n>Max||count<0)return -1;
    Circuit c(n,rules,alphabet);
    std::array<U,6*Max> v{};
    int k=0;
    for(int i=0;i<count;i++)
        if(c.evaluate(functions+i*4,v.data()))idx[k++]=i;
    return k;
}

extern "C" int decode(int n,int count,int size,int vocab,int depth,
                    const int* rules,const int* alphabet,const U* functions,
                    const M* bank,const int* prices,const Byte* trans,
                    const int* choices,const int* fees,const int* paths,
                    int* output,float* features,U* debug){
    if(n<=0||n>Max||count<0||size<=0||depth<0||depth>12||vocab<=0)return -1;
    try{
        Circuit c(n,rules,alphabet);
        Palette p{bank,prices,size};
        Solver solver(p,n);
        Gates gates{trans,choices,fees};
        std::array<Row,Max> one,two;
        int feasible=0;
        for(int j=0;j<count;j++){
            auto q=output+j*(18+2*n);
            q[0]=-1;
            U* v=debug+6*n*j;
            if(!c.evaluate(functions+4*j,v))continue;
            auto before=one.data(),after=two.data();
            for(int i=0;i<n;i++){
                before[i].alternatives.clear();
                for(int k=0;k<6;k++)before[i].put({v[i*6+k],U(k)});
            }
            int paid=0;
            bool ok=true;
            for(int t=0;t<depth;t++){
                int cmd=paths[depth*j+t];
                if(cmd==-1)break;
                if(cmd<0||cmd>=vocab)return -2;
                paid+=fees[cmd];
                for(int i=0;i<n;i++){
                    // Six branches need three bits, so the first scalar
                    // goes at bit 3 (the older solver started at bit 2).
                    gates.apply(cmd,before[i],after[i],t+1);
                    if(after[i].alternatives.empty()){ok=false;break;}
                }
                if(!ok)break;
                std::swap(before,after);
            }
            if(!ok)continue;
            Guess r;
            if(!solver.solve(before,r,q+12,features+16*j))return -3;
            q[0]=r.value+paid;
            q[1]=r.value;
            q[2]=r.unionbound;
            for(int k=0;k<3;k++){
                q[3+k]=r.sets[k];
                q[6+k]=r.costs[k];
                q[9+k]=r.ord[k];
            }
            for(int i=0;i<n;i++){
                q[18+2*i]=r.tables[i];
                q[19+2*i]=int(r.branches[i]);
            }
            ++feasible;
        }
        return feasible;
    }catch(...){return -4;}
}
