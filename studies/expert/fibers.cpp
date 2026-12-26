// Bit-parallel support spectra for a two-output relation. All candidate
// gates are treated as new divisors. No expert, teacher, cost or witness
// is used. A support is feasible iff every group of indistinguishable
// assignments admits a common output. Different projections may use
// different witnesses so their feasible sets cannot replace the joint test.
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

namespace {
using U=std::uint64_t;
using Count=std::uint16_t;
constexpr int MAX=12, ROWS=256;
constexpr int start[]={0,4,6,8,10};

int unfold(int row){
    return row | (bool(row&5)<<4) | (bool(row&10)<<5)
               | (bool(row&3)<<6) | (bool(row&12)<<7)
               | (bool(row&9)<<8) | (bool(row&6)<<9);
}
struct Ref {int code,slot;};

template<int W> class Spectra {
    using Gates=std::array<U,W>;
    // A bit is set in accept[q][z] if the candidate's sub-class
    // with value z permits output q. An empty sub-class permits all q.
    struct Group {
        Gates accept[10][2];
        int common;
    };
    struct Frontier {
        Gates ok[4];
        int base;
    };
    int n,actions,words;
    Group pool[2*ROWS];
    Ref levels[MAX+1][ROWS];
    int where[1<<MAX];
    Count* data;
    Count* sign;
    U last;
    static inline unsigned bit(const U* src,int r) {
        return (src[r>>6]>>(r&63))&1U;
    }
    Gates truth(int x) const {
        Gates value{};
        int a=0;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            int u=x>>i&1,v=x>>j&1;
            int conjunction=(1-u)+2*(1-v);
            value[(a+conjunction)>>6]|=U(1)<<((a+conjunction)&63);
            if(u^v)value[(a+4)>>6]|=U(1)<<((a+4)&63);
            a+=5;
        }
        return value;
    }
    void conflict(Frontier& f,const Group& g){
        for(int h=0;h<4;h++){
            int mask=(1<<start[h+1])-(1<<start[h]);
            if(mask&g.common)continue;
            f.base&=~(1<<h);
            for(int l=0;l<W;l++){
                U a=0,b=0;
                for(int q=start[h];q<start[h+1];q++){
                    a|=g.accept[q][0][l];
                    b|=g.accept[q][1][l];
                }
                f.ok[h][l]&=a&b;
            }
        }
    }
    void merge(int a,int b,int id,Frontier& f){
        Group& out=pool[id];
        const Group& left=pool[a];
        const Group& right=pool[b];
        out.common=left.common&right.common;
        for(int h=0;h<10;h++)for(int z=0;z<2;z++)for(int k=0;k<W;k++)
            out.accept[h][z][k]=left.accept[h][z][k]&right.accept[h][z][k];
        conflict(f,out);
    }
    void visit(int count,int height,int begin,int free_id,const Frontier& current){
        // Save the count for the old signals and only the *additional*
        // subsets made sufficient by each proposed gate.
        for(int h=0;h<4;h++){
            Count* row=data+(h*(n+1)+height)*(actions+1);
            if(current.base>>h&1){++row[actions];continue;}
            for(int k=0;k<W;k++){
                U valid=current.ok[h][k];
                while(valid){
                    int a=__builtin_ctzll(valid);
                    ++row[64*k+a];
                    valid&=valid-1;
                }
            }
        }
        for(int j=begin;j<n;j++){
            int length=0,idx=free_id;
            Frontier next=current;
            Ref* out=levels[height-1];
            for(int r=0;r<count;r++){
                auto [code,slot]=levels[height][r];
                int key=code&~(1<<j);
                int& pos=where[key];
                if(pos<0){
                    pos=length;
                    out[length++]={key,slot};
                }else{
                    merge(out[pos].slot,slot,idx,next);
                    out[pos].slot=idx++;
                }
            }
            for(int r=0;r<length;r++)where[out[r].code]=-1;
            visit(length,height-1,j+1,idx,next);
        }
    }
public:
    explicit Spectra(int size,int length):n(size),actions(n*(n-1)*5/2),words(length) {
        std::fill_n(where,1<<n,-1);
        last=~U(0)>>(W*64-actions);
    }
    bool solve(const U* src,Count* result,Count* polarity) {
        data=result;sign=polarity;
        int count=0;
        for(int row=0;row<64*words;row++){
            int mask=0,x=0;
            for(int q=0;q<4;q++)mask|=bit(src+q*words,row)<<q;
            if(!mask)continue;
            int allowed=unfold(mask);
            for(int j=0;j<n;j++)x|=bit(src+(4+j)*words,row)<<j;
            Gates value=truth(x);
            for(int h=0;h<3;h++){
                int keep=(allowed>>(4+2*h))&3;
                if(keep==3)continue;
                // Disagreements with each signed single-output projection.
                int phase=(keep==2);
                for(int q=0;q<actions;q++)
                    ++sign[(2*h+(phase^int(value[q>>6]>>(q&63)&1)))*actions+q];
            }
            int& pos=where[x];
            if(pos<0){
                pos=count++;
                levels[n][pos]={x,pos};
                pool[pos].common=allowed;
            }else pool[pos].common&=allowed;
        }
        if(!count)return false;
        for(int i=0;i<count;i++)where[levels[n][i].code]=-1;
        Frontier first;
        first.base=15;
        for(auto& a:first.ok){a.fill(~U(0));a.back()=last;}
        for(int r=0;r<count;r++){
            Group& g=pool[r];
            if(!(g.common&15))return false;
            // All rows at this code have the same bit for every action.
            int x=levels[n][r].code;
            Gates value=truth(x);
            for(int k=0;k<10;k++)for(int w=0;w<W;w++){
                U accept=(g.common>>k&1)?~U(0):U(0);
                g.accept[k][0][w]=accept|value[w];
                g.accept[k][1][w]=accept|~value[w];
            }
        }
        visit(count,n,0,count,first);
        return true;
    }
};

template<int W> int run(int b,int n,int l,const U* src,Count* counts,Count* signs){
    auto state=std::make_unique<Spectra<W>>(n,l);
    int actions=n*(n-1)*5/2;
    for(int i=0;i<b;i++){
        if(!state->solve(src,counts,signs))return 0;
        src+=(4+n)*l;
        counts+=4*(n+1)*(actions+1);
        signs+=6*actions;
    }
    return 1;
}
}
extern "C" int spectra(int b,int n,int l,const U* src,Count* out,Count* signs){
    if(b<1||b>512||n<2||n>MAX||l<1||l>4||!src||!out||!signs)return 0;
    switch((n*(n-1)*5/2+63)/64){
#define SPECTRUM(W) case W:return run<W>(b,n,l,src,out,signs)
        SPECTRUM(1);SPECTRUM(2);SPECTRUM(3);SPECTRUM(4);SPECTRUM(5);SPECTRUM(6);
#undef SPECTRUM
    }
    return 0;
}
