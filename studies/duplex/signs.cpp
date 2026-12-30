// The same repeated circuit can consume either polarity of either
// operand, in either order. Both roots are signed independently.
// An additional inversion of the incoming state is redundant because
// every instruction already permits coherent state renaming.
#include "hinge.cpp"

namespace {
struct Permutations {
    M code[8][65536];
    Permutations(){
        for(int p=0;p<8;p++){
            int small[256]={};
            for(int f=0;f<256;f++)for(int i=0;i<8;i++){
                int j=p&4?(i&4)|((i&1)<<1)|((i&2)>>1):i;
                j^=p&3;
                small[f]|=((f>>j)&1)<<i;
            }
            for(int i=0;i<65536;i++)
                code[p][i]=small[i&255]|(small[i>>8]<<8);
        }
    }
    void cover(const U* lookup,int value,U* bits)const{
        for(int i=0;i<8;i++){
            int x=code[i][value];
            bits[i]|=lookup[4*x];
            bits[8+i]|=lookup[4*(x^255)];
            bits[16+i]|=lookup[4*(x^65280)];
            bits[24+i]|=lookup[4*(x^65535)];
        }
    }
};
const Permutations permutations;
}

extern "C" int signed_domains(int n,const B* programs,const U* lookup,U* result){
    if(n<=0)return -1;
    std::fill_n(result,32*n,0);
    for(int i=0;i<n;i++){
        Net a;
        if(!a.load(programs+SIZE*i))return i;
        for(int word=0;word<(1<<a.q);word++){
            Wires p;
            p.v[1]=170;p.v[2]=204;p.v[3]=240;
            for(int k=0;k<a.q;k++)p.v[4+k]=word>>k&1?255:0;
            permutations.cover(lookup,p.run(a,a.start()),result+32*i);
        }
    }
    return n;
}

