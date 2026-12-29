// Supply per-coordinate necessary conditions and the exact coupled
// obligation without calling the synthesis or pricing routine.
#include "expand.cpp"

namespace {
M project(int k,U v){
    M mask=65535;
    constexpr int lo[]={85,51,15};
    constexpr int one[]={0xaaaa,0xcccc,0xf0f0,0xff00};
    for(int j=0;j<4;++j){
        int r=(v>>(8*j))&255;
        if(!(r&lo[k]))mask&=one[j];
        if(!(r&~lo[k]))mask&=~one[j];
    }
    return mask;
}
}

extern "C" int separate(int n,int count,const int* rules,const int* alphabets,
             const U* functions,U* obligations,M* projected){
    if(n<1||n>Max||count<0)return -1;
    std::array<Mode,Max> logic;
    for(int i=0;i<count;i++){
        for(int j=0;j<n;j++){
            logic[j].initialize(rules+2*j,alphabets+4*i);
            auto v=obligations+6*(n*i+j);
            if(!logic[j].project(functions+4*i,v))return -2;
            auto p=projected+3*(n*i+j);
            for(int k=0;k<3;k++){
                M a=0;
                for(int t=0;t<6;t++)if(v[t])a|=project(k,v[t]);
                if(!a)return -3;
                p[k]=a;
            }
            logic[j]=Mode{};
        }
    }
    return 0;
}
