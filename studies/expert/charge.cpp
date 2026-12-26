// Reuse the frozen packed truth vector type and shortest-depth oracle.
// The original source and solver are unmodified.
#include "../../forge/relation/suffix.cpp"
#include <array>
#include <stdexcept>

namespace {
struct Op { int i,j,k; };

// Fixed grammar: retain one two-input cell per binary instruction,
// one drive strength, one optional inverter per signal. Primary inputs
// arrive in the supplied polarity. Wires and Boolean constants are free.
struct Price {
    const int* lib;
    int n,d;
    Op ops[3];
    int floor;
    int best;
    int other;
    int final_phase;
    int inversion(int code,int phases) const {
        if(code<2)return 0;
        int signal=code/2-1;
        return ((code^((phases>>signal)&1))&1)<<signal;
    }
    void assign(int step,int phases,int extra,int amount) {
        if(amount+(d-step)*floor+__builtin_popcount(unsigned(extra))*lib[0]>=best)return;
        if(step==d) {
            int mask=extra|inversion(other,phases)|inversion(2*(n+d)+final_phase,phases);
            best=std::min(best,amount+__builtin_popcount(unsigned(mask))*lib[0]);
            return;
        }
        if (step<0 || step>=3)return;
        auto [i,j,k]=ops[step];
        for(int flip=0;flip<=3;flip+=(k==4?1:3)) {
            int s=flip^(k==4?0:k);
            int active=extra|inversion(2*(i+1)+(s&1),phases)|
                              inversion(2*(j+1)+(s>>1),phases);
            for(int neg=0;neg<=1;++neg) {
                int p=neg^(k==4?((flip&1)^(flip>>1)):(flip&1));
                int index=(k==4?5:(flip?3:1))+neg;
                assign(step+1,phases|(p<<(n+step)),active,amount+lib[index]);
            }
        }
    }
    void charge(int z,int v) {
        final_phase=z;
        other=v;
        assign(0,0,0,0);
    }
};

template<int L> class Teacher {
    using B=Bits<L>;
    B r[4],mask,x[2*(MAX+4)];
    Price price;
    int n,d;
    B gate(int i,int j,int k) const {
        int a=2*i+2,b=2*j+2;
        if(k==4)return x[a]^x[b];
        return x[a+(k&1)]&x[b+(k>>1)];
    }
    bool put(int count,B z) {
        int end=2*(count+1);
        for(int k=0;k<end;++k)if(x[k]==z)return false;
        x[end]=z;
        x[end+1]=z^mask;
        return true;
    }
    void finish(B z,int missing) {
        B nz=z^mask;
        for(int mode=0;mode<4;++mode) {
            int step=(mode&1)?2:1;
            int phase=mode>>1;
            int off=phase*step;
            int alternate=3^step;
            B low=(nz&r[off])|(z&r[off^step]);
            B high=(nz&r[off^alternate])|(z&r[off^step^alternate]);
            if(!((low|high)==mask))continue;
            B care=low^high;
            B want=care&high;
            int begin=missing?2*(__builtin_ctz(unsigned(missing))+1):0;
            int end=missing?begin+2:2*(n+d);
            for(int t=begin;t<end;++t)if((x[t]&care)==want)price.charge(phase,t);
            if(!missing) {
                if((z&care)==want)price.charge(phase,2*(n+d));
                if((nz&care)==want)price.charge(phase,2*(n+d)+1);
            }
        }
    }
    void rest(int step,int required) {
        if(step<1 || step>=3)return;
        int live=n+step;
        for(int i=0;i<live;++i)for(int j=i+1;j<live;++j) {
            int missing=required&~((1<<i)|(1<<j));
            if(step+1==d && (missing&(missing-1)))continue;
            for(int k=0;k<5;++k) {
                if(price.best==d*price.floor)return;
                B z=gate(i,j,k);
                price.ops[step]={i,j,k};
                if(step+1==d)finish(z,missing);
                else if(put(live,z))rest(step+1,missing|(1<<live));
            }
        }
    }
public:
    Teacher(int size,int depth,const U* src,const int* cells):price{},n(size),d(depth) {
        price.n=n;
        price.d=d;
        price.lib=cells;
        price.floor=*std::min_element(cells+1,cells+7);
        for(int j=0;j<4;j++)std::copy(src+j*L,src+(j+1)*L,r[j].v);
        mask=r[0]|r[1]|r[2]|r[3];
        x[0]=B{};
        x[1]=mask;
        for(int k=0;k<n;++k) {
            std::copy(src+(k+4)*L,src+(k+5)*L,x[2*k+2].v);
            x[2*k+3]=x[2*k+2]^mask;
        }
    }
    void score(const unsigned char* allowed,unsigned char* costs) {
        int a=-1;
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)for(int k=0;k<5;++k) {
            ++a;
            costs[a]=255;
            if(allowed[a]==255)continue;
            if(!put(n,gate(i,j,k)))continue;
            price.best=255;
            price.ops[0]={i,j,k};
            rest(1,1<<n);
            costs[a]=static_cast<unsigned char>(price.best);
        }
    }
};
}

extern "C" int price_suffix(int b,int n,int length,const U* src,const int* depths,
            const unsigned char* allowed,const int* cells,unsigned char* result) {
    if(b<1 || n<2 || n>MAX || length<1 || length>4 || !src || !depths || !allowed || !cells || !result)return 0;
    for(int k=0;k<7;++k)if(cells[k]<=0 || cells[k]>16)return 0;
    for(int j=0;j<b;++j) {
        int d=depths[j];
        if(d!=2 && d!=3)return 0;
        switch(length) {
            case 1:Teacher<1>(n,d,src,cells).score(allowed,result);break;
            case 2:Teacher<2>(n,d,src,cells).score(allowed,result);break;
            case 3:Teacher<3>(n,d,src,cells).score(allowed,result);break;
            case 4:Teacher<4>(n,d,src,cells).score(allowed,result);break;
        }
        src+=length*(4+n);
        int m=5*n*(n-1)/2;
        allowed+=m;
        result+=m;
    }
    return 1;
}
