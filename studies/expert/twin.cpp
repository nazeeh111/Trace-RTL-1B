// Exact short program synthesis for two distinct indispensable results.
// Preconditions are checked on every row before activating this teacher.
// At least one output must be visible by the penultimate instruction.
// An arbitrary final signed gate is matched against a residual care mask.
#include "../../forge/relation/suffix.cpp"
#include <array>
#include <limits>

namespace {
struct Instruction {
    int i,j,k;
    int used() const{return (1<<i)|(1<<j);}
};

// An AND may be physically emitted as AND/NAND or, by inverting both
// operands, NOR/OR. XOR/XNOR admit all four input phase assignments.
// For the chosen polarities, each mismatched wire costs a single inverter.
struct Assignment {
    int n,d,minimum,best;
    const Instruction* gates;
    const int* library;
    int roots[2];
    void extend(int t,int phases,int inversion,int area){
        if(area+(d-t)*minimum+__builtin_popcount(unsigned(inversion))*library[0]>=best)return;
        if(t==d){
            for(int r:roots){
                int j=r/2;
                inversion|=((r^(phases>>j))&1)<<j;
            }
            best=std::min(best,area+__builtin_popcount(unsigned(inversion))*library[0]);
            return;
        }
        if(t<0||t>=4)return;
        auto [i,j,k]=gates[t];
        for(int rotate=0;rotate<4;rotate+=(k==4?1:3)){
            int x=rotate^(k==4?0:k);
            int mask=inversion|(((x^(phases>>i))&1)<<i)|((((x>>1)^(phases>>j))&1)<<j);
            int first=k==4?5:(rotate?3:1);
            int polarity=k==4?((rotate^(rotate>>1))&1):int(rotate!=0);
            for(int inv=0;inv<2;inv++){
                extend(t+1,phases|((polarity^inv)<<(n+t)),mask,area+library[first+inv]);
            }
        }
    }
};

template<int L> class Twin {
    using B=Bits<L>;
    struct Choice {B y;Instruction op;int orientations;};
    struct Residual {B care,want;int root,h;};
    int n,d,count;
    int minimum;
    B x[12],r[4],mask,force[4],target[4];
    int eligible[12];
    Instruction program[4];
    Choice original[140],outputs[140];
    int originals=0,projected=0;
    const int* library;
    unsigned char *xor_table,*prices;
    int *record;
    inline B gate(int i,int j,int k) const{
        if(k==4)return x[i]^x[j];
        return (k&1?x[i]^mask:x[i])&(k&2?x[j]^mask:x[j]);
    }
    inline int fits(B v) const{
        unsigned code=0;
        for(int h=0;h<4;h++)if((v&force[h])==target[h])code|=1u<<h;
        return int(code);
    }
    inline bool repeat(B v,int length) const{
        B w=v^mask;
        if(v==B{} || w==B{})return true;
        for(int i=0;i<length;i++)if(x[i]==v||x[i]==w)return true;
        return false;
    }
    inline Residual remaining(B value,int wire,int h) const{
        int s=1<<(h&1),alt=s^3;
        int a=(h>>1)*s;
        B opposite=value^mask;
        B lo=(opposite&r[a])|(value&r[a^s]);
        B hi=(opposite&r[a^alt])|(value&r[a^alt^s]);
        B care=lo^hi;
        return {care,care&hi,2*wire+(h>>1),h&1};
    }
    void found(const Residual& z,int sign){
        int roots[2],front[4],size=0,xors=0,upper=0;
        roots[z.h]=z.root;
        roots[z.h^1]=2*(n+d-1)+sign;
        for(int i=0;i<d;i++){
            auto [a,b,k]=program[i];
            xors+=(k==4);
            if(b>=n)continue;
            // Any already executable operation can be commuted to the
            // front without changing the realized inverter requirements.
            int slot=5*(a*(2*n-a-1)/2+b-a-1)+k;
            front[size++]=slot;
            upper=std::max(upper,int(prices[slot]));
        }
        for(int i=0;i<size;i++){
            int j=front[i];
            xor_table[j]=std::min(xor_table[j],static_cast<unsigned char>(xors));
        }
        ++record[16];
        Assignment a{n,d,minimum,upper,program,library,{roots[0],roots[1]}};
        a.extend(0,0,0,0);
        for(int i=0;i<size;i++){
            int j=front[i];
            prices[j]=std::min(prices[j],static_cast<unsigned char>(a.best));
        }
        if(a.best<record[15]){
            for(int i=0;i<d;i++){
                record[3*i+1]=program[i].i;record[3*i+2]=program[i].j;record[3*i+3]=program[i].k;
            }
            record[13]=roots[0];record[14]=roots[1];record[15]=a.best;
        }
    }
    inline void match(const Residual& z,int a,int b){
        if(a>b)std::swap(a,b);
        for(int k=0;k<5;k++){
            B w=gate(a,b,k);
            B masked=w&z.care;
            if(masked==z.want){program[d-1]={a,b,k};found(z,0);}
            if((masked^z.care)==z.want){program[d-1]={a,b,k};found(z,1);}
        }
    }
    inline void finish(const Residual& z,int required,int width){
        if(!required){
            for(int i=0;i<width;i++)for(int j=i+1;j<width;j++)match(z,i,j);
            return;
        }
        int a=__builtin_ctz(unsigned(required));
        required&=required-1;
        if(!required){
            for(int i=0;i<width;i++)if(i!=a)match(z,i,a);
        }else if(!(required&(required-1))){
            match(z,a,__builtin_ctz(unsigned(required)));
        }
    }
    inline void attempt(const Choice& c,int w,int need,const Residual* earlier,int length){
        if(!length&&!c.orientations)return;
        // A repeated signal would give a strictly shorter program.
        if(repeat(c.y,w))return;
        program[d-2]=c.op;
        x[w]=c.y;
        int pending=need&~c.op.used();
        int b=c.orientations;
        while(b){
            int h=__builtin_ctz(unsigned(b));
            finish(remaining(c.y,w,h),pending,w+1);
            b&=b-1;
        }
        for(int j=0;j<length;j++){
            auto& item=earlier[j];
            int open=pending&~(1<<(item.root/2));
            if(!(open&(open-1)))finish(item,open|(1<<w),w+1);
        }
    }
    void tail(int need){
        int w=n+d-2;
        Residual earlier[8];int length=0;
        for(int v=n;v<w;v++){
            int b=eligible[v];
            while(b){
                int h=__builtin_ctz(unsigned(b));
                earlier[length++]=remaining(x[v],v,h);
                b&=b-1;
            }
        }
        // If neither output fits an earlier wire, an independent
        // penultimate instruction must come from the prefiltered list.
        const Choice* source=length?original:outputs;
        int total=length?originals:projected;
        for(int i=0;i<total;i++)attempt(source[i],w,need,earlier,length);
        for(int j=n;j<w;j++)for(int i=0;i<j;i++)for(int k=0;k<5;k++){
            B y=gate(i,j,k);
            attempt({y,{i,j,k},fits(y)},w,need,earlier,length);
        }
    }
    void prefix(int index){
        auto& a=original[index];
        x[n]=a.y;eligible[n]=a.orientations;program[0]=a.op;
        if(d==3){tail(1<<n);return;}
        // Canonical order for two independent gates. Both are credited
        // as possible first actions whenever this prefix has a solution.
        for(int j=index+1;j<originals;j++){
            auto& b=original[j];
            if(b.y==a.y||(b.y^a.y)==mask)continue;
            x[n+1]=b.y;eligible[n+1]=b.orientations;program[1]=b.op;
            tail(3<<n);
        }
        for(int i=0;i<n;i++)for(int k=0;k<5;k++){
            B y=gate(i,n,k);
            if(repeat(y,n+1))continue;
            x[n+1]=y;eligible[n+1]=fits(y);program[1]={i,n,k};
            tail(1<<(n+1));
        }
    }
public:
    int solve(int size,int limit,const U* src,const int* lib,int* info,
              unsigned char* xr,unsigned char* cost){
        n=size;count=n*(n-1)*5/2;
        library=lib;minimum=*std::min_element(lib+1,lib+7);
        xor_table=xr;prices=cost;record=info;
        std::fill_n(xr,count,255);std::fill_n(cost,count,255);
        std::fill_n(info,17,0);record[15]=255;
        for(int j=0;j<4;j++)std::copy_n(src+j*L,L,r[j].v);
        mask=r[0]|r[1]|r[2]|r[3];
        if((r[0]|r[3])==mask||(r[1]|r[2])==mask)return -2;
        for(int h=0;h<4;h++){
            int s=1<<(h&1),a=(h>>1)*s,alt=s^3;
            B lo=r[a]|r[a^alt],hi=r[a^s]|r[a^s^alt];
            force[h]=lo^hi;
            target[h]=hi&force[h];
        }
        if(fits(B{}))return -2;
        for(int j=0;j<n;j++){
            std::copy_n(src+(4+j)*L,L,x[j].v);
            if(fits(x[j]))return -2;
        }
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)for(int k=0;k<5;k++){
            B y=gate(i,j,k);
            if(repeat(y,n))continue;
            int m=fits(y);
            original[originals++]={y,{i,j,k},m};
            if(m)outputs[projected++]=original[originals-1];
        }
        for(d=2;d<=limit;d++){
            if(d==2)tail(0);
            else for(int i=0;i<originals;i++)prefix(i);
            if(record[16])return d;
        }
        return -1;
    }
};

template<int L> int call(int n,int limit,const U* src,const int* lib,int* p,
                          unsigned char* x,unsigned char* c) {
    Twin<L> solver;
    return solver.solve(n,limit,src,lib,p,x,c);
}
}

extern "C" int solve_twins(int batch,int n,int words,int limit,const U* src,const int* lib,
                           int* state,unsigned char* x,unsigned char* c){
    if(batch<=0||batch>1024||n<2||n>8||words<1||words>4||limit<2||limit>4||
       !src||!lib||!state||!x||!c)return 0;
    for(int j=0;j<7;j++)if(lib[j]<1||lib[j]>16)return 0;
    for(int i=0;i<batch;i++){
        switch(words){
            case 1:state[0]=call<1>(n,limit,src,lib,state,x,c);break;
            case 2:state[0]=call<2>(n,limit,src,lib,state,x,c);break;
            case 3:state[0]=call<3>(n,limit,src,lib,state,x,c);break;
            case 4:state[0]=call<4>(n,limit,src,lib,state,x,c);break;
        }
        int count=n*(n-1)*5/2;
        if(state[0]==0||state[0]>limit)return 0;
        src+=words*(n+4);state+=17;x+=count;c+=count;
    }
    return 1;
}
