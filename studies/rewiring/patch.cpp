// Exact control re-binding of local fanout cones. Operate on all four
// valuations of the two data bits simultaneously. The 4096 possible
// output functions index a specification-specific table of covered
// instruction classes. Use the union over scalar assignments, never
// the union over data bits.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cmath>

namespace {
using U=uint64_t;
using B=uint8_t;
using H=uint16_t;
using Word=uint32_t;
constexpr int MAX=96;
constexpr int PINS=14;
constexpr int FIELDS=12;
constexpr int K=4;

int count(U a){return __builtin_popcountll(a);}

int lookup(int a,int b,int c){return a|(b<<4)|(c<<8);}

bool accept(Word m,int x,int y,int z){
    for(int i=0;i<4;++i){
        int word=((x>>i)&1)|(((y>>i)&1)<<1)|(((z>>i)&1)<<2);
        if((m>>(8*i+word)&1u)==0u)return false;
    }
    return true;
}

struct Registry {
    int n;
    U wanted;
    U support[4096]{};
    U phase[4096][K]{};
    explicit Registry(int n,const Word* spec):n(n),wanted(n==64?~0ULL:(1ULL<<n)-1){
        for(int i=0;i<n;++i){
            for(int p=0;p<K;++p){
                Word m=spec[4*i+p];
                if(!m)continue;
                for(int v=0;v<4096;++v)if(accept(m,v&15,(v>>4)&15,v>>8)){
                    support[v]|=1ULL<<i;
                    phase[v][p]|=1ULL<<i;
                }
            }
        }
    }
};

inline int apply(int k,int a,int b,int c){
    if(k==0)return a&b;
    if(k==1)return a^b;
    if(k==2)return (~a&b)|(a&c);
    return a;
}

struct Circuit {
    int q,n,base,size;
    const int* row;
    const int* out;
    std::vector<B> value;
    int tap[3];
    Circuit(int q,int n,const int* rows,const int* roots)
    :q(q),n(n),base(q+3),size(1<<q),row(rows),out(roots),value((2*(base+n)+4)*size){
        for(int j=0;j<3;++j)tap[j]=out[j];
    }
    B* values(int lit){return value.data()+lit*size;}
    bool build(){
        for(int i=0;i<base;++i){
            B* x=values(i*2);
            B* y=values(i*2+1);
            for(int t=0;t<size;++t){
                int v=i==0?0:i==1?10:i==2?12:15*((t>>(i-3))&1);
                x[t]=B(v);y[t]=B(v^15);
            }
        }
        for(int i=0;i<n;++i){
            int a=row[4*i+1],b=row[4*i+2],c=row[4*i+3],k=row[4*i];
            if(k<0||k>2||std::min({a,b,c})<0||std::max({a,b,c})>=2*(i+base))return false;
            for(int t=0;t<size;++t){
                int v=apply(k,values(a)[t],values(b)[t],values(c)[t]);
                values(2*(base+i))[t]=B(v);
                values(2*(base+i)+1)[t]=B(v^15);
            }
        }
        for(int j:tap)if(j<0||j>=2*(base+n))return false;
        return true;
    }
    int result(int t){return lookup(values(tap[0])[t],values(tap[1])[t],values(tap[2])[t]);}

    // Cut i once. For a replacement f, every downstream truth value
    // equals its negative cofactor XOR f times the Boolean derivative.
    void cofactors(int i,B* buf){
        B saved[2*(MAX+PINS+3)]{};
        for(int t=0;t<size;++t){
            for(int j=0;j<2*(base+i);++j)saved[j]=values(j)[t];
            for(int x=0;x<=1;++x){
                saved[2*(base+i)]=15*x;
                saved[2*(base+i)+1]=15*(1-x);
                for(int l=i+1;l<n;++l){
                    const int* p=row+4*l;
                    int u=apply(p[0],saved[p[1]],saved[p[2]],saved[p[3]]);
                    saved[2*(base+l)]=u;saved[2*(base+l)+1]=u^15;
                }
                for(int j=0;j<3;j++){
                    B v=saved[tap[j]];
                    buf[(3*x+j)*size+t]=v^(x?buf[j*size+t]:0);
                }
            }
        }
    }
};

struct Bound {
    const Registry& r;
    Circuit& c;
    const B* f;
    int active[3]{},tag=0;
    int recent[4096]{};
    Bound(const Registry& r,Circuit& c,const B* f):r(r),c(c),f(f){}
    void test(int k,int a,int b,int d,int* record,U* patterns){
        const int n=c.size;
        B* x=c.values(a);
        B* y=c.values(b);
        B* z=c.values(d);
        int alt=0,distinct=0,flex=0;
        U ok=0,many=0,usable=0;
        ++tag;
        for(int i=0;i<n;++i){
            int h=apply(k,x[i],y[i],z[i]);
            int word=lookup(f[i]^(h&f[3*n+i]),f[n+i]^(h&f[4*n+i]),f[2*n+i]^(h&f[5*n+i]));
            U hit=r.support[word];
            many|=ok&hit;ok|=hit;
            alt+=hit!=0;
            flex+=count(hit);
            if(recent[word]!=tag){
                recent[word]=tag;
                distinct++;
                usable+=hit!=0;
            }
        }
        record[0]=count(ok);
        record[1]=count(many);
        record[2]=alt;
        record[3]=distinct;
        record[4]=int(usable);
        record[5]=flex;
        *patterns=ok;
    }
};
}

extern "C" int screen_edits(int q,int n,int m,const Word* spec,const int* row,
    const int* out,int count,const int* edits,int* result,U* patterns){
    if(q<0||q>PINS||n<1||n>MAX||m<1||m>64||count<1||count>200000||!spec||!row||
         !out||!edits||!result||!patterns)return -1;
    Registry r(m,spec);
    Circuit c(q,n,row,out);
    if(!c.build())return -2;
    std::vector<B> cof(6*c.size);
    Bound scope(r,c,cof.data());
    int last=-1,total=0;
    for(int j=0;j<count;++j){
        const int *e=edits+5*j;
        int i=e[0],k=e[1],x=e[2],y=e[3],z=e[4];
        if(i<0||i>=n||k<0||k>3||std::min({x,y,z})<0||std::max({x,y,z})>=2*(i+c.base))return -3;
        if(i!=last){c.cofactors(i,cof.data());last=i;}
        scope.test(k,x,y,z,result+6*j,patterns+j);
        total+=patterns[j]==r.wanted;
    }
    return total;
}

extern "C" int assignment(int q,int n,int m,const Word* spec,const int* row,
    const int* out,U* patterns,H* tables){
    if(q<0||q>PINS||n<0||n>MAX||m<1||m>64||!spec||!row||!out||!patterns||!tables)return -1;
    Registry r(m,spec);
    Circuit c(q,n,row,out);
    if(!c.build())return -2;
    U accept=0;
    for(int t=0;t<c.size;t++){
        int word=c.result(t);
        tables[t]=word;
        for(int p=0;p<K;p++)patterns[4*t+p]=r.phase[word][p];
        accept|=r.support[word];
    }
    return count(accept);
}
