// Exact AND graph and binary completion for many assignments. The score
// counts common gates, one per fanout-free mux cover and coarse fanout.
// Independently tested against Python generation and pruning before use.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>
#include <stdexcept>
using std::vector;
struct Gate{
    int a=0,b=0,level=0,refs=0;
    bool inside=false;
};
struct Bucket{uint64_t key=0;int lit=0,epoch=0;};
struct Emit{
    int n,epoch=0,mask=0;
    vector<Gate> gates;
    vector<Bucket> dict;
    Emit(int n,int limit):n(n){
        int cap=512;
        while(cap<=2*limit)cap*=2;
        mask=cap-1;dict.resize(cap);gates.reserve(n+limit+1);
    }
    void start(){epoch++;gates.clear();gates.resize(n+1);}
    int land(int a,int b){
        if(a>b)std::swap(a,b);
        if(!a||a==(b^1))return 0;
        if(a==1||a==b)return b;
        uint64_t key=(uint64_t(a)<<32)|unsigned(b);
        unsigned p=(uint32_t(a)*0x9e3779b1U)^(uint32_t(b)*0x85ebca6bU);
        p=(p^(p>>16))&mask;
        while(dict[p].epoch==epoch){
            if(dict[p].key==key)return dict[p].lit;
            p=(p+1)&mask;
        }
        if(gates.size()>=200000||int(gates.size())-n>=mask/2)
            throw std::overflow_error("gate bound");
        int tag=2*int(gates.size());
        dict[p]={key,tag,epoch};
        gates.push_back(Gate{a,b,1+std::max(gates[a>>1].level,gates[b>>1].level)});
        return tag;
    }
    int lor(int a,int b){return land(a^1,b^1)^1;}
    int mux(int s,int a,int b){
        if(a==b)return a;
        if((a^b)==1){
            int phase=(s^a)&1;
            a&=~1;s&=~1;
            return land(lor(a,s),land(a,s)^1)^phase;
        }
        return lor(land(s^1,a),land(s,b));
    }
    int join(int s,int a,int b){
        if(a==b)return a;
        int ones=(a==1)+(b==1),zeros=(a==0)+(b==0);
        int flip=ones>zeros||(ones==zeros&&(a&1));
        return mux(s,a^flip,b^flip)^flip;
    }
    int select(int data,const int* inverse,int length,int bit,int rev=0){
        rev=(inverse[0]>>bit)&1;
        if(length==1)return rev;
        // The selector normalizes the first truth bit of every cofactor.
        int left=select(data,inverse,length/2,bit);
        int right=select(data,inverse+length/2,length/2,bit);
        int k=__builtin_ctz(unsigned(length));
        return mux((data+k)*2,left^rev,right^rev)^rev;
    }
    void measure(int w,const int* out,int* dst){
        int levels=0;
        for(int j=0;j<w;j++){
            Gate& r=gates[out[j]>>1];r.refs++;levels=std::max(levels,r.level);
        }
        int size=0,muxes=0,extra=0;
        for(int i=int(gates.size())-1;i>n;i--)if(gates[i].refs){
            size++;
            gates[gates[i].a>>1].refs++;gates[gates[i].b>>1].refs++;
        }
        for(int i=int(gates.size())-1;i>=0;i--){
            const Gate& g=gates[i];
            extra+=std::max(0,g.refs-4);
            if(i<=n||!g.refs||g.inside||!(g.a&g.b&1)||std::min(g.a,g.b)/2<=n)continue;
            Gate &a=gates[g.a>>1],&b=gates[g.b>>1];
            if(a.refs==1&&b.refs==1&&((a.a^b.a)==1||(a.a^b.b)==1||(a.b^b.a)==1||(a.b^b.b)==1)){
                a.inside=true;b.inside=true;muxes++;
            }
        }
        dst[0]=size;dst[1]=levels;dst[2]=muxes;dst[3]=extra;
        dst[4]=3*size-2*muxes+extra+levels;
    }
};
extern "C" int swap_values(int data,int k,int w,const int* input,int pivot,int reverse,int num,
                           const int* perms,int* results){
    if(data<=0||data>100000||k<2||k>7||w<1||w>512||!input||!perms||
       !results||pivot<0||pivot>=k||reverse<0||reverse>1||num<=0||num>100000)return 0;
    int m=1<<(k-1);
    for(int i=0;i<2*m*w;i++)if(input[i]<0||input[i]>2*data+1)return 0;
    Emit graph(data+k,3*(2*m)*(k+w));
    int bit=1<<pivot;
    auto low=[&](int i){return (i&(bit-1))+2*(i&~(bit-1))+reverse*bit;};
    vector<int> rows(m*w),key(k-1),code(2*m);
    int select=2*(data+pivot+1)+reverse;
    try{
        for(int h=0;h<num;h++){
            graph.start();
            const int* p=perms+h*m;
            std::fill(code.begin(),code.end(),-1);
            for(int i=0;i<m;i++){
                if(p[i]<0||p[i]>=m||code[low(p[i])^bit]!=-1)return 0;
                code[low(i)]=code[low(p[i])^bit]=i;
            }
            for(int j=0;j<k-1;j++)key[j]=graph.select(data,code.data(),2*m,j);
            int decoder=int(graph.gates.size())-graph.n-1;
            for(int i=0;i<m;i++)for(int j=0;j<w;j++){
                int a=input[low(i)*w+j],b=input[(low(p[i])^bit)*w+j];
                rows[i*w+j]=graph.mux(select,a,b);
            }
            int first=int(graph.gates.size())-graph.n-1-decoder;
            for(int j=0;j<k-1;j++){
                for(int i=0;i<(m>>(j+1));i++)for(int u=0;u<w;u++){
                    rows[i*w+u]=graph.join(key[j],rows[(i*2)*w+u],rows[(i*2+1)*w+u]);
                }
            }
            int* record=results+7*h;
            graph.measure(w,rows.data(),record);
            record[5]=decoder;record[6]=first;
        }
    }catch(const std::exception&){return 0;}
    return 1;
}
