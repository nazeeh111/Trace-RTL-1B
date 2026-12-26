// Transitions on symbolic signed literal matrices. No simulation features
// or identifiers of generators, control names, lane indices or parents.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using Shape=std::array<int,8>;
using U=uint64_t;
struct Hash {
    size_t operator()(const Shape& x)const{
        U h=0x2cf9de63;
        for(int v:x)h=(h^unsigned(v))*0x9e3779b97f4a7c15ULL;
        return size_t(h^(h>>28));
    }
};
struct Item {int lit,count;};
int bits(int mask){return __builtin_popcount(unsigned(mask));}
int support(int mask,int levels){
    int used=0;
    for(int i=1;i<levels;i*=2){
        for(int j=0;j<levels;j++)if(((mask>>j)^(mask>>(j^i)))&1){used++;break;}
    }
    return used;
}
// Count repeated literals across each row and column. Calculate support
// of each column and row-pair coincidence by remaining selector bit.
void context(int n,int w,const int *in,int bound,float* f){
    const int h=1<<n,len=w*h;
    std::vector<int> seen(bound+1,-2);
    int unique=0,zeros=0,rows=0,cols=0,constant=0;
    int rowmin=w,rowmax=0,colmin=h,colmax=0,unipolar=0;
    for(int i=0;i<len;i++){
        int id=in[i]>>1;
        if(!id)zeros++;
        if(seen[id]!=-1){seen[id]=-1;unique++;}
    }
    for(int y=0;y<h;y++){
        int count=0;
        for(int x=0;x<w;x++){
            int id=in[y*w+x]>>1;
            if(seen[id]!=y){seen[id]=y;count++;}
        }
        rows+=count;rowmin=std::min(rowmin,count);rowmax=std::max(rowmax,count);
    }
    for(int x=0;x<w;x++){
        int count=0;
        bool opposite=false,same=true;
        for(int y=0;y<h;y++){
            const int a=in[y*w+x],id=a>>1;
            if(seen[id]<(2*x+2*h)){seen[id]=2*x+2*h+(a&1);count++;}
            else if((seen[id]^a)&1)opposite=true;
            if(a!=in[x])same=false;
        }
        unipolar+=!opposite;
        constant+=same;
        cols+=count;colmin=std::min(colmin,count);colmax=std::max(colmax,count);
    }
    int supp=0,minDiff=n?len:0,maxDiff=0,total=0;
    std::vector<unsigned char> used(w);
    for(int z=1;z<h;z*=2){
        int diff=0;
        std::fill(used.begin(),used.end(),0);
        for(int y=0;y<h;y++)if(!(y&z)){
            for(int x=0;x<w;x++)if(in[y*w+x]!=in[(y|z)*w+x]){diff+=2;used[x]=1;}
        }
        minDiff=std::min(minDiff,diff);maxDiff=std::max(maxDiff,diff);total+=diff;
        for(auto v:used)supp+=v;
    }
    const float b=1.f/len,p=1.f/w,r=1.f/h,m=1.f/std::max(n,1);
    float fields[]={unique*b,zeros*b,rows*b,cols*b,rowmin*p,rowmax*p,colmin*r,colmax*r,
                    constant*p,unipolar*p,supp*p*m,minDiff*b,maxDiff*b,total*b*m};
    std::copy(fields,fields+14,f);
}
int branch(int n,int w,const int* in,int bound,int b,int d,const int *order,int* out,float *f){
    const int ends=1<<b,left=1<<(n-b),size=left*w,mask=(1<<ends)-1;
    std::unordered_map<Shape,Item,Hash> groups;
    groups.reserve(size);
    std::unordered_map<U,int> products;
    int passthrough=0,all_const=0,tied=0,inverse=0;
    int single=0,pair=0,many=0,tot=0,nonzero=0,complete=0,largest=0;
    int newvar=bound,flex=0,use=0,copies=0,weighted=0;
    float logic=0,decode=0;
    int patterns[256]={},decs=0,pins=0,burden=0,pop=0;
    auto add_decode=[&](int p){
        p=std::min(p,mask^p);
        if(patterns[p]++)return;
        int fanin=support(p,ends);
        decs++;
        int count=bits(p);
        count=std::min(count,ends-count);
        pins+=fanin;
        pop+=count;
        if(fanin>=2){
            burden++;
            decode+=count==(ends>>fanin)?(fanin+1.f):fanin==2?6.f:9.f;
        }
    };
    for(int y=0;y<left;y++)for(int x=0;x<w;x++){
        Shape key{};
        int phase=in[order[y*ends]*w+x]&1;
        bool diff=false;
        for(int j=0;j<ends;j++){
            key[j]=in[order[y*ends+j]*w+x]^phase;
            diff|=key[j]!=key[0];
        }
        if(!diff){
            out[y*w+x]=key[0]^phase;
            passthrough++;
            continue;
        }
        auto ins=groups.emplace(key,Item{2*(newvar+1),0});
        Item& entry=ins.first->second;
        out[y*w+x]=entry.lit^phase;
        largest=std::max(largest,++entry.count);
        if(!ins.second)continue;
        newvar++;
        Shape value{},term{};
        int count=0,zero=0,one=0,opp=0;
        for(int j=0;j<ends;j++){
            int v=key[j],i=0;
            zero+=v==0;one+=v==1;
            while(i<count&&value[i]!=v)i++;
            if(i==count){
                for(int q=0;q<count;q++)if((value[q]^v)==1)opp++;
                value[count++]=v;
            }
            term[i]|=1<<j;
        }
        const int data=count-int(zero>0)-int(one>0);
        int phase2=one>zero;
        tot+=count;
        nonzero+=data;
        complete+=count==ends;
        all_const+=data==0;tied+=zero+one>0;inverse+=opp>0;
        weighted+=std::max(one,zero);
        if(count==2){
            add_decode(term[1]);
            if(data==0){single++;continue;}
            if(data==1){logic+=3.5f;single++;}
            else {logic+=opp?6.f:7.f;pair++;}
        }else{
            many++;
            int fanin=0;
            for(int j=0;j<count;j++){
                int v=value[j]^phase2;
                if(!v)continue;
                add_decode(term[j]);
                fanin++;
                if(v==1)continue;
                use++;
                auto code=(U(v)<<8)|unsigned(term[j]);
                if(++products[code]==1)logic+=3.f;
                else copies++;
            }
            flex+=fanin;
            logic+=fanin<5?fanin+1.f:fanin+7.f;
        }
    }
    const int built=newvar-bound;
    const float u=1.f/std::max(built,1),m=1.f/size,c=1.f/ends;
    float xorcost=6.f*d;
    float area=logic+decode+xorcost;
    float fields[]={
        area,logic,decode,xorcost,
        passthrough*m,built*m,(size-passthrough-built)*m,largest*m,
        all_const*u,tied*u,inverse*u,weighted*u*c,
        single*u,pair*u,many*u,complete*u,tot*u*c,nonzero*u*c,flex*u*c,
        use*u*c,copies/float(std::max(1,use)),decs*u*c,pins*u*c/b,burden*u*c,pop*u*c*c,
        logic*u*c/4,decode*u*c/4,area*m*c/4};
    std::copy(fields,fields+28,f);
    context(n-b,w,out,newvar,f+28);
    return newvar;
}
}

// order is na concatenated permutations, with 2**n entries per action.
extern "C" int expand_bus(int n,int w,const int* in,int na,const int* sizes,
                          const int* order,int* out,float* features){
    if(n<1||n>9||w<1||w>512||na<1||na>256)return 0;
    const int h=1<<n;
    int bound=0;
    for(int i=0;i<w*h;i++){
        if(in[i]<0||in[i]>2000000)return 0;
        bound=std::max(bound,in[i]>>1);
    }
    float state[14];
    context(n,w,in,bound,state);
    for(int a=0;a<na;a++){
        int b=sizes[2*a],d=sizes[2*a+1];
        if(b<1||b>std::min(3,n)||d<0||d>n-b)return 0;
        for(int i=0;i<h;i++)if(order[i]<0||order[i]>=h)return 0;
        branch(n,w,in,bound,b,d,order,out,features);
        std::copy(state,state+14,features+42);
        features+=56;
        out+=w*(h>>b);
        order+=h;
    }
    return 1;
}
