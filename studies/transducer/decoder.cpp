// Bounded, incomplete Boolean synthesis on all reachable rows of an
// acyclic residual automaton. A column denotes an input bit or a bit of
// the current encoding. No external assumption is made.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {
using Word=uint64_t;
using Op=std::array<int,4>;
inline int pop(Word w){return __builtin_popcountll(w);}

struct Logic {
    const int pins;
    Word all;
    std::vector<Word> bits;
    std::vector<Op> inst;
    std::unordered_map<Word,int> found;
    std::vector<int> mark,depth;
    // Cost units are a search proxy. Actual mapping and routing take
    // place outside the decoder. Index zero denotes a wire.
    const int area[4]={0,3,6,7};
    const int delay[4]={0,1,2,2};
    explicit Logic(int n,int rows,Word* xs):pins(n),all(rows==64?~Word(0):(Word(1)<<rows)-1){
        add(0,{0,0,0,0});
        for(int i=0;i<n;i++)add(xs[i],{0,0,0,0});
    }
    Word col(int literal)const{return bits[literal/2]^((literal&1)?all:0);}
    int add(Word value,Op gate){
        int id=bits.size()*2;
        bits.push_back(value);
        inst.push_back(gate);
        found.emplace(value,id);found.emplace(all^value,id^1);
        return id;
    }
    int find(Word value,Op gate){
        auto it=found.find(value);
        return it!=found.end()?it->second:add(value,gate);
    }
    int conjunction(int a,int b){
        return find(col(a)&col(b),{1,a,b,0});
    }
    int parity(int a,int b){
        return find(col(a)^col(b),{2,a,b,0});
    }
    int select(int s,int a,int b){
        if(a==b)return a;
        if(a==(b^1))return parity(s,a);
        if(a==0)return conjunction(s,b);
        if(a==1)return conjunction(s,b^1)^1;
        if(b==0)return conjunction(s^1,a);
        if(b==1)return conjunction(s^1,a^1)^1;
        return find((col(s)&col(b))|((all^col(s))&col(a)),{3,s,a,b});
    }
    int literal(Word care,Word value)const{
        if(value==0)return 0;
        if(value==care)return 1;
        for(int i=1;i<=pins;i++){
            Word diff=(bits[i]&care)^value;
            if(!diff||diff==care)return 2*i+int(diff!=0);
        }
        return -1;
    }
    // The call is total whenever the incoming code distinguishes the
    // states. Both cofactors of a chosen split have strictly fewer rows.
    int solve(Word care,Word value){
        int lit=literal(care,value);
        if(lit>=0)return lit;
        if(care==all){
            auto h=found.find(value);
            if(h!=found.end())return h->second;
        }
        auto best=std::make_tuple(100000,100000,-1);
        int xor_left=-1,xor_right=-1,sel=-1,lo=-1,hi=-1;
        for(int i=1;i<=pins;i++){
            Word y=care&bits[i],x=care^y;
            if(!x||!y)continue;
            int a=literal(x,value&x);
            int b=literal(y,value&y);
            if(a>=0&&b>=0){
                if(a<=1||b<=1)return select(2*i,a,b);
                if(a==(b^1)){xor_left=2*i;xor_right=a;}
                else{sel=2*i;lo=a;hi=b;}
            }
            // Prefer cheap canalizing splits. Use both cofactors to
            // distinguish pure leaves, literals and complex subdomains.
            int l=pop(x),r=pop(y);
            auto estimate=[&](int leaf,Word group,int size){
                if(leaf>=0)return 0;
                int on=pop(value&group);
                return 2*std::min(on,size-on)+size+2;
            };
            int cost=estimate(a,x,l)+estimate(b,y,r)+
                (((a>=0&&a<2)||(b>=0&&b<2))?3:7);
            best=std::min(best,std::make_tuple(cost,std::abs(l-r),i));
        }
        if(xor_left>=0)return parity(xor_left,xor_right);
        if(sel>=0)return select(sel,lo,hi);
        int i=std::get<2>(best);
        if(i<0)return -1;
        Word y=care&bits[i],x=care^y;
        int a=solve(x,value&x);
        int b=solve(y,value&y);
        if(a<0||b<0)return -1;
        return select(2*i,a,b);
    }
    void init(){
        mark.assign(bits.size(),0);depth.assign(bits.size(),0);
        for(size_t j=pins+1;j<bits.size();j++){
            auto g=inst[j];
            int high=0;
            for(int i=1;i<4;i++)high=std::max(high,depth[g[i]/2]);
            depth[j]=high+delay[g[0]];
        }
    }
    int visit(int tag,int id){
        if(id<=pins||mark[id]==tag)return 0;
        mark[id]=tag;
        auto op=inst[id];
        int w=area[op[0]];
        for(int k=1;k<4;k++)w+=visit(tag,op[k]>>1);
        return w;
    }
};
}

extern "C" int decode(int n,int rows,uint64_t* xs,int count,uint64_t* targets,
        int groups,int elements,int* offset,int* members,int* charge,int* longest,
        int cap,int* table,int* roots){
    if(n<1||n>32||rows<1||rows>64||count<1||count>4096||groups<0||elements<0||
        offset[0]!=0||offset[groups]!=elements||cap<0)return -1;
    Logic s(n,rows,xs);
    // Reject unreachable input labels and aliasing between rows.
    for(int i=0;i<n;i++)if(xs[i]&~s.all)return -2;
    for(int r=0;r<rows;r++){
        Word same=s.all;
        for(int i=0;i<n;i++)same&=((xs[i]>>r)&1)?xs[i]:s.all^xs[i];
        if(same!=(Word(1)<<r))return -3;
    }
    for(int i=0;i<count;i++){
        if(targets[i]&~s.all)return -4;
        int a=s.solve(s.all,targets[i]);
        if(a<0||s.col(a)!=targets[i])return -5;
        roots[i]=a;
    }
    s.init();
    for(int g=0;g<groups;g++){
        if(offset[g]<0||offset[g+1]<offset[g]||offset[g+1]>elements)return -6;
        int total=0,levels=0;
        for(int j=offset[g];j<offset[g+1];j++){
            int u=members[j];
            if(u<0||u>=count)return -7;
            int v=roots[u]/2;
            total+=s.visit(g+1,v);
            levels=std::max(levels,s.depth[v]);
        }
        charge[g]=total;longest[g]=levels;
    }
    if(cap>0){
        if(int(s.inst.size())>cap)return -8;
        for(size_t id=0;id<s.inst.size();id++)
            std::copy_n(s.inst[id].begin(),4,table+id*4);
    }
    return int(s.inst.size());
}
