// Enumerate inexpensive programmable formulas up to a symbol budget.
// Each fresh scalar pin can be chosen independently per instruction.
// Collapse identical sets of truth tables. This is a training teacher:
// tree structure is assumed here, no claim of general DAG optimality.
#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>
#include <unordered_map>
#include <iomanip>
#include <ctime>
#include <tuple>
#include <stdexcept>

using Word=uint64_t;
using Mask=std::array<Word,4>;

struct Hash {
    size_t operator()(const Mask& m)const{
        size_t h=1469598103934665603ULL;
        for(auto v:m)h^=v+0x9e3779b97f4a7c15ULL+(h<<6)+(h>>2);
        return h;
    }
};

struct Entry {
    int cost,pins,height;
    std::string expr;
    std::vector<int> bits;
    bool operator<(const Entry& x) const{
        return std::tie(cost,pins,height,expr)<std::tie(x.cost,x.pins,x.height,x.expr);
    }
};

struct Generate {
    static constexpr int MAX=25;
    int limit,maxpins;
    std::vector<Entry> price[MAX+1];
    std::unordered_map<Mask,Entry,Hash> state;
    size_t work=0;
    Generate(int n,int k):limit(n),maxpins(k){
        if(limit<0||limit>MAX||k<1||k>8)throw std::invalid_argument("budget");
    }
    static void add(Mask& m,int v){m[v>>6]|=Word(1)<<(v&63);}
    static std::vector<int> bits(Mask m){
        std::vector<int> out;
        for(int i=0;i<4;i++)while(m[i]){
            out.push_back(64*i+__builtin_ctzll(m[i]));
            m[i]&=m[i]-1;
        }
        return out;
    }
    static Mask invert(const Mask& m){
        Mask q{};
        for(int i=0;i<4;i++){
            Word r=m[i];
            while(r){add(q,255-(64*i+__builtin_ctzll(r)));r&=r-1;}
        }
        return q;
    }
    void record(const Mask& m,const std::string& s,int fee,int p,int h){
        auto it=state.find(m);
        if(it!=state.end()&&std::tie(it->second.cost,it->second.pins,it->second.height,it->second.expr)
                             <=std::tie(fee,p,h,s))return;
        state[m]={fee,p,h,s,{}};
    }
    void leaf(const std::string& s,int x){
        Mask m{};
        add(m,x);
        record(m,s,0,0,0);
        record(invert(m),"~"+s,0,0,0);
    }
    void produce(int fee,char op,const Entry& x,const Entry& y,const Entry* z){
        int p=x.pins+y.pins+(z?z->pins:0);
        if(p>maxpins)return;
        int h=std::max({x.height,y.height,(z?z->height:0)})+(op=='&'?1:2);
        ++work;
        Mask m{};
        for(int a:x.bits)for(int b:y.bits){
            if(z){for(int c:z->bits)add(m,(a&c)|(~a&b));}
            else add(m,op=='&'?a&b:a^b);
        }
        Mask inv=invert(m);
        auto cheaper=[&](const Mask& u){
            auto it=state.find(u);
            return it!=state.end()&&std::tie(it->second.cost,it->second.pins,it->second.height)
                                 <std::tie(fee,p,h);
        };
        if(cheaper(m)&&cheaper(inv))return;
        std::string s=op+x.expr+y.expr+(z?z->expr:"");
        record(m,s,fee,p,h);
        record(inv,"~"+s,fee,p,h);
    }
    void generate(){
        leaf("x",170);leaf("y",204);leaf("z",240);
        record({1,0,0,0},"0",0,0,0);
        record({0,0,0,Word(1)<<63},"1",0,0,0);
        record({1,0,0,Word(1)<<63},"p",0,1,0);
        for(int i=0;i<=limit;i++){
            if(i>=3)for(int fee:{3,6}){
                int rest=i-fee;
                for(int x=0;2*x<=rest;x++)for(auto& a:price[x])for(auto& b:price[rest-x]){
                    if(x==rest-x&&b<a)continue;
                    produce(i,fee==3?'&':'^',a,b,nullptr);
                }
            }
            int rem=i-7;
            for(int x=0;x<=rem;x++)for(int y=0;y<=rem-x;y++)
                for(auto& a:price[x])for(auto& b:price[y])for(auto& c:price[rem-x-y])
                    produce(i,'?',a,b,&c);
            if(state.size()>2500000)throw std::length_error("state limit");
            for(auto& item:state)if(item.second.cost==i){
                auto q=item.second;
                q.bits=bits(item.first);price[i].push_back(q);
            }
            std::sort(price[i].begin(),price[i].end());
            if(!price[i].empty())
                std::cerr<<i<<" "<<price[i].size()<<" "<<state.size()<<" "<<work<<" "
                         <<std::fixed<<std::setprecision(3)<<double(clock())/CLOCKS_PER_SEC<<std::endl;
        }
        std::cout<<"traces 1 "<<limit<<" "<<maxpins<<"\n";
        for(int i=0;i<=limit;i++)for(auto& row:price[i]){
            const auto& s=row.expr;
            if(s.find('x')==s.npos||s.find('y')==s.npos||s.find('z')==s.npos)continue;
            std::cout<<i<<" "<<row.pins<<" "<<row.height<<" "<<s<<" ";
            Mask m{};
            for(int x:row.bits)add(m,x);
            for(int j=3;j>=0;j--)std::cout<<std::hex<<std::setfill('0')<<std::setw(16)<<m[j];
            std::cout<<std::dec<<"\n";
        }
        if(!std::cout)throw std::runtime_error("write failed");
    }
};
int main(int argc,char** argv){
    if(argc!=3)return 1;
    Generate x(std::stoi(argv[1]),std::stoi(argv[2]));
    x.generate();
}
