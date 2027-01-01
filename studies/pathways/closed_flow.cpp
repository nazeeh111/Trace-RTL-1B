// Area-flow control on a single representative lane with exact physical
// multiplicities. Positive and negative phases share a gate and at most
// one inverter. This is a static estimator, never a timing certificate.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
constexpr int limit=528, arity=4;
constexpr double huge=1.e9;
using U=std::uint32_t;
void need(bool ok){if(!ok)throw std::runtime_error("invalid quotient");}
struct Match {int phase,cost;};
using Library=std::unordered_map<U,std::vector<Match>>;
U key(int d,int truth){return (U(d)<<16)+U(truth);}
struct Leaves {
    int n=0;
    std::array<int,arity> ix{};
    bool operator==(const Leaves& b) const{return n==b.n && ix==b.ix;}
    bool merge(const Leaves& a,const Leaves& b){
        int i=0,j=0;
        while(i<a.n||j<b.n){
            if(n==arity)return false;
            int x=i<a.n?a.ix[i]:limit;
            int y=j<b.n?b.ix[j]:limit;
            ix[n++]=std::min(x,y);
            i+=x<=y;j+=y<=x;
        }
        return true;
    }
};
struct Cover {int cut,pol,cost,mask;};
struct Node {
    int weight=0;
    int a=-1,b=-1;
    std::vector<Leaves> cuts;
    std::vector<Cover> choices;
    double flow[2]={huge,huge};
    int take[2]={-1,-1};
    double refs=1;
    int phase=-1;
};
int idx(int literal){return (literal>>1)-1;}
struct Solver {
    std::array<Node,limit> ns;
    const Library& lib;
    int n,ni,no,invoice;
    const int *outputs;
    std::array<int,limit> fans{};
    Solver(const Library& l,int m,int e,int q,int c,const int* in,const int* out):
        lib(l),n(m),ni(e),no(q),invoice(c),outputs(out){
        need(2<=ni && ni<=n && n<=limit && 1<=no && no<=16 && invoice>0);
        for(int i=0;i<n;++i){
            auto &u=ns[i];u.weight=in[3*i];
            need(u.weight==1 || u.weight==4);
            if(i>=ni){
                u.a=in[3*i+1];u.b=in[3*i+2];
                int a=idx(u.a),b=idx(u.b);
                need(a>=0 && b>=0 && a<i && b<i && a!=b);
                need(ns[a].weight<=u.weight && ns[b].weight<=u.weight);
                fans[a]++;fans[b]++;
                for(const auto& p:ns[a].cuts)for(const auto& q0:ns[b].cuts){
                    Leaves c0;if(!c0.merge(p,q0))continue;
                    if(std::find(u.cuts.begin(),u.cuts.end(),c0)!=u.cuts.end())continue;
                    u.cuts.push_back(c0);
                    add(i,c0,int(u.cuts.size()-1));
                }
                need(!u.choices.empty());
            }
            Leaves unit;unit.n=1;unit.ix[0]=i;u.cuts.push_back(unit);
        }
        for(int j=0;j<no;++j){
            int k=idx(out[j]);need(k>=0 && k<n);
            fans[k]++;
        }
        for(int j=0;j<n;++j)ns[j].refs=std::max(1,fans[j]);
    }
    void add(int i,const Leaves& s,int index){
        auto &node=ns[i];
        static constexpr int rows[arity]={0xaaaa,0xcccc,0xf0f0,0xff00};
        int mask=(1<<(1<<s.n))-1;
        int values[limit];std::fill_n(values,i+1,-1);
        for(int j=0;j<s.n;++j)values[s.ix[j]]=rows[j]&mask;
        for(int k=ni;k<=i;++k)if(values[k]<0){
            int a=ns[k].a,b=ns[k].b;
            int u=values[idx(a)],v=values[idx(b)];
            if(u>=0&&v>=0)values[k]=(u^((a&1)?mask:0))&(v^((b&1)?mask:0));
        }
        need(values[i]>=0);
        for(int sign=0;sign<2;++sign){
            auto it=lib.find(key(s.n,values[i]^(sign?mask:0)));
            if(it==lib.end())continue;
            for(auto e:it->second)node.choices.push_back({index,sign,e.cost,e.phase});
        }
    }
    void forward(){
        for(int i=0;i<n;++i){
            auto &u=ns[i];
            if(i<ni){
                u.flow[0]=0;u.flow[1]=invoice*u.weight;continue;
            }
            for(int p=0;p<2;++p){u.flow[p]=huge;u.take[p]=-1;}
            int k=-1;
            for(const auto& v:u.choices){
                ++k;
                const auto& s=u.cuts[v.cut];
                double value=v.cost*u.weight;
                for(int j=0;j<s.n;++j){
                    auto &a=ns[s.ix[j]];
                    value+=a.flow[(v.mask>>j)&1]/a.refs;
                }
                for(int p=0;p<2;++p){
                    double adjusted=value+(v.pol!=p?u.weight*invoice:0);
                    if(adjusted+1.e-10<u.flow[p]){
                        u.flow[p]=adjusted;u.take[p]=k;
                    }
                }
            }
            need(u.take[0]>=0 && u.take[1]>=0);
        }
    }
    int backward(int *cert){
        int counts[limit]={},ask[limit]={};
        for(int j=0;j<no;++j){
            int i=idx(outputs[j]);
            ask[i]|=1<<(outputs[j]&1);counts[i]++;
        }
        int result=0;
        for(int i=n-1;i>=0;--i){
            auto &u=ns[i];
            int *out=cert+12*i;
            std::fill_n(out,12,0);
            out[0]=ask[i];out[1]=counts[i];
            out[2]=int(u.cuts.size());out[3]=int(u.choices.size());
            if(!ask[i])continue;
            int phase=0,cost=0;
            if(i>=ni){
                int wanted=ask[i]==3?(u.flow[1]+1.e-10<u.flow[0]):int(ask[i]==2);
                const auto& use=u.choices[u.take[wanted]];
                phase=use.pol;cost=use.cost;
                const auto& s=u.cuts[use.cut];
                out[4]=s.n;
                for(int j=0;j<s.n;++j){
                    int h=s.ix[j],neg=(use.mask>>j)&1;
                    ask[h]|=1<<neg;counts[h]++;
                    out[5+j]=2*(h+1)+neg;
                }
            }
            int inv=(ask[i]>>(1-phase))&1;
            out[9]=phase;out[10]=cost;out[11]=inv;
            result+=u.weight*(cost+invoice*inv);
        }
        for(int i=0;i<n;++i){
            ns[i].refs=.25*ns[i].refs+.75*std::max(1,counts[i]);
        }
        return result;
    }
    int solve(int passes,int* out,int* summary){
        int best=1000000;
        std::array<int,limit*12> scratch{};
        for(int k=0;k<passes;++k){
            forward();
            int bill=backward(scratch.data());
            summary[k]=bill;
            if(bill<best){
                best=bill;std::copy_n(scratch.data(),12*n,out);
            }
        }
        return best;
    }
};
}
extern "C" int laneprices(int count,int inv,const int* patterns,int n,int ni,int no,
                          int passes,const int* in,const int* pins,int* cert,int* summary){
    try{
        need(0<count && count<=100000 && passes>=1 && passes<=32);
        Library lib;
        for(int j=0;j<count;++j){
            const int *u=patterns+4*j;
            need(u[0]>=2 && u[0]<=4 && u[1]>=0 && u[1]<=65535 &&
                 u[2]>=0 && u[2]<(1<<u[0]) && u[3]>=1);
            lib[key(u[0],u[1])].push_back({u[2],u[3]});
        }
        Solver solve(lib,n,ni,no,inv,in,pins);
        return solve.solve(passes,cert,summary);
    }catch(...){return -1;}
}
