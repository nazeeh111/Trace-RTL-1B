// Generate a whole circuit from the energy of still-hypothetical wires.
// These are proposal costs. Formal and implementation checks are external.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace {
using V = std::vector<int>;
using D = std::vector<double>;
const double eps=1.e-8;
const double inf=std::numeric_limits<double>::infinity();

struct Problem {
    int n,m,k,h;
    int *cols,*rows,*dep,*root,*types;
    double *price,*response,*signal;

    bool ok(){
        if(n<1||m<n||k<0||h<1||h>32||cols[0]!=0||rows[0]!=0||cols[n]!=m||rows[m]!=k)return false;
        for(int i=0;i<n;i++){
            if(cols[i]<0||cols[i]>=cols[i+1]||cols[i+1]>m||(root[i]&~1))return false;
            for(int j=cols[i];j<cols[i+1];j++){
                if(rows[j]<0||rows[j]>rows[j+1]||rows[j+1]>k||types[j]<0||types[j]>=m)return false;
                if(!std::isfinite(price[j])||price[j]<=0.||price[j]>1.e6)return false;
                double norm=0.;
                for(int r=0;r<h;r++)norm+=std::abs(response[j*h+r]);
                if(!std::isfinite(norm)||norm>.99)return false;
                for(int e=rows[j];e<rows[j+1];e++){
                    if(dep[e]<0||dep[e]>=i||(e>rows[j]&&dep[e-1]>=dep[e]))return false;
                    for(int r=0;r<h;r++)if(!std::isfinite(signal[e*h+r])||std::abs(signal[e*h+r])>8.)return false;
                }
            }
        }
        return true;
    }
    double charge(int a,const double* z)const{
        double y=1.;
        for(int r=0;r<h;r++)y+=response[h*a+r]*z[r]/(1.+std::abs(z[r]));
        return price[a]*y;
    }
};

struct Solution {
    int count=0,steps=0,macros=0,pairs=0,both_up=0,pivots=0;
    double cost=inf;
    V chosen;
    explicit Solution(int n):chosen(n){}
    bool take(double c,const V& v){
        if(c+eps<cost){
            chosen=v;
            cost=c;
            return true;
        }
        return false;
    }
};

struct Generator {
    const Problem& p;
    V use;
    D msg;
    Solution result;
    explicit Generator(const Problem& q):p(q),use(p.n),msg(p.n*p.h),result(p.n){}
    void reset(){
        std::copy_n(p.root,p.n,use.begin());
        std::fill(msg.begin(),msg.end(),0.);
    }
    void send(int a){
        for(int e=p.rows[a];e<p.rows[a+1];e++){
            int child=p.dep[e];
            ++use[child];
            for(int r=0;r<p.h;r++)msg[child*p.h+r]+=p.signal[e*p.h+r];
        }
    }
    double score(const V& v){
        ++result.count;
        reset();
        double total=0.;
        for(int i=p.n-1;i>=0;--i)if(use[i]){
            int a=v[i];
            total+=p.charge(a,&msg[p.h*i]);
            send(a);
        }
        return total;
    }

    // The inside pass constructs a minimum-price expression for EACH possible
    // request, not just a single expression at a given output predicate. The
    // outside pass coalesces all requests before committing to any shared wire.
    // Repeated passes use the realized counts to apportion costs.
    V create(const V& count) {
        D rest(p.m);
        V v(p.n);
        for(int i=0;i<p.n;i++){
            for(int a=p.cols[i];a<p.cols[i+1];a++){
                for(int e=p.rows[a];e<p.rows[a+1];e++){
                    int j=p.dep[e];
                    double lo=inf;
                    for(int b=p.cols[j];b<p.cols[j+1];b++){
                        const double c=rest[b]+p.charge(b,&p.signal[p.h*e]);
                        lo=std::min(c,lo);
                    }
                    rest[a]+=lo/std::max(1,count[j]);
                }
            }
        }
        reset();
        for(int i=p.n-1;i>=0;i--){
            double best=inf;
            for(int a=p.cols[i];a<p.cols[i+1];a++){
                double c=rest[a]+p.charge(a,&msg[p.h*i]);
                if(c+eps<best){best=c;v[i]=a;}
            }
            if(use[i])send(v[i]);
        }
        return v;
    }

    struct Edit {
        int node,arc;
        double change;
        bool operator<(const Edit& b)const{
            return std::tie(change,node,arc)<std::tie(b.change,b.node,b.arc);
        }
    };

    bool improve(int limit,int breadth,int flags){
        // A consistent batch of edits is computed on exactly the same graph.
        const V start=result.chosen;
        const double old=score(start);
        const V active=use;
        std::vector<Edit> edits;
        V now=start;
        int kind=0;
        double left=0.,right=0.;
        for(int i=p.n-1;i>=0&&result.count<limit;i--)if(active[i]){
            for(int a=p.cols[i];a<p.cols[i+1]&&result.count<limit;a++)if(a!=start[i]){
                now[i]=a;
                double cur=score(now);
                edits.push_back({i,a,cur-old});
                if(result.take(cur,now))kind=1;
            }
            now[i]=start[i];
        }
        std::sort(edits.begin(),edits.end());
        if((flags&1)&&result.count<limit){
            // Copy one local construction to every matching site. Use the
            // minimum single-edit charge as a deterministic tie breaker.
            std::vector<std::vector<Edit>> changes(p.m);
            for(const auto& move:edits)changes[p.types[move.arc]].push_back(move);
            for(auto &list:changes){
                if(list.size()<2)continue;
                int size=0;
                for(const auto& move:list)if(now[move.node]==start[move.node]){
                    now[move.node]=move.arc;
                    size++;
                }
                if(size>1&&result.take(score(now),now))kind=2;
                for(const auto& move:list)now[move.node]=start[move.node];
                if(result.count>=limit)break;
            }
        }
        if(!kind&&(flags&2)&&result.count<limit){
            // Explore uphill first steps at a local optimum. Legal second
            // steps include predicates dormant at the starting circuit.
            int tried=0;
            for(auto move:edits){
                if(result.count>=limit||tried>=breadth)break;
                ++tried;
                ++result.pivots;
                now[move.node]=move.arc;
                score(now);
                V live=use;
                for(int j=p.n-1;j>=0&&result.count<limit;j--)if(j!=move.node&&live[j]){
                    for(int b=p.cols[j];b<p.cols[j+1]&&result.count<limit;b++)if(b!=start[j]){
                        now[j]=b;
                        double val=score(now);
                        if(result.take(val,now)){
                            kind=3;
                            left=move.change;
                            right=0.;
                            // The opposite order is also observed at the start
                            // if the second site was already active.
                            if(active[j])for(auto z:edits)if(z.arc==b){right=z.change;break;}
                        }
                    }
                    now[j]=start[j];
                }
                now[move.node]=start[move.node];
            }
        }
        if(kind){
            result.steps++;
            result.macros+=kind==2;
            result.pairs+=kind==3;
            result.both_up+=kind==3&&left>eps&&right>eps;
        }
        return kind;
    }
};
}

extern "C" int synthesize(int n,int m,int k,int h,int* cols,int* rows,int* dep,int* out,
        int* types,double* price,double* response,double* signal,int* seed,int passes,
        int steps,int breadth,int flags,int limit,int* decisions,int* info,double* values){
    Problem p{n,m,k,h,cols,rows,dep,out,types,price,response,signal};
    if(!p.ok()||passes<0||passes>32||steps<0||steps>128||limit<1||flags<0||flags>3)return 1;
    Generator g(p);
    Solution& s=g.result;
    V v(n);
    V uses(n);
    if(!passes){
        for(int i=0;i<n;i++){
            if(seed[i]<cols[i]||seed[i]>=cols[i+1])return 2;
            v[i]=seed[i];
        }
        s.take(g.score(v),v);
    }
    for(int i=0;i<passes&&s.count<limit;i++){
        v=g.create(uses);
        s.take(g.score(v),v);
        if(i&&uses==g.use)break;
        uses=g.use;
    }
    if(!std::isfinite(s.cost))return 3;
    auto log=[&](){
        std::copy_n(s.chosen.begin(),n,decisions+n*s.steps);
        values[s.steps]=s.cost;
    };
    log();
    while(s.count<limit&&s.steps<steps&&g.improve(limit,breadth,flags))log();
    int metrics[]={s.count,s.steps,s.macros,s.pairs,s.both_up,s.pivots};
    std::copy_n(metrics,6,info);
    return s.count>limit?4:0;
}
