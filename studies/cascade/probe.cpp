// Estimate both execution orders and the full interaction BEFORE any
// implementation query. This translation unit reuses the same decoder.
#include "synthesize.cpp"
extern "C" int probe(int n,int m,int k,int h,int* cols,int* rows,int* dep,int* out,
        int* types,double* price,double* response,double* signal,int* start,
        int breadth,int limit,int* edits,int* stats,double* charges){
    Problem p{n,m,k,h,cols,rows,dep,out,types,price,response,signal};
    if(!p.ok()||limit<1||breadth<1||breadth>128)return 1;
    Generator g(p);
    V current(start,start+n);
    for(int i=0;i<n;i++)if(current[i]<cols[i]||current[i]>=cols[i+1])return 2;
    double base=g.score(current);
    V active=g.use;
    std::vector<Generator::Edit> candidates;
    D single(m,inf);
    for(int i=n-1;i>=0&&g.result.count<limit;i--)if(active[i]){
        for(int a=cols[i];a<cols[i+1]&&g.result.count<limit;a++)if(a!=start[i]){
            current[i]=a;
            single[a]=g.score(current);
            candidates.push_back({i,a,single[a]-base});
        }
        current[i]=start[i];
    }
    std::sort(candidates.begin(),candidates.end());
    // Include the least expensive edit at each site before spending
    // any breadth on redundant alternatives for that same site.
    V seen(n);
    std::vector<Generator::Edit> pivots;
    for(const auto& a:candidates)if(!seen[a.node]++)pivots.push_back(a);
    std::fill(seen.begin(),seen.end(),0);
    for(const auto& a:candidates)if(seen[a.node]++)pivots.push_back(a);
    int tried=0,pairs=0,strict=0;
    using Key=std::tuple<double,double,int,int,int,int>;
    Key upper{inf,inf,0,0,0,0};
    for(auto a:pivots){
        if(tried>=breadth||g.result.count>=limit)break;
        tried++;
        current[a.node]=a.arc;
        for(auto b:candidates){
            if(g.result.count>=limit)break;
            if(a.node==b.node)continue;
            current[b.node]=b.arc;
            double terminal=g.score(current);
            current[b.node]=start[b.node];
            double both=terminal-base;
            // The desirable ordering is: terminal < base < both singletons.
            // Maximize the margin of its weakest inequality. The second
            // key prefers a smaller terminal price at an equal margin.
            double margin=std::min({a.change,b.change,-both});
            if(margin>eps)strict++;
            pairs++;
            Key q{-margin,terminal,a.node,a.arc,b.node,b.arc};
            if(q<upper){
                upper=q;
                edits[0]=a.node;edits[1]=a.arc;edits[2]=b.node;edits[3]=b.arc;
                charges[0]=base;charges[1]=single[a.arc];charges[2]=single[b.arc];charges[3]=terminal;
            }
        }
        current[a.node]=start[a.node];
    }
    stats[0]=g.result.count;stats[1]=tried;stats[2]=pairs;stats[3]=strict;
    return 0;
}
