// Independent check of a realized routing DAG. Fix every assignment of
// controls, but leave data symbolic. The only intermediate domain elements
// are constants, signed data literals and unknown. An unknown never passes.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int replay_bus(int n,int k,int outputs,int gates,const int* graph,
                          const int* roots,const int* expected){
    if(n<1||n>100000||k<1||k>9||outputs<1||outputs>512||gates<0||gates>200000||
       !graph||!roots||!expected)return 0;
    int base=n+k+1,count=base+gates;
    std::vector<int> values(count);
    for(int i=0;i<=n;i++)values[i]=i*2;
    for(int j=0;j<outputs;j++)if(roots[j]<0||roots[j]>=2*count)return 0;
    auto literal=[&](int v){int x=values[v>>1];return x<0?-1:x^(v&1);};
    for(int x=0;x<(1<<k);x++){
        for(int i=0;i<k;i++)values[1+n+i]=(x>>i)&1;
        for(int i=0;i<gates;i++){
            int a=graph[2*i],b=graph[2*i+1];
            if(a<0||a>=2*(base+i)||b<0||b>=2*(base+i))return 0;
            int p=literal(a),q=literal(b);
            int actual=-1;
            if(!p||!q)actual=0;
            else if(p==1)actual=q;
            else if(q==1||p==q)actual=p;
            else if(p>=0&&q>=0&&(p^q)==1)actual=0;
            values[base+i]=actual;
        }
        for(int i=0;i<outputs;i++){
            int v=literal(roots[i]);
            if(v<0||v!=expected[x*outputs+i])return 0;
        }
    }
    return 1;
}
