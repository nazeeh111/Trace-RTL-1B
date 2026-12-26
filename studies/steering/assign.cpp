// Rectangular maximum-weight assignment via successive shortest augmenting
// paths with row and column potentials. No tie-breaking randomness.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" int assign_codes(int n,int m,const float *scores,int *assignment){
    if(!scores||!assignment||n<1||n>m||m>512)return 0;
    for(int i=0;i<n*m;i++)if(!std::isfinite(scores[i]))return 0;
    std::vector<double> u(n+1),v(m+1),dist(m+1);
    std::vector<int> owner(m+1),parent(m+1),marked(m+1);
    for(int r=1;r<=n;r++){
        std::fill(marked.begin(),marked.end(),0);
        std::fill(dist.begin(),dist.end(),std::numeric_limits<double>::infinity());
        owner[0]=r;
        int col=0;
        do{
            marked[col]=1;
            int current=owner[col];
            int next=-1;
            double delta=std::numeric_limits<double>::infinity();
            for(int j=1;j<=m;j++){
                if(marked[j])continue;
                double step=-double(scores[(current-1)*m+j-1])-u[current]-v[j];
                if(step<dist[j]){
                    dist[j]=step;
                    parent[j]=col;
                }
                if(dist[j]<delta){next=j;delta=dist[j];}
            }
            if(next<0||!std::isfinite(delta))return 0;
            for(int j=0;j<=m;j++){
                if(marked[j]){u[owner[j]]+=delta;v[j]-=delta;}
                else dist[j]-=delta;
            }
            col=next;
        }while(owner[col]);
        do{
            int prior=parent[col];
            owner[col]=owner[prior];
            col=prior;
        }while(col);
    }
    std::fill(assignment,assignment+n,-1);
    for(int j=1;j<=m;j++)if(owner[j])assignment[owner[j]-1]=j-1;
    for(int i=0;i<n;i++)if(assignment[i]<0)return 0;
    return 1;
}
