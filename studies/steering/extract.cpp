// Exact cofactoring with an opaque fallback. At a cut, each prospective
// output must reduce to one signed literal per assignment. When a gate
// cannot reduce, its entire value remains an opaque wire in every row.
// No cut signal is assumed independent, one-hot or reachable.
#include <algorithm>
#include <vector>
extern "C" int cofactor_bus(int n,int count,int k,const int* graph,const int* selectors,
                             int* values,int* kinds){
    if(n<1||count<n+1||count>200000||k<1||k>9||!graph||!selectors||!values||!kinds)return 0;
    const int rows=1<<k;
    std::vector<int> controls(count,-1);
    for(int j=0;j<k;j++){
        int id=selectors[j];
        if(id<=0||id>=count||controls[id]!=-1)return 0;
        controls[id]=j;
    }
    for(int i=0;i<count;i++){
        int* dst=values+rows*i;
        int p=0,q=0;
        if(i>n){
            p=graph[(i-n-1)*2];q=graph[(i-n-1)*2+1];
            if(p<0||q<0||p>=2*i||q>=2*i)return 0;
        }
        int state=0;
        if(controls[i]>=0){
            for(int r=0;r<rows;r++)dst[r]=(r>>controls[i])&1;
            state=1;
        }else if(i>n&&(kinds[p>>1]||kinds[q>>1])){
            const int *a=values+rows*(p>>1),*b=values+rows*(q>>1);
            bool ok=true,vary=false,leaf=false;
            for(int r=0;r<rows;r++){
                int x=a[r]^(p&1),y=b[r]^(q&1);
                int z;
                if(!x||!y||x==(y^1))z=0;
                else if(x==1)z=y;
                else if(y==1||x==y)z=x;
                else {ok=false;break;}
                dst[r]=z;
                leaf|=z>1;
                vary|=z!=dst[0];
            }
            if(ok)state=2+int(vary)+int(vary&&leaf);
        }
        if(!state)std::fill(dst,dst+rows,i*2);
        kinds[i]=state;
    }
    return 1;
}
