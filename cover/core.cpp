#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
// Candidates: area in 0.266 units, four child literals. Last option is inversion.
struct Gate {int area,x[4];};
extern "C" double solve(int n,int first,int* start,Gate* g,double* features,
                        int m,int* out,double* w,int* pick,int rounds){
 vector<double> cost(n),scale(n),delay(n);
 vector<int> refs(n);
 for(int i=2;i<n;i++){
   double* f=features+10*i;
   double a=0;
   for(int h=0;h<12;h++){
     double v=0;
     for(int j=0;j<10;j++) v+=f[j]*w[h*10+j];
     a+=w[120+h]*max(0.,v);
   }
   scale[i]=exp(clamp(a,-2.5,2.5))/f[0];
   if(i<first && i%2) {cost[i]=2;pick[i]=start[i];}
 }
 for(int i=first;i<n;i+=2){
   for(int t=i;t<=i+1;t++){
     cost[t]=1e30;
     for(int k=start[t];k<start[t+1]-1;k++){
       double c=g[k].area;
       for(int x:g[k].x)c+=cost[x]*scale[x];
       if(c<cost[t]){cost[t]=c;pick[t]=k;}
     }
   }
   for(int t=i;t<=i+1;t++)if(cost[t]>2+cost[t^1]){
     cost[t]=2+cost[t^1];pick[t]=start[t+1]-1;
   }
 }
 auto change=[&](auto&& self,int t,int d)->int{
   if(!t || (d>0?refs[t]++:--refs[t]) || pick[t]<0)return 0;
   Gate a=g[pick[t]];
   int c=a.area;for(int x:a.x)c+=self(self,x,d);return c;
 };
 int total=0;
 for(int j=0;j<m;j++)total+=change(change,out[j],1);
 for(int r=0;r<rounds;r++)for(int j=first;j<n;j++){
   int t=r%2? n-1-j+first:j;
   if(!refs[t])continue;
   auto value=[&](int k,int d){
     int c=g[k].area;for(int x:g[k].x)c+=change(change,x,d);return c;
   };
   int best=value(pick[t],-1);total-=best;
   for(int k=start[t];k<start[t+1];k++){
     if(g[k].x[0]==(t^1)&&g[pick[t^1]].x[0]==t)continue;
     int c=value(k,1);value(k,-1);
     if(c<best){best=c;pick[t]=k;}
   }
   total+=value(pick[t],1);
 }
 for(int i=0;i<n;i++)if(!refs[i])pick[i]=-1;
 return total*.266;
}
