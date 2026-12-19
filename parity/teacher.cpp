#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
using namespace std;
using V=vector<int>;
struct Action {int i,j,key;};
inline int bits(int x){return __builtin_popcount(x);}
void pairStep(V& s,int i,int j){
 int c=s[i]&s[j];s[i]^=c;s[j]^=c;s.push_back(c);
 s.erase(remove_if(s.begin(),s.end(),[](int x){return bits(x)<2;}),s.end());
}
int greedy(V s,mt19937 &r){
 int saved=0;
 while(true){
  int a=0,b=0,best=1,num=0;
  for(int i=0;i<(int)s.size();i++)for(int j=i+1;j<(int)s.size();j++){
   int k=bits(s[i]&s[j]);if(k<2||k<best)continue;
   if(k>best){best=k;num=0;}
   if(r()%++num==0){a=i;b=j;}
  }
  if(best<2)return saved;
  saved+=best-1;pairStep(s,a,b);
 }
}
constexpr int F=32;
void features(const V &s,int i,int j,int m,float *out){
 int a=s[i],b=s[j];if(bits(a)>bits(b))swap(a,b);
 int c=a&b,x=a^c,y=b^c;
 int fixed[]={bits(c),bits(a),bits(b),bits(x),bits(y),bits(a|b),m,(int)s.size()};
 for(int k=0;k<8;k++)out[k]=fixed[k];
 fill(out+8,out+32,0.f);
 for(int t=0;t<(int)s.size();t++)if(t!=i&&t!=j){
  int z=s[t],p=bits(z&a),q=bits(z&b),u=bits(z&c),v=bits(z&x),w=bits(z&y);
  int val[]={min(p,q),max(p,q),u,min(v,w),max(v,w),u+v+w};
  for(int h=0;h<6;h++){out[20+h]=max(out[20+h],float(val[h]));out[26+h]+=max(0,val[h]-1);}
  out[8]+=z==c;out[9]+=(z&c)==c;out[10]+=z==a||z==b;
  out[11]+=min(p,q)>=2;out[12]+=max(p,q)>=2;out[13]+=u>=2;
  out[14]+=v>=2||w>=2;out[15]+=v>=2&&w>=2;
  out[16]+=max(p,q)>bits(c);out[17]+=max(p,q)==bits(c);
  out[18]+=(p>=2)+(q>=2)-(u>=2)-(v>=2)-(w>=2);
  out[19]+=(p>1&&v<2)+(q>1&&w<2);
 }
}
extern "C" int matrix(const int *masks,int n,int m,float *out,int *pairs){
 V s(masks,masks+n);int k=0;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(bits(s[i]&s[j])>=2){
   features(s,i,j,m,out+k*F);pairs[k*2]=i;pairs[k*2+1]=j;++k;
 }
 return k;
}
int main(int argc,char **argv){
 if(argc!=4&&argc!=5)return 2;
 bool wide=argc==5;
 mt19937 r(atoi(argv[1]));int examples=atoi(argv[2]);
 FILE* fp=fopen(argv[3],"wb");if(!fp)return 1;
 constexpr int K=12;
 for(int e=0;e<examples;){
  int m=5+r()%7,n=10+r()%30;V s;
  if(wide){n=12+r()%53;m=5+r()%8;}
  int degree=2+r()%(m-2);
  for(int t=0;t<n;t++){
   int z=0,d=(r()%4==0?2+r()%(m-2):degree);
   if(wide&&r()%3==0)d=2+r()%3;
   while(bits(z)<d)z|=1<<(r()%m);
   s.push_back(z);
  }
  for(int step=0;step<10&&e<examples;step++){
   vector<Action> actions;
   for(int i=0;i<(int)s.size();i++)for(int j=i+1;j<(int)s.size();j++){
    int k=bits(s[i]&s[j]);
    if(k>=2)actions.push_back({i,j,int(k*1000+r()%2200)});
   }
   if(actions.size()<K)break;
   partial_sort(actions.begin(),actions.begin()+K,actions.end(),[](Action a,Action b){return a.key>b.key;});
   float data[K][F+1];int pick=0;
   for(int h=0;h<K;h++){
    auto [i,j,key]=actions[h];int c=s[i]&s[j];
    features(s,i,j,m,data[h]);V tmp=s;pairStep(tmp,i,j);
    float val=bits(c)-1;
    for(int it=0;it<3;it++)val+=greedy(tmp,r)/3.f;
    data[h][F]=val;
    if(val>data[pick][F])pick=h;
   }
   if(fwrite(data,sizeof data,1,fp)!=1)return 3;
   ++e;
   if(r()%3==0)pick=r()%K;
   pairStep(s,actions[pick].i,actions[pick].j);
  }
 }
 fclose(fp);
}
// Fast randomized maximum-reuse search for a computationally stronger control.
extern "C" int restarts(const int *masks,int n,int budget,int *pairs){
 mt19937 rng(113);
 int best=-1,count=0;
 for(int t=0;t<budget;t++){
  V s(masks,masks+n),active,trace;
  for(int i=0;i<n;i++)if(bits(s[i])>=2)active.push_back(i);
  int saving=0;
  while(true){
   int a=0,b=0,top=1,num=0;
   for(int u=0;u<(int)active.size();u++)for(int v=0;v<u;v++){
    int i=active[u],j=active[v],z=bits(s[i]&s[j]);
    if(z<2||z<top)continue;
    if(z>top){top=z;num=0;}
    if(rng()%++num==0){a=i;b=j;}
   }
   if(top<2)break;
   trace.push_back(a);trace.push_back(b);saving+=top-1;
   int c=s[a]&s[b];s[a]^=c;s[b]^=c;
   active.push_back(s.size());s.push_back(c);
   active.erase(remove_if(active.begin(),active.end(),[&](int k){return bits(s[k])<2;}),active.end());
  }
  if(saving>best){copy(trace.begin(),trace.end(),pairs);best=saving;count=trace.size()/2;}
 }
 return count;
}
// Paired intervention control. Reward only the forced next edge and its rollout.
extern "C" float continuation(const int *ptr,int n,int i,int j,int seed){
 V s(ptr,ptr+n);
 int now=bits(s[i]&s[j])-1;
 pairStep(s,i,j); mt19937 rng(seed);int total=0;
 for(int it=0;it<32;it++)total+=greedy(s,rng);
 return now+total/32.f;
}
// A nonlearned search using the same rollout policy used to form targets.
extern "C" int rollout_choice(const int *ptr,int n,int seed){
 V s(ptr,ptr+n);
 mt19937 r(seed); vector<Action> candidates;int index=0;
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
  int k=bits(s[i]&s[j]);if(k<2)continue;
  candidates.push_back({index++,i*n+j,int(k*1000+r()%2200)});
 }
 int count=min(12,index);
 partial_sort(candidates.begin(),candidates.begin()+count,candidates.end(),[](Action a,Action b){return a.key>b.key;});
 int best=-1,pick=-1;
 for(int h=0;h<count;h++){
  auto [idx,z,key]=candidates[h];int i=z/n,j=z%n;
  int score=3*(bits(s[i]&s[j])-1); V next=s;pairStep(next,i,j);
  for(int it=0;it<3;it++)score+=greedy(next,r);
  if(score>best){best=score;pick=idx;}
 }
 return pick;
}
