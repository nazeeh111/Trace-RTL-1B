// Synthetic reconvergent gate problems, factored into exact truth tables and trace draws.
// Each instance has 8 formal inputs. All 256 assignments are available to a bounded
// equivalence checker. Only the sampled columns are presented to the policy network.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <cstring>
using namespace std;
namespace {
using U=uint64_t;
constexpr int N=8, K=4, MAX=20;
struct RNG {
  U x;
  U next() {
    U z=(x+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
  }
  int draw(int n){return (int)(next()%n);}
};
struct Vec {
  U v[K];
  Vec operator~()const {Vec a;for(int i=0;i<K;i++)a.v[i]=~v[i];return a;}
  Vec operator&(Vec b)const {Vec a;for(int i=0;i<K;i++)a.v[i]=v[i]&b.v[i];return a;}
  Vec operator^(Vec b)const {Vec a;for(int i=0;i<K;i++)a.v[i]=v[i]^b.v[i];return a;}
  bool operator==(Vec b)const{return memcmp(v,b.v,sizeof(v))==0;}
  bool empty()const{return (*this)==Vec{};}
  int count()const{return __builtin_popcountll(v[0])+__builtin_popcountll(v[1])+__builtin_popcountll(v[2])+__builtin_popcountll(v[3]);}
  void set(int k){v[k/64]|=U(1)<<(k%64);}
  void clear(int k){v[k/64]&=~(U(1)<<(k%64));}
  int get(int k)const{return (v[k/64]>>(k%64))&1;}
  int find(int offset)const{
    for(int i=0;i<4;i++){
      int j=((offset>>6)+i)%4;
      U w=v[j];
      if(!w)continue;
      int s=offset&63;
      U r=s?(w>>s)|(w<<(64-s)):w;
      return j*64+((__builtin_ctzll(r)+s)&63);
    }
    return -1;
  }
};
Vec combine(Vec a,Vec b,int op){
  if(op==4)return a^b;
  return (op&1?~a:a)&(op&2?~b:b);
}
struct Problem {
  Vec x[MAX],y,care;
  int labels[MAX],n=0,size=0;
  bool build(RNG& r,int family){
    n=0;size=0;
    Vec pi[N]={};
    for(int i=0;i<N;i++)for(int k=0;k<256;k++)if(k&(1<<i))pi[i].set(k);
    int pool[MAX];
    for(int i=0;i<N;i++){
      x[i]=pi[i];
      if(family!=0 && i>0 && r.draw(4)==0)
        x[i]=combine(pi[i],pi[r.draw(i)],r.draw(5));
      pool[i]=i;
    }
    for(int i=0;i<N;i++)swap(pool[i],pool[i+r.draw(N-i)]);
    // As in a DAG one divisor can feed several different gates, including
    // overlaps with a subtree. Suppress explicit comparator / mux templates.
    int length=2+r.draw(6);
    int l=family==0?length+1:2+r.draw(length);
    for(int j=0;j<length;j++){
      int a1=r.draw(l);
      int a=pool[a1];
      pool[a1]=pool[--l];
      int a2=r.draw(l);
      int b=pool[a2];
      pool[a2]=pool[--l];
      if(a==b)return false;
      if(a>b)swap(a,b);
      int op=r.draw(5);
      Vec s=combine(x[a],x[b],op);
      if(s.empty()||(~s).empty())return false;
      for(int i=0;i<N+j;i++)if(s==x[i]||s==~x[i])return false;
      x[N+j]=r.draw(2)?s:~s;
      if(a<N&&b<N)labels[n++]=(a*N+b)*5+op;
      pool[l++]=N+j;
      if(l<length-j && (l==1 || !r.draw(2) || length-j-l>=length-j-1)){
        // Prefer true re-use over extra irrelevant leaves.
        int v=(r.draw(3)==0)?r.draw(N+j):(r.draw(2)?a:b);
        pool[l++]=v;
      }
    }
    if(l!=1||n==0)return false;
    size=length;
    y=x[N+length-1];
    care=~Vec{};
    if(family!=0 && r.draw(3)){
      int a=r.draw(N),b=(a+1+r.draw(N-1))%N;
      Vec skip=combine(pi[a],pi[b],r.draw(5));
      if(family==2)skip=skip&pi[(a+2)%N];
      care=~skip;
    }
    int n1=(y&care).count(),n0=(~y&care).count();
    if(min(n1,n0)<2)return false;
    for(int i=0;i<N;i++)if(((x[i]^y)&care).empty()||((~x[i]^y)&care).empty())return false;
    return true;
  }

  // Add an exact falsifying assignment when a wrong cheap expression
  // agrees with the trace. A full equivalent expression never yields a witness.
  Vec traces(RNG& r,int width,int feedback,int &failed)const{
    Vec live=care,seen={};
    int total=0;
    auto record=[&](int k){if(k>=0){seen.set(k);live.clear(k);total++;}};
    // Without replacement and not restricted to the early truth word.
    int budget=min(width,care.count());
    while(total<budget/2)record(live.find(r.draw(256)));
    int first=total;
    if(feedback){
      auto falsify=[&](Vec z){
        if(total>=budget)return;
        Vec diff=(z^y)&care;
        if((diff&seen).empty())record(diff.find(r.draw(256)));
        else if(((~diff)&seen).empty())record(((~diff)&care).find(r.draw(256)));
      };
      falsify(Vec{});
      for(int i=0;i<N;i++)falsify(x[i]);
      // Shuffle actions to avoid favouring low-index inputs.
      int ord[N];
      for(int i=0;i<N;i++)ord[i]=i;
      for(int i=0;i<N;i++)swap(ord[i],ord[i+r.draw(N-i)]);
      for(int i=0;i<N && total<budget;i++)for(int j=0;j<i && total<budget;j++){
        int start=r.draw(5);
        for(int h=0;h<5;h++)falsify(combine(x[ord[i]],x[ord[j]],(start+h)%5));
      }
      // Also refute low-cost two-gate approximations after the first sweep.
      for(int u=0;u<64 && total<budget;u++){
        int i=r.draw(N),j=(i+1+r.draw(N-1))%N,k=r.draw(N);
        Vec a=combine(x[i],x[j],r.draw(5));
        for(int h=0;h<5;h++)falsify(combine(a,x[k],h));
      }
    }
    failed=total-first;
    while(total<budget)record(live.find(r.draw(256)));
    return seen;
  }
};
}
extern "C" int tutorial(U seed,int batch,int family,int observations,int feedback,U* X,U* Y,U* care,float* target,int* stats){
  RNG r{seed};int step=0;
  for(int i=0;i<batch;i++){
    Problem p;
    while(!p.build(r,family))if(++step>200*batch)return i;
    int cex=0;
    RNG sampler{r.next()};
    auto c=observations>=256?p.care:p.traces(sampler,observations,feedback,cex);
    for(int j=0;j<K;j++){
      Y[i*K+j]=p.y.v[j];
      care[i*K+j]=c.v[j];
      for(int a=0;a<N;a++)X[i*N*K+a*K+j]=p.x[a].v[j];
    }
    for(int j=0;j<p.n;j++)target[i*N*N*5+p.labels[j]]+=1.f/p.n;
    stats[3*i]=p.size;stats[3*i+1]=cex;stats[3*i+2]=c.count();
  }
  return batch;
}
