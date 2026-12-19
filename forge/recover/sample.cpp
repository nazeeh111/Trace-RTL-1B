// Procedural circuit-to-specification pretraining.  All state is seed-local.
#include <array>
#include <algorithm>
#include <cstdint>
#include <random>
using namespace std;
namespace {
using U=uint64_t;
constexpr int MAX=24;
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
inline U gate(U a,U b,int op){
  if(op==4)return a^b;
  return (op&1?~a:a)&(op&2?~b:b);
}
inline int swapped(int op){return op==1?2:op==2?1:op;}
}

// Features P(x_i=a,x_j=b,y=c | care) plus support and conditional
// min/max over third-signal interventions. Input arrays are packed into U64.
extern "C" void features(int B,int N,int L,const U* X,const U* Y,const U* C,float* dst,int F){
  for(int b=0;b<B;b++){
    const U *x=X+b*N*L,*y=Y+b*L,*c=C+b*L;
    int total=0;for(int l=0;l<L;l++)total+=__builtin_popcountll(c[l]);
    float inv=1.f/max(1,total);
    for(int i=0;i<N;i++)for(int j=i;j<N;j++){
      auto p=dst+((b*N+i)*N+j)*F;
      auto q=dst+((b*N+j)*N+i)*F;
      int cnt[8]={},agg[MAX][8]={};
      for(int l=0;l<L;l++){
        U a=x[i*L+l],d=x[j*L+l];
        for(int u=0;u<4;u++){
          U region=(u&1?a:~a)&(u&2?d:~d)&c[l];
          U z[2]={region&~y[l],region&y[l]};
          cnt[u*2]+=__builtin_popcountll(z[0]);
          cnt[u*2+1]+=__builtin_popcountll(z[1]);
          if(F>8)for(int k=0;k<N;k++)if(k!=i&&k!=j){
            agg[k][u*2]+=__builtin_popcountll(z[0]&x[k*L+l]);
            agg[k][u*2+1]+=__builtin_popcountll(z[1]&x[k*L+l]);
          }
        }
      }
      for(int u=0;u<4;u++){
        int t=swapped(u);
        for(int h=0;h<2;h++)p[u*2+h]=q[t*2+h]=cnt[u*2+h]*inv;
        if(F>8){
          int zeros=cnt[u*2],ones=cnt[u*2+1];
          int best=0,adj=0;
          for(int k=0;k<N;k++)if(k!=i&&k!=j){
            int a=agg[k][u*2],d=agg[k][u*2+1];
            best=max(best,abs(2*(a-d)-(zeros-ones)));
            adj=max(adj,abs(a*ones-d*zeros));
          }
          p[8+u]=q[8+t]=best*inv;
          p[12+u]=q[12+t]=adj*inv*inv;
        }
      }
    }
  }
}
extern "C" int generate(U seed,int B,int N,int minops,int maxops,int mode,U* X,U* Y,U* C,float* labels,int* sizes){
  RNG rng{seed};
  int attempts=0,b=0;
  while(b<B && attempts++<B*50){
    U sig[MAX+20];
    int pool[MAX+20],used[MAX+20]={};
    int len=minops+rng.draw(maxops+1-minops);
    int leaves=min(N,len+1);
    for(int i=0;i<N;i++){
      U s=rng.next();
      // Some signals are sparse or correlated. This models simulation of internal nodes.
      if(mode!=0 && rng.draw(3)==0){
        U cond=(i>0 && rng.draw(2))?sig[rng.draw(i)]:rng.next();
        s=rng.draw(2)?s&cond:s|cond;
      }
      sig[i]=s;
      pool[i]=i;
    }
    for(int i=0;i<N;i++)swap(pool[i],pool[i+rng.draw(N-i)]);
    int n=leaves;
    int actions[MAX*2],na=0;
    bool ok=true;
    // Every tree leaf references a live input; every generated action is on a path to y.
    for(int j=0;j<len;j++){
      int i=(j>0 && mode==2)?n-1:rng.draw(n);
      int a=pool[i];pool[i]=pool[--n];
      int h=rng.draw(n);int d=pool[h];pool[h]=pool[--n];
      if(d<a)swap(a,d);
      int op=(rng.draw(5)==0)?4:rng.draw(4);
      if(mode==3 && j%2==0)op=4;
      if(a<N&&d<N)actions[na++]=(a*N+d)*5+op;
      U s=gate(sig[a],sig[d],op);
      if(!s || !~s || s==sig[a] || s==sig[d]){ok=false;break;}
      sig[N+j]=rng.draw(2)?s:~s;
      pool[n++]=N+j;
      if(j+1<len && len-j>n-1+1){
        int next=rng.draw(N+j);
        pool[n++]=next;
      }
    }
    if(!ok || n!=1 || na==0)continue;
    U y=sig[pool[0]], c=(mode!=0 && rng.draw(2))?(rng.next()|rng.next()):~U(0);
    if(min(__builtin_popcountll(c&y),__builtin_popcountll(c&~y))<2)continue;
    for(int i=0;i<N;i++)if(!((sig[i]^y)&c)||!((~sig[i]^y)&c))ok=false;
    if(!ok)continue;
    for(int i=0;i<N;i++)X[b*N+i]=sig[i];
    Y[b]=y;C[b]=c;sizes[b]=len;
    for(int i=0;i<na;i++)labels[b*N*N*5+actions[i]]+=1.f/na;
    ++b;
  }
  return b;
}
