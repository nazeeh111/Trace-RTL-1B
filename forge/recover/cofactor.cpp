// Empirical Boolean derivatives and partial decomposition certificates.
// A context is an assignment to all available divisors except the selected pair.
// Two cared rows with opposite targets that collide after a projection disprove
// that projection. Global truth is still checked independently after decoding.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
using namespace std;
namespace {
using U=uint64_t;
constexpr int MAX=24,BW=24;
struct Cell {
  int hist[8]={},bad[5]={},good[5]={},partial[5]={};
  int full=0,mixed=0,total=0;
  void push(unsigned v){
    int zero=v&15,one=v>>4;
    if(zero&one)return;
    int support=zero|one;
    total++;
    if(support==15){hist[min(one,15-one)]++;full++;}
    if(!zero||!one)return;
    mixed++;
    for(int k=0;k<5;k++){
      int f=k==4?6:1<<(3^k);
      int pos=one&f,neg=zero&f;
      int a=one&~f,b=zero&~f;
      if((pos&&neg)||(a&&b))bad[k]++;
      else good[k]++;
      // Can the first operand disappear if the second remains available?
      if(((pos&(neg<<1))|(neg&(pos<<1))|(a&(b<<1))|(b&(a<<1)))&10)partial[k]++;
    }
  }
  void store(float* x){
    for(int i=0;i<8;i++)x[i]=float(hist[i])/max(1,full);
    for(int i=0;i<5;i++){
      x[8+i]=float(good[i])/max(1,total);
      x[13+i]=float(bad[i])/max(1,total);
      x[18+i]=float(partial[i])/max(1,total);
    }
    x[23]=float(full)/max(1,total);
  }
};
unsigned flip(unsigned x){return (x&0x99)|((x&0x22)<<1)|((x&0x44)>>1);}
}
extern "C" void derivatives(int B,int N,int L,const U *X,const U *Y,const U *C,float* out){
  // For large divisor sets, compress projected keys into a sparse open-addressed table.
  int cap=1;
  while(cap<4*L*64)cap*=2;
  int size=1<<min(N,14);
  bool small=N<=14;
  vector<unsigned> values(small?size:cap);
  vector<unsigned> keys(cap),used(L*64),row(L*64),t(L*64);
  for(int b=0;b<B;b++){
    auto base=out+b*N*N*BW;
    int count=0;
    auto x=X+b*N*L;
    for(int k=0;k<L;k++){
      U live=C[b*L+k];
      while(live){
        int pos=__builtin_ctzll(live);
        live&=live-1;
        unsigned a=0;
        for(int i=0;i<N;i++)a|=((x[i*L+k]>>pos)&1)<<i;
        row[count]=a;
        t[count++]=((Y[b*L+k]>>pos)&1)*4;
      }
    }
    for(int i=0;i<N;i++){
      fill(base+(i*N+i)*BW,base+(i*N+i+1)*BW,0);
      for(int j=i+1;j<N;j++){
        unsigned m=~((1u<<i)|(1u<<j));
        int n=0;
        for(int k=0;k<count;k++){
          unsigned v=row[k],id=v&m,idx=id;
          if(!small){
            idx=(id*2654435769u)>>(32-__builtin_ctz((unsigned)cap));
            while(values[idx]&&keys[idx]!=id)idx=(idx+1)&(cap-1);
            keys[idx]=id;
          }
          if(values[idx]==0)used[n++]=idx;
          values[idx]|=1u<<(((v>>i)&1)+(((v>>j)&1)<<1)+t[k]);
        }
        Cell a,c;
        for(int k=0;k<n;k++){
          unsigned v=values[used[k]];
          if(v&(v-1)){a.push(v);c.push(flip(v));}
          values[used[k]]=0;
        }
        a.store(base+(i*N+j)*BW);
        c.store(base+(j*N+i)*BW);
      }
    }
  }
}
