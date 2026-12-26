// Inference over equality paths in a partially observed steering table.
// No expected value of a hidden entry can reach the proposals or features.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <utility>
#include <numeric>
using std::vector;
using Site=std::pair<int,int>;
namespace {
constexpr int F=48, K=8, MAXVAR=1024;
struct Stat {
    float f[F]={};
    float rank=0;
    void vote(int group,float a,float b,float c,float d){
        int g=group*5;
        f[g]+=1; f[g+1]+=a;f[g+2]+=b; f[g+3]+=c;
        f[g+4]=std::max(f[g+4],d);
        rank+=d;
    }
};
}
// Arguments use a dense private numbering of the visible literals.
// -1 is an internal hole, never a Verilog don't-care or user assumption.
extern "C" int analog(int n,int w,int vars,const int* tab,int count,const int* ask,
                      int width,int dim,int* values,float* features){
    if(n<2||n>128||(n&(n-1))||w<1||w>512||vars<2||vars>MAXVAR||
       count<=0||count>n*w||width!=K||dim!=F||!tab||!ask||!values||!features)return 0;
    vector<vector<Site>> index(vars);
    vector<int> nr(n),nc(w),hr(n),hc(w);
    vector<vector<int>> inrow(n,vector<int>(vars)),incol(w,vector<int>(vars));
    for(int i=0;i<n;i++)for(int j=0;j<w;j++){
        int s=tab[i*w+j];
        if(s<-1||s>=vars)return 0;
        if(s<0){++hr[i];++hc[j];continue;}
        index[s].emplace_back(i,j);
        if(++inrow[i][s]==1)++nr[i];
        if(++incol[j][s]==1)++nc[j];
    }
    int filled=0;
    for(auto& v:index)filled+=v.size();
    if(!filled)return 0;
    auto low=[](int v){return 1.f/(1.f+std::abs(v));};
    vector<int> order(vars);
    for(int q=0;q<count;q++){
        int pos=ask[q];
        if(pos<0||pos>=n*w||tab[pos]>=0)return 0;
        int h=pos/w,i=pos%w;
        vector<Stat> score(vars);
        for(int r=0;r<n;r++){
            int a=tab[r*w+i];
            if(a<0)continue;
            int mask=h^r, step=h-r, len=__builtin_popcount((unsigned)mask);
            float x=1.f/len,y=low(step),z=(float)nr[r]/w;
            score[a].vote(0,x,y,z,x+y);
            auto& sites=index[a];
            size_t stride=(sites.size()+95)/96;
            for(size_t k=0;k<sites.size();k+=stride){
                auto [s,j]=sites[k];
                if(s==r)continue;
                float rel=1.f/std::sqrt((float)(inrow[r][a]*inrow[s][a]));
                auto see=[&](int t,int f){
                    int v=tab[t*w+j];
                    if(v<0)return;
                    float reliable=rel/(float)inrow[t][v];
                    score[v].vote(f,x,low(i-j),reliable,reliable*(.5f+x));
                };
                int t=s+step;
                if(t>=0&&t<n)see(t,1);
                else see(t&(n-1),2);
                see(s^mask,(s&mask)==(r&mask)?3:4);
                if(i!=j){
                    int l=i+(i-j);
                    // Reflect equal row and lane offsets when the two
                    // points lie on a repeated translation orbit.
                    if(2*r-s==h && l>=0 && l<w){
                        int v=tab[r*w+l];
                        if(v>=0)score[v].vote(5,x,y,rel,rel*2);
                    }
                }
            }
        }
        // Neighboring lane copies and within-row shared sources.
        for(int j=0;j<w;j++){
            int a=tab[h*w+j];
            if(a<0)continue;
            score[a].vote(6,low(i-j),(i-j==1),(j-i==1),low(i-j));
            for(int r=0;r<n;r++)if(tab[r*w+j]==a&&tab[r*w+i]>=0){
                int v=tab[r*w+i];
                score[v].vote(7,low(i-j),low(h-r),1.f/inrow[r][a],1.f/inrow[r][a]);
            }
        }
        int usable=0;
        for(int v=0;v<vars;v++)if(!index[v].empty()){
            auto& c=score[v]; int hits=index[v].size();
            float *p=c.f+40;
            p[0]=std::log1p(hits);p[1]=v==0;p[2]=v==1;
            p[3]=(float)inrow[h][v]/w;p[4]=(float)incol[i][v]/n;
            p[5]=(float)nr[h]/w;p[6]=(float)nc[i]/n;p[7]=(float)hc[i]/n;
            c.rank+=.125f*hits/filled;
            order[usable++]=v;
        }
        int top=std::min(usable,K);
        std::partial_sort(order.begin(),order.begin()+top,order.begin()+usable,[&](int a,int b){
            return score[a].rank!=score[b].rank?score[a].rank>score[b].rank:a<b;
        });
        for(int j=0;j<K;j++){
            int cell=q*K+j;
            int v=j<top?order[j]:-1;
            values[cell]=v;
            for(int k=0;k<F;k++){
                float x=v<0?0.f:score[v].f[k];
                features[cell*F+k]=k<40?std::log1p(x):x;
            }
        }
    }
    return 1;
}

