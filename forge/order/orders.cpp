// Shared signed cofactor states for one multi-output Boolean specification.
// Exact mode fills the subset lattice. Inference visits only the first two levels.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
namespace {
using Row=std::string;
using State=std::vector<Row>;
constexpr int fields=16;

// Remove free constant and literal nodes. All other functions share their
// complement via a sign bit, so store just the phase that is zero at row 0.
int shape(Row& f) {
    if (f[0]) for (char& x:f) x^=1;
    auto first=f.find(char(1));
    if (first==Row::npos) return 0;
    if ((first&(first-1))!=0) return 2;
    for(size_t i=first;i<f.size();++i)
        if ((f[i]!=0)!=((i&first)!=0)) return 2;
    return 1;
}

void emit(const State& from, int j, int* z, State* next){
    int stride=1<<j, count=from.size();
    z[0]=count;
    std::unordered_set<Row> bank;
    bank.reserve(2*count);
    for (const Row& row:from) {
        int half=int(row.size())/2;
        Row a(half,0),b(half,0);
        for (int u=0;u<half;u+=stride){
            std::memcpy(&a[u],&row[2*u],stride);
            std::memcpy(&b[u],&row[2*u+stride],stride);
        }
        bool changed=a!=b;
        int n01=0,n10=0;
        if(changed)for(int i=0;i<half;++i) {
            n01+=int(a[i]<b[i]); n10+=int(a[i]>b[i]);
        }
        int p=shape(a),q=shape(b);
        if(changed) {
            ++z[1];
            if(!p&&!q) throw std::runtime_error("literal in state");
            if(!p||!q) ++z[2];
            else if(a==b) ++z[3];
            else ++z[4];
            z[5]+=int(p==1)+int(q==1);
            z[6]+=int(p==1&&q==1);
            z[7]+=int(!n01||!n10);
            z[8]+=n01+n10;
            z[9]+=std::min(n01,n10);
            z[10]+=int(n01+n10==1);
        }
        auto put=[&](Row& r,int t){
            if(t==2) {
                ++z[11];
                if(!bank.insert(std::move(r)).second)++z[12];
            }
        };
        put(a,p);
        if(changed)put(b,q);
    }
    z[13]=int(bank.size());
    // Units of 0.266 square microns. Unknown phases cost half way
    // between an inverting and a positive gate, rounded up.
    z[14]=4*z[2]+6*z[3]+7*z[4];
    z[15]=from.empty()?0:int(from[0].size()/2);
    if(next){
        next->reserve(bank.size());
        for(auto& key:bank)next->push_back(key);
    }
}

int run(int n,int m,const uint8_t* data,int full,int* result){
    if(n<2||n>14||m<1||m>192||(full&&n>10))return -1;
    int rows=full?(1<<n):n+1;
    std::vector<State> states(rows);
    std::unordered_set<Row> cases;
    for(int i=0;i<m;++i){
        Row s(reinterpret_cast<const char*>(data)+i*(1<<n),1<<n);
        if(shape(s)==2)cases.insert(std::move(s));
    }
    for(const auto& x:cases)states[0].push_back(x);
    for(int row=0;row<rows;++row){
        int used=full?row:(row?1<<(row-1):0),level=0;
        auto& src=states[row];
        int* table=result+row*n*fields;
        for(int j=0;j<n;++j)if((used&(1<<j))==0){
            // A single canonical parent builds each successor. Different
            // prefixes with the same eliminated set have identical rows.
            bool materialize=full?used<(1<<j):!row;
            int dest=full?(used|(1<<j)):(j+1);
            emit(src,level++,table+j*fields,materialize?&states[dest]:nullptr);
        }
        State().swap(src);
    }
    return 0;
}
}
extern "C" int measures(int n,int m,const uint8_t* x,int full,int* out){
    try{return run(n,m,x,full,out);}catch(...){return -2;}
}
