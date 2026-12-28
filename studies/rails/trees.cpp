// A compact witness for every four-input truth table. Each record
// realizes its function by two children and optional complemented edges.
// Size minimizes the unfolded AND tree; this need not minimize a DAG.
#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {
using T=uint16_t;
constexpr int N=65536;
struct Node {
    int size=999,depth=999;
    T a=0,b=0;
    int negated=0;
};
using Level=std::vector<T>;
struct Table {
    std::vector<Node> table=std::vector<Node>(N);
    int count=0;
    std::array<Level,32> levels;
    void add(T f,int size,int depth,T a,T b) {
        auto& q=table[f];
        if(q.size<size||(q.size==size&&q.depth<=depth))return;
        if(q.size>size) {
            count+=2;
            levels[size].push_back(f);
            levels[size].push_back(T(~f));
        }
        q=Node{size,depth,a,b,0};
        table[T(~f)]=Node{size,depth,a,b,1};
    }
    int fill(){
        for(T f:{0,43690,52428,61680,65280})add(f,0,0,0,0);
        for(int d=1;d<int(levels.size());d++) {
            for(int i=0;i<=(d-1)/2;i++) {
                int k=d-i-1;
                for(T a:levels[i]) {
                    auto x=table[a].depth;
                    for(T b:levels[k]) {
                        if(i==k&&a>=b)continue;
                        T f=a&b;
                        if(table[f].size<d)continue;
                        add(f,d,1+std::max(x,table[b].depth),a,b);
                    }
                }
            }
            if(count==N)return d;
        }
        return -1;
    }
};
}

extern "C" int generate(int* data) {
    Table t;
    int result=t.fill();
    if(result<0)return result;
    for(auto& q:t.table) {
        *data++=q.size;
        *data++=q.depth;
        *data++=q.a;
        *data++=q.b;
        *data++=q.negated;
    }
    return result;
}
