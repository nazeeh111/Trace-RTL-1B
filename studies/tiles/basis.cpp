// Synthesize control-programmable repeated logic. Each mode supplies a
// set of legal local responses for propagate, resolve and readout. One
// extra hidden truth table is free to implement a different function in
// every mode, but it must have one shared implementation across modes.
// Preserve the correlations between its values and the encoding of state
// as a mask of feasible witnesses, instead of intersecting marginals.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Mask=uint16_t;
using Live=uint64_t;

static int eval(int x,int y,int v) {
    return 15 & ((v&1?~x&~y:0) | (v&2?x&~y:0) | (v&4?~x&y:0) | (v&8?x&y:0));
}

static int lsb(Live v) {return __builtin_ctzll(v);}

// A secondary operand pair can be AB, AH or BH. Given the required set
// of responses, compute all 16 instructions on that pair producing one.
struct Project {
    Mask resp[3][16][16]={};
    Project(){
        for(int op=0;op<3;++op)
            for(int h=0;h<16;++h)
                for(int v=0;v<16;++v) {
                    int z=eval(op==2?12:10,op?h:12,v);
                    resp[op][h][z]|=1u<<v;
                }
    }
    Mask accept(int op,int h,Mask choices)const {
        if(choices==65535)return 65535;
        if(!op)return choices;
        Mask v=0;
        for(;choices;choices&=choices-1)v|=resp[op][h][lsb(choices)];
        return v;
    }
};
static const Project project;

struct Entry {
    std::array<Mask,64> feasible{};
    Live live=0;
    Mask unite(Live set)const {
        Mask val=0;
        while(set) {
            val|=feasible[lsb(set)];
            set&=set-1;
        }
        return val;
    }
    Live filter(Live set,Mask cap)const {
        Live val=0;
        while(set) {
            if(feasible[lsb(set)]&cap) val|=set&-set;
            set&=set-1;
        }
        return val;
    }
};

// Input: 4 alternative state responses x 3 roles per distinct behavior.
// A zero response mask marks a disabled alternative. Slot 0-15 names
// the hidden function, with the upper bits giving the alternative.
struct Row {
    Entry terms[10];
    Row(const Mask* spec){
        for(int i=0;i<64;++i) {
            auto sub=spec+3*(i>>4);
            if(!sub[0]||!sub[1]||!sub[2])continue;
            int h=i&15;
            terms[0].feasible[i]=1u<<h;
            terms[0].live|=Live(1)<<i;
            for(int j=0;j<3;++j)for(int w=0;w<3;++w) {
                auto& q=terms[1+j*3+w];
                q.feasible[i]=project.accept(w,h,sub[j]);
                if(q.feasible[i])q.live|=Live(1)<<i;
            }
        }
    }
};

inline static int next(const Mask* demand,int n,const Mask* bank,int count) {
    for(int i=0;i<count;++i) {
        Mask b=bank[i];
        int j=0;
        while(j<n&&(demand[j]&b))++j;
        if(j==n)return i;
    }
    return -1;
}

extern "C" int solve(int n,int nb,int p,const Mask* spec,const Mask* bank,
                 const int* tasks,const Live* forced,int* out,Live* witness){
    if(n<1||n>1024||nb<1||nb>65536||p<1)return -1;
    std::vector<Row> rows; rows.reserve(n);
    for(int i=0;i<n;++i)rows.emplace_back(spec+12*i);
    std::vector<Live> live(n);
    std::vector<Mask> demands(n);
    int count=0;
    for(int j=0;j<p;++j) {
        const int* config=tasks+7*j;
        int ids[4]={0,0,0,0},seen=0;
        auto order=config+3;
        for(int r=0;r<4;++r) {
            if(order[r]<0||order[r]>3||(seen&(1<<order[r])))return -2;
            seen|=1<<order[r];
            if(r==3)continue;
            if(config[r]<0||config[r]>2)return -3;
            ids[r+1]=1+r*3+config[r];
        }
        bool ok=true;
        for(int i=0;i<n;++i) {
            Live active=forced[j*n+i];
            for(int k:ids)active&=rows[i].terms[k].live;
            if(!active){ok=false;break;}
            live[i]=active;
        }
        if(!ok)continue;
        for(int r=0;r<4;++r) {
            int k=order[r],id=ids[k];
            for(int i=0;i<n;++i)demands[i]=rows[i].terms[id].unite(live[i]);
            int slot=next(demands.data(),n,bank,nb);
            if(slot<0)return -4;
            out[j*4+k]=slot;
            for(int i=0;i<n;++i) {
                live[i]=rows[i].terms[id].filter(live[i],bank[slot]);
                if(!live[i])return -5;
            }
        }
        std::copy(live.begin(),live.end(),witness+j*n);
        ++count;
    }
    return count;
}
