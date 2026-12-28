// Two internal signals may each denote any of sixteen functions of
// the operands. Keep the full (polarity,h,k) relation for every mode.
// One common technology response set is chosen for each node.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
using U=uint64_t;
using M=uint16_t;
static inline int low(U x){return __builtin_ctzll(x);}

struct Bits {
    U a[16]={};
    void put(int j){a[j/64]|=U(1)<<(j%64);}
    int first()const{
        for(int i=0;i<16;i++)if(a[i])return 64*i+low(a[i]);
        return -1;
    }
    int size()const{
        int n=0;
        for(U w:a)n+=__builtin_popcountll(w);
        return n;
    }
};
constexpr int wires[6][2]={{0,1},{0,2},{1,2},{0,3},{1,3},{2,3}};

int eval(int x,int y,int v){
    return 15&((v&1?~x&~y:0)|(v&2?x&~y:0)|(v&4?~x&y:0)|(v&8?x&y:0));
}

struct Maps {
    M f[6][256][16]={};
    Maps(){
        for(int j=0;j<256;j++){
            int col[]={10,12,j&15,j>>4};
            for(int i=0;i<6;i++) {
                int a=col[wires[i][0]],b=col[wires[i][1]];
                for(int v=0;v<16;v++)f[i][j][eval(a,b,v)]|=M(1)<<v;
            }
        }
    }
    M possible(int wire,int jk,M choices)const{
        if(choices==65535)return choices;
        M z=0;
        auto tab=f[wire][jk];
        while(choices){z|=tab[low(choices)];choices&=choices-1;}
        return z;
    }
};
const Maps maps;

struct Domain {
    M functions[1024]={};
    Bits valid;
    void add(int index,M v){
        if(!v)return;
        valid.put(index);functions[index]=v;
    }
    M any(const Bits& live)const{
        M sum=0;
        for(int i=0;i<16;i++){
            U words=live.a[i];
            const M* base=functions+i*64;
            while(words){
                sum|=base[low(words)];
                if(sum==65535)return sum;
                words&=words-1;
            }
        }
        return sum;
    }
    void narrow(Bits& live,M mask)const{
        if(mask==65535)return;
        for(int i=0;i<16;i++){
            U words=live.a[i],hit=0;
            const M* base=functions+i*64;
            while(words){
                if(base[low(words)]&mask)hit|=words&-words;
                words&=words-1;
            }
            live.a[i]=hit;
        }
    }
};

struct Row {
    // Input address 256*phase+16*k+h.
    Domain at[22];
    explicit Row(const M* spec) {
        for(int phase=0;phase<4;phase++){
            const M* q=spec+3*phase;
            if(!q[0]||!q[1]||!q[2])continue;
            for(int i=0;i<256;i++){
                int idx=i+256*phase;
                at[0].add(idx,M(1)<<(i&15));
                for(int s=0;s<3;s++)at[1+s].add(idx,maps.possible(s,i,M(1)<<(i>>4)));
                for(int t=0;t<3;t++)for(int j=0;j<6;j++)
                    at[4+6*t+j].add(idx,maps.possible(j,i,q[t]));
            }
        }
    }
};

inline int select(const M* demand,int n,const M* bank,int count) {
    for(int i=0;i<count;i++){
        M cap=bank[i];
        int j=0;
        while(j<n&&(demand[j]&cap))j++;
        if(j==n)return i;
    }
    return -1;
}
}


// Programs are four edge selectors followed by a permutation of the
// five node slots. The output includes one replayable choice per mode.
extern "C" int mesh(int n,int count,int batch,const M* spec,const M* bank,
                    const int* program,int* index,int* proof,int* freedom) {
    if(n<1||n>96||count<=0||count>65536||batch<1)return -1;
    std::vector<Row> rows;rows.reserve(n);
    for(int j=0;j<n;j++)rows.emplace_back(spec+12*j);
    int found=0;
    Bits active[96];
    M masks[96];
    for(int b=0;b<batch;b++) {
        auto plan=program+9*b;
        int read[5]={0,1+plan[0],4+plan[1],10+plan[2],16+plan[3]};
        int seen=0;
        for(int i=0;i<5;i++) {
            if(plan[i+4]<0||plan[i+4]>=5)return -2;
            seen|=1<<plan[i+4];
            if(i<4&&(plan[i]<0||plan[i]>=(i?6:3)))return -2;
        }
        if(seen!=31)return -2;
        bool valid=true;
        for(int j=0;j<n;j++) {
            const auto& d=rows[j].at;
            auto& a=active[j];
            auto& u=d[read[1]].valid;
            auto& v=d[read[2]].valid;
            auto& w=d[read[3]].valid;
            auto& x=d[read[4]].valid;
            U allowed=0;
            for(int t=0;t<16;t++){
                a.a[t]=u.a[t]&v.a[t]&w.a[t]&x.a[t];
                allowed|=a.a[t];
            }
            if(!allowed){valid=false;break;}
        }
        if(!valid)continue;
        for(int i=0;i<5;i++) {
            int s=plan[4+i],id=read[s];
            for(int j=0;j<n;j++)masks[j]=rows[j].at[id].any(active[j]);
            int pos=select(masks,n,bank,count);
            if(pos<0)return -3;
            index[5*b+s]=pos;
            int remaining=0;
            for(int j=0;j<n;j++){
                rows[j].at[id].narrow(active[j],bank[pos]);
                remaining+=active[j].size();
            }
            freedom[5*b+i]=remaining;
        }
        for(int j=0;j<n;j++){
            int y=active[j].first();
            if(y<0)return -4;
            proof[n*b+j]=y;
        }
        found++;
    }
    return found;
}
