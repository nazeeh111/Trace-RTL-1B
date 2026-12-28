// Each program has two free input bits and three ordered outputs.
// Rather than commit to completing one missing row at a time, carry
// all admissible triples of binary responses, conditioned on a shared
// wiring diagram and available sets of instruction functions.
#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <unordered_map>

using U = uint16_t;

static int eval(int a,int b,int t) {
    return ((t&1 ? ~a & ~b : 0) | (t&2 ? a & ~b : 0) |
            (t&4 ? ~a & b : 0) | (t&8 ? a & b : 0)) & 15;
}

struct Paths {
    std::array<std::vector<U>,4096> sets;
    Paths(const int* wire) {
        for (int k=0;k<4096;++k) {
            int x[5]={10,12,0,0,0};
            for (int i=0;i<3;++i) {
                x[2+wire[3*i]] = eval(x[wire[3*i+1]],x[wire[3*i+2]],(k>>(4*i))&15);
            }
            sets[x[2]|(x[3]<<4)|(x[4]<<8)].push_back(U(k));
        }
    }
};

struct Rows {
    std::array<std::vector<U>,3> allow;
    U frozen[3]={};
    std::vector<U> active;
};

static int first_choice(std::vector<U> masks,const U* bank,int count) {
    std::sort(masks.begin(),masks.end());
    masks.erase(std::unique(masks.begin(),masks.end()),masks.end());
    for (int r=0;r<count;++r) {
        U s=bank[r];
        bool ok=true;
        for (U v:masks) if (!(s&v)) {ok=false;break;}
        if (ok) return r;
    }
    return -1;
}

// Output row: three bank indices, followed by one fully specified
// response triple per distinct functional demand. -1 denotes impossible.
extern "C" int construct(int n,int nw,int nb,int np,const U* allowed,const int* wiring,
                  const U* bank,const int* order,int* result,uint32_t* totals) {
    if (n<1 || n>512 || nw<1 || nb<1 || np<1) return -1;
    int successes=0;
    std::vector<std::vector<U>> entries(n);
    for (int i=0;i<n;++i) {
        for (int j=0;j<4096;++j) {
            if ((allowed[3*i] & (1<<(j&15))) && (allowed[3*i+1] & (1<<(j>>4&15)))
                && (allowed[3*i+2] & (1<<(j>>8)))) entries[i].push_back(U(j));
        }
        if (entries[i].empty()) return -2;
    }
    for (int d=0;d<nw;++d) {
        const int* wire=wiring+9*d;
        int ready=3;
        for (int k=0;k<3;++k) {
            int out=wire[3*k],a=wire[3*k+1],b=wire[3*k+2];
            if (out<0 || out>=3 || (ready & (4<<out)) || a<0 || b<0 || a>=5 || b>=5 ||
              !(ready&(1<<a)) || !(ready&(1<<b))) return -3;
            ready |= 4<<out;
        }
        Paths dag(wire);
        std::vector<Rows> rows(n);
        bool valid=true;
        for (int i=0;i<n;++i) {
            auto& q=rows[i];
            for (U code:entries[i]) {
                auto& pool=dag.sets[code];
                q.active.insert(q.active.end(),pool.begin(),pool.end());
            }
            if (q.active.empty()) {valid=false;break;}
            for (U f:q.active)
                for (int h=0;h<3;++h) q.frozen[h]|=U(1<<((f>>(4*h))&15));
        }
        if (!valid) continue;
        for (int j=0;j<np;++j) {
            int *dst=result+(d*np+j)*(3+n);
            std::vector<std::vector<U>> current(n);
            int used=0;
            for (int step=0;step<3;++step) {
                int r=order[3*j+step];
                if (r<0 || r>=3 || (used&(1<<r))) return -4;
                used|=1<<r;
                std::vector<U> covers(n);
                for (int i=0;i<n;++i) {
                    if (step==0) covers[i]=rows[i].frozen[r];
                    else for (U f:current[i]) covers[i]|=U(1<<((f>>(4*r))&15));
                }
                int choice=first_choice(covers,bank,nb);
                if (choice<0) return -5;
                dst[r]=choice;
                U mask=bank[choice];
                for (int i=0;i<n;++i) {
                    auto& q=current[i];
                    if (step==0) {
                        for (U f:rows[i].active) if (mask & (1<<((f>>(4*r))&15))) q.push_back(f);
                    } else {
                        q.erase(std::remove_if(q.begin(),q.end(),
                            [=](U f){return !(mask & (1<<((f>>(4*r))&15)));}),q.end());
                    }
                    if (q.empty()) return -6;
                }
            }
            for (int i=0;i<n;++i) {
                auto& q=current[i];
                dst[3+i]=*std::min_element(q.begin(),q.end());
                totals[(d*np+j)*n+i]=uint32_t(q.size());
            }
            ++successes;
        }
    }
    return successes;
}
