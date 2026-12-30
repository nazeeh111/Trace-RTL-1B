// Propagate relational obligations through a partially written formula.
// A scalar pin belongs to one leaf. Consequently two siblings can set
// their pins independently, even though a single pin is shared by every
// row of an instruction. No interleaving of rows from different settings.
#include "trident.cpp"

namespace {
constexpr int MaxSteps=24, MaxClauses=12, MaxDepth=10, Attrs=8;
constexpr int And=9, Xor=11, Mux=13, Stop=15, Start=16;
constexpr int fee_of[]={3,6,7};
constexpr int val[]={170,85,204,51,240,15,0,0,255};
const Clause wildcard{{~U(0),~U(0),~U(0),~U(0)}};
const Clause no_language{};
inline void set(Clause& c,int z){c.f[z/64]|=U(1)<<(z%64);}
inline bool has(const Clause& c,int z){return (c.f[z/64]>>(z%64))&1;}
template<class F>
inline void each(const Clause& c,const F& fn){
    for(int i=0;i<4;i++){
        U t=c.f[i];
        while(t){fn(i*64+__builtin_ctzll(t));t&=t-1;}
    }
}
inline Clause literal(int token){
    Clause c{};
    set(c,val[token]);
    if(token==6)set(c,255);
    return c;
}
struct Node {
    int op=0,n=0;
    Clause args[3];
    Clause need[MaxClauses];
    int arity()const{return op>=Mux?3:2;}
    int inverse()const{return ((op-And)&1)*255;}
    Clause evaluate()const{
        Clause y{};
        int inv=inverse();
        each(args[0],[&](int x){
            each(args[1],[&](int z){
                if(op>=Mux)each(args[2],[&](int a){set(y,((x&a)|(~x&z))^inv);});
                else set(y,(op<Xor?x&z:x^z)^inv);
            });
        });
        return y;
    }
    Clause residual(const Clause& target)const{
        if(!target.any())return no_language;
        if(target.full()||(!n&&op>=Xor))return wildcard;
        Clause d{};
        each(target,[&](int f){
            if(d.full())return;
            int y=f^inverse();
            if(!n){d.merge(logic.match[0][y]);return;}
            each(args[0],[&](int x){
                if(op<Xor){
                    if(!(y&~x))d.merge(logic.match[x&~y][y]);
                }else if(op<Mux)set(d,x^y);
                else if(n==1){
                    // Low branch required exactly where selector is zero.
                    int low=x^255;
                    d.merge(logic.match[low&~y][low&y]);
                }else{
                    // A selector and low branch must be jointly compatible
                    // with one and the same complete requested function.
                    if(hits(args[1],logic.match[(x^255)&~y][(x^255)&y]))
                        d.merge(logic.match[x&~y][x&y]);
                }
            });
        });
        return d;
    }
};
struct Machine3 {
    int size=0,cost=0,pins=0,steps=0,height=0;
    int budget=0,pincap=0;
    bool done=false;
    Clause answer;
    Node stack[MaxDepth+1];
    Clause current[MaxClauses];
    bool begin(const Clause* goals,int m,int room,int cap){
        budget=room;pincap=cap;
        if(budget<0||budget>26||cap<0||cap>8||m<1||m>MaxClauses)return false;
        for(int i=0;i<m;i++)if(goals[i].any())current[size++]=goals[i];
        return size>0;
    }
    unsigned options(B* attributes,B* support,bool semantic) const{
        auto head=height?stack+height-1:nullptr;
        int n=head?head->n:0;
        attributes[0]=head?head->op:Start;
        attributes[1]=n;
        attributes[2]=height;
        attributes[3]=cost;
        attributes[4]=pins;
        attributes[5]=steps;
        attributes[6]=head&&n?std::min(head->args[0].count(),255):0;
        attributes[7]=head&&n>1?std::min(head->args[1].count(),255):0;
        std::fill(support,support+256,0);
        if(done)return 1u<<Stop;
        unsigned allowed=0;
        for(int k=0;k<And;k++)if(k!=6||pins<pincap){
            Clause x=literal(k);
            bool valid=true;
            if(semantic)for(int j=0;j<size;j++)if(!hits(x,current[j])){valid=false;break;}
            allowed|=unsigned(valid)<<k;
        }
        for(int k=And;k<Stop;k++)if(height<MaxDepth&&cost+fee_of[(k-And)/2]<=budget)
            allowed|=1u<<k;
        // A vector of weighted compatibility counts. Small clauses put
        // more pressure on a particular function than unconstrained ones.
        for(int j=0;j<size;j++){
            const auto& q=current[j];
            if(!q.any()||q.full())continue;
            int w=13-(31-__builtin_clz(q.count()));
            each(q,[&](int f){support[f]+=w;});
        }
        return allowed;
    }
    bool push(int sym){
        if(done||sym<0||sym>=Stop||steps>=MaxSteps)return false;
        steps++;
        if(sym>=And){
            if(height==MaxDepth)return false;
            cost+=fee_of[(sym-And)/2];
            if(cost>budget)return false;
            Node& x=stack[height++];
            x.op=sym;x.n=0;
            for(int i=0;i<size;i++){
                x.need[i]=current[i];
                current[i]=x.residual(x.need[i]);
            }
            return true;
        }
        pins+=sym==6;
        if(pins>pincap)return false;
        Clause last=literal(sym);
        while(height){
            Node& x=stack[height-1];
            x.args[x.n++]=last;
            if(x.n<x.arity()){
                for(int i=0;i<size;i++)current[i]=x.residual(x.need[i]);
                return true;
            }
            last=x.evaluate();
            height--;
        }
        done=true;
        answer=last;
        return true;
    }
};
} // namespace

// For training, require a complete valid program and return the true
// next-symbol set and proof frontier at every teacher-forced step.
extern "C" int traces3(int n,int m,int stride,int price,int pins,
         const Clause* goals,const B* labels,B* state,B* semantic,M* options,Clause* observed){
    if(n<1||m<1||m>MaxClauses||stride<1||stride>MaxSteps)return -1;
    for(int i=0;i<n;i++){
        Machine3 a{};
        if(!a.begin(goals+i*m,m,price,pins))return -1;
        for(int j=0;j<stride;j++){
            int idx=i*stride+j;
            int token=labels[idx];
            options[idx]=a.options(state+idx*Attrs,semantic+idx*256,true);
            if(token>Stop||!((options[idx]>>token)&1))return i;
            if(token!=Stop&&!a.push(token))return i;
        }
        if(!a.done)return i;
        observed[i]=a.answer;
    }
    return n;
}

// Recompute a short prefix rather than sharing mutable pointers with
// the decoder. For blind generation, a truth mask is never enforced.
extern "C" int observe3(int n,int m,int stride,int price,int pins,int blind,
         const Clause* goals,const B* symbols,B* state,B* semantic,M* choices,Clause* observed){
    if(n<1||m<1||m>MaxClauses||stride<0||stride>MaxSteps)return -1;
    for(int i=0;i<n;i++){
        Machine3 a{};
        if(!a.begin(goals+i*m,m,price,pins))return -1;
        for(int j=0;j<stride;j++){
            int k=symbols[i*stride+j];
            if(k==Stop&&a.done)continue;
            if(!a.push(k))return i;
        }
        choices[i]=a.options(state+i*Attrs,semantic+i*256,!blind);
        observed[i]=a.done?a.answer:no_language;
    }
    return n;
}

extern "C" int invert3(int op,int n,const Clause* earlier,const Clause* query,Clause* answer){
    Node z{};
    if(op<And||op>=Stop)return 0;
    z.op=op;
    if(n<0||n>=z.arity())return 0;
    z.n=n;
    for(int i=0;i<n;i++)if(!earlier[i].any())return 0;else z.args[i]=earlier[i];
    if(!query->any())return 0;
    *answer=z.residual(*query);
    return 1;
}
