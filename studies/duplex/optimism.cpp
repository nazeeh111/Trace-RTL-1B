// Admissible completion filter. Relax all remaining controls and allow
// EACH clause a different expression. Any infeasible clause then rules
// out this prefix for every legal shared expression. No learned values.
#include "residual.cpp"

namespace {
constexpr int Budget3=17;
struct Possible {
    Clause whole[Budget3+1];
    Clause top[Budget3+1][6];
    Clause other[Budget3+1][6][256];
    Possible(){
        for(int c=0;c<=Budget3;c++){
            for(int k=0;k<And;k++)whole[c].merge(literal(k));
            for(int j=0;j<6;j++){
                int rem=c-fee_of[j/2];
                if(rem<0)continue;
                for(int t=0;t<=rem;t++){
                    each(whole[t],[&](int x){top[c][j].merge(other[rem-t][j][x]);});
                }
                whole[c].merge(top[c][j]);
            }
            for(int x=0;x<256;x++){
                each(whole[c],[&](int y){
                    set(other[c][0][x],x&y);
                    set(other[c][1][x],255^(x&y));
                    set(other[c][2][x],x^y);
                    set(other[c][3][x],255^x^y);
                });
                for(int t=0;t<=c;t++)each(whole[t],[&](int y){
                    each(whole[c-t],[&](int z){
                        int f=(x&z)|(~x&y);
                        set(other[c][4][x],f);
                        set(other[c][5][x],255^f);
                    });
                });
            }
        }
    }
    bool intersects(const Clause& v,const Clause* req,int m)const{
        if(v.full())return true;
        for(int j=0;j<m;j++)if(!hits(v,req[j]))return false;
        return true;
    }
    bool fits(const Machine3& a)const{
        if(a.done)return true;
        int c=a.budget-a.cost;
        if(!intersects(whole[c],a.current,a.size))return false;
        // Try tail enumeration only when there is no room for another
        // gate. Give up after 40 nodes. A timeout keeps the branch.
        if(c<3){int fuel=40;return tail(a,fuel);}
        // Each unfilled sibling gets the entire spare budget. The
        // overestimate buys a cheap diagnostic at every ancestor.
        Clause frontier=whole[c];
        for(int j=a.height-1;j>=0;j--){
            const Node& n=a.stack[j];
            Clause result{};
            if(!n.n){
                each(frontier,[&](int x){result.merge(other[c][n.op-And][x]);});
            }else{
                Node copy=n;
                copy.args[n.n]=frontier;
                if(n.n==1&&n.op>=Mux)copy.args[2]=whole[c];
                result=copy.evaluate();
            }
            if(!intersects(result,n.need,a.size))return false;
            frontier=result;
        }
        return true;
    }
    bool tail(const Machine3& a,int& fuel)const{
        if(a.done||--fuel<0)return true;
        for(int k=0;k<And;k++){
            if(k==6&&a.pins==a.pincap)continue;
            if(!intersects(literal(k),a.current,a.size))continue;
            Machine3 child=a;
            if(child.push(k)&&tail(child,fuel))return true;
        }
        return false;
    }
};
const Possible bound;
}

extern "C" int optimistic3(int n,int m,int stride,int price,int pins,
         const Clause* goals,const B* symbols,M* choices){
    if(n<1||m<1||m>MaxClauses||stride<0||stride>MaxSteps||price>Budget3)return -1;
    for(int i=0;i<n;i++){
        if(!choices[i]||choices[i]==(1u<<Stop))continue;
        Machine3 a{};
        if(!a.begin(goals+i*m,m,price,pins))return -1;
        for(int j=0;j<stride;j++)if(!a.push(symbols[i*stride+j]))return i;
        for(int k=0;k<Stop;k++)if((choices[i]>>k)&1){
            if(k>=And&&!bound.intersects(bound.top[price-a.cost][k-And],a.current,a.size)){
                choices[i]&=~(1u<<k);
                continue;
            }
            Machine3 child=a;
            if(!child.push(k)||!bound.fits(child))choices[i]&=~(1u<<k);
        }
    }
    return n;
}

