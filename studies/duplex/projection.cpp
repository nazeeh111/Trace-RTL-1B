// A prefix interpreter for shared programmable two-output DAGs.
// A pin setting is scalar for a complete 8-entry truth table. Retain
// the SAME setting in earlier wires, the finished carry and both outputs.
#include "hinge.cpp"

namespace {
constexpr int Pin=14,Wire=15,FirstGate=Wire+2*Q;
constexpr int BeginDag=FirstGate+2*K,EndDag=BeginDag+1;
constexpr int MaxDag=3*K+3,WidthDag=8;
struct FrameDag {
    int op=0,n=0;
    B args[3]={};
    int arity()const{return op>=12?3:2;}
};
struct Possibility {
    int zero,one;
    // The next expression occupies child n. Earlier siblings have
    // concrete values. Later siblings can supply arbitrary truth tables.
    void up(int op,int n,int a,int b){
        if(op<10){
            if(!n)zero=255;
            else {zero|=a^255;one&=a;}
        }else if(op<12){
            if(!n){zero=one=255;}
            else{
                int temp=(zero&~a)|(one&a);
                one=(one&~a)|(zero&a);zero=temp;
            }
        }else{
            if(!n){zero=one=255;}
            else if(n==1){zero|=a;one|=a;}
            else{zero=(zero&a)|((b^255)&~a);one=(one&a)|(b&~a);}
        }
        if(op&1)std::swap(zero,one);
    }
    int bad(int ones,int care)const{return ((ones&~one)|(~ones&~zero))&care;}
};
struct Dag {
    FrameDag stack[K];
    int depth=0,pins=0,gates=0,ended=0,cost=0,length=0;
    B outlets[2]={};
    Gate nodes[K];
    void metadata(B* v)const{
        v[0]=ended;
        v[1]=depth?stack[depth-1].op:BeginDag;
        v[2]=depth?stack[depth-1].n:ended;
        v[3]=depth;
        v[4]=pins;
        v[5]=gates;
        v[6]=cost;
        v[7]=length;
    }
    bool append(int t){
        if(ended==2||t<0||t>=BeginDag||length>=MaxDag-1)return false;
        length++;
        B lit;
        if(t<8)lit=t;
        else if(t<Pin){
            if(gates+depth>=K)return false;
            cost+=charges[(t-8)/2];
            stack[depth++]={t,0,{0,0,0}};
            return true;
        }else if(t==Pin){
            if(pins>=Q)return false;
            lit=2*(4+pins++);
        }else if(t<FirstGate){
            if(t>=Wire+2*pins)return false;
            lit=t-Wire+8;
        }else{
            if(t>=FirstGate+2*gates)return false;
            lit=t-FirstGate+2*(4+Q);
        }
        while(depth){
            FrameDag& f=stack[depth-1];
            f.args[f.n++]=lit;
            if(f.n<f.arity())return true;
            if(gates>=K)return false;
            nodes[gates]={B((f.op-8)/2),f.args[0],f.args[1],f.args[2]};
            lit=2*(4+Q+gates++)+(f.op&1);
            --depth;
        }
        outlets[ended++]=lit;
        return true;
    }

    void domains(const Rule* r,int m,U* flags)const{
        constexpr int Base=4+Q;
        std::fill_n(flags,EndDag+1,0);
        // Bits 0..34 denote non-inverted signals. Two separate words
        // represent each polarity so this works at the full gate cap.
        U available=(U(1)<<(4+pins))-1;
        available|=((U(1)<<gates)-1)<<Base;
        U yes[modes]={},no[modes]={},extend=0,canpin=0;
        int words=1<<pins;
        for(int word=0;word<words;word++){
            B value[H]={0,170,204,240};
            for(int k=0;k<pins;k++)value[4+k]=(word>>k)&1?255:0;
            auto get=[&](int v){return value[v>>1]^(v&1?255:0);};
            for(int j=0;j<gates;j++){
                Gate t=nodes[j];
                int x=get(t.a),y=get(t.b);
                value[Base+j]=t.k==0?(x&y):t.k==1?(x^y):((~x&y)|(x&get(t.c)));
            }
            int carry=ended?get(outlets[0]):0;
            if(ended==2){
                int pair=(carry<<8)|get(outlets[1]);
                for(int j=0;j<m;j++)for(int h=0;h<r[j].count;h++){
                    if(!r[j].c[h].bad(pair)){flags[EndDag]|=U(1)<<j;break;}
                }
                continue;
            }
            Possibility low{255,0},high{0,255};
            for(int j=depth-1;j>=0;j--){
                auto& f=stack[j];
                int a=get(f.args[0]),b=get(f.args[1]);
                low.up(f.op,f.n,a,b);
                high.up(f.op,f.n,a,b);
            }
            U rows[8]={};
            U left=available;
            while(left){
                int k=__builtin_ctzll(left);left&=left-1;
                int bits=value[k];
                while(bits){
                    int j=__builtin_ctz(bits);bits&=bits-1;rows[j]|=U(1)<<k;
                }
            }
            int shift=ended?0:8;
            for(int j=0;j<m;j++){
                if((yes[j]&no[j])==available)continue;
                U mask=U(1)<<j;
                for(int h=0;h<r[j].count;h++){
                    Term t=r[j].c[h];
                    if(ended&&((carry^(t.target>>8))&(t.care>>8)))continue;
                    int must1=low.bad(t.target>>shift,(t.care>>shift)&255);
                    int must0=high.bad(t.target>>shift,(t.care>>shift)&255);
                    if(must1&must0)continue;
                    extend|=mask;
                    if(!must0||!must1)canpin|=mask;
                    U pos=available,neg=available;
                    while(must1){
                        int row=__builtin_ctz(must1);must1&=must1-1;
                        pos&=rows[row];neg&=~rows[row];
                    }
                    while(must0){
                        int row=__builtin_ctz(must0);must0&=must0-1;
                        pos&=~rows[row];neg&=rows[row];
                    }
                    yes[j]|=pos;no[j]|=neg;
                }
            }
        }
        if(ended==2)return;
        if(gates+depth<K)for(int t=8;t<Pin;t++)flags[t]=extend;
        if(pins<Q)flags[Pin]=canpin;
        U used=available;
        while(used){
            int k=__builtin_ctzll(used);used&=used-1;
            int t=k<4?2*k:(k<Base?Wire+2*(k-4):FirstGate+2*(k-Base));
            for(int j=0;j<m;j++){
                flags[t]|=((yes[j]>>k)&1)<<j;
                flags[t+1]|=((no[j]>>k)&1)<<j;
            }
        }
    }
};
}

extern "C" int frontier_dag(int n,int m,int steps,int traces,const B* profile,const B* paths,
                         B* state,U* hits){
    if(n<1||m<1||m>modes||steps<0||steps>MaxDag||traces<0||traces>1)return -1;
    Rule r[modes];
    for(int j=0;j<m;j++)r[j].make(profile[2*j],profile[2*j+1]);
    auto observe=[&](const Dag& a,int idx){
        a.metadata(state+WidthDag*idx);
        a.domains(r,m,hits+(EndDag+1)*idx);
    };
    for(int i=0;i<n;i++){
        Dag a{};
        for(int j=0;j<steps;j++){
            int idx=i*steps+j,t=paths[idx];
            if(traces)observe(a,idx);
            if(t==EndDag&&a.ended==2)continue;
            if(!a.append(t))return i;
        }
        if(!traces)observe(a,i);
    }
    return n;
}

