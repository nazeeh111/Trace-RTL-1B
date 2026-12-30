// Rank live transitions by the regret of this decision within its
// sibling set. The zero-scale control must replay packed256 exactly.
// Only proposals are affected. Completion and reconstruction stay in
// the classical solver, including its bounded-search limitations.
#include "scout.cpp"

namespace {
struct Filter {
    alignas(32) J w[F][H];
    J last[H],bias[H],act_div,out_div;
    bool load(const J *p) {
        for(int j=0;j<F;j++)for(int k=0;k<H;k++) {
            w[j][k]=*p++;
            if(w[j][k]<-127||w[j][k]>127)return false;
        }
        for(int k=0;k<H;k++) {
            bias[k]=*p++;
            if(bias[k]<-1048576||bias[k]>1048576)return false;
        }
        for(int k=0;k<H;k++) {
            last[k]=*p++;
            if(last[k]<-127||last[k]>127)return false;
        }
        act_div=*p++;
        out_div=*p;
        return act_div>=1&&act_div<=65536&&out_div>=1&&out_div<=65536;
    }
    int predict(const I *x) const {
        alignas(32) J z[H];
        std::copy_n(bias,H,z);
        for(int j=0;j<F;j++)
            for(int k=0;k<H;k++)z[k]+=int(x[j])*w[j][k];
        J score=0;
        for(int k=0;k<H;k++) {
            auto a=std::clamp((z[k]+act_div/2)/act_div,0,127);
            score+=last[k]*a;
        }
        // Fixed point in sixty-fourths of one natural log unit.
        return std::clamp(score/out_div,-4096,4096);
    }
};

struct Guided:View {
    int strength=0,percent=0,keep=0,root_mix=0;
    int debt[WIDTH]{};
    std::vector<int> regret;
    U* billing;
    const J *prior;
    const Filter *model;
    void plan() {
        ans[0]=-1;
        finish(pool[0],0);
        int stop=limit;
        for(int t=0;t<stop&&length;t++) {
            if(ng>=0)stop=std::min(stop,ng+1);
            next.clear();
            for(int j=0;j<length;j++)grow(j,t);
            if(t+1>=stop)break;
            int cap=std::min(int(next.size()),width*10);
            // A cap of zero scores all candidates. Positive values
            // specify the number of beam widths admitted by the
            // deterministic prefilter. Retain a complete control path.
            if((strength||(!t&&root_mix))&&keep>0&&int(next.size())>keep*width) {
                int k=std::max(cap,keep*width);
                std::partial_sort(next.begin(),next.begin()+k,next.end());
                next.resize(k);
            }
            bool has_root=!t&&root_mix;
            bool enabled=strength||has_root;
            int maxv[WIDTH];
            if(enabled) {
                std::fill_n(maxv,length,-1000000);
                regret.resize(next.size());
                for(size_t j=0;j<next.size();j++) {
                    const auto& h=next[j];
                    int y=0;
                    if(strength) {
                        Obs x;
                        encode(h,x);
                        y=model->predict(x.data())*strength;
                        billing[0]++;
                    }
                    if(has_root) {
                        int y0=prior[address(h)];
                        y+=root_mix*std::clamp(y0,-4096,4096);
                        billing[1]++;
                    }
                    maxv[h.src]=std::max(maxv[h.src],y);
                    regret[j]=y;
                }
                for(size_t j=0;j<next.size();j++) {
                    auto& h=next[j];
                    // The integer replaces a transient rank, never the
                    // cost in a completed circuit or a measured report.
                    int delta=maxv[h.src]-regret[j];
                    int trail=std::min(4000000,delta+debt[h.src]*percent/100);
                    h.rank=h.rank*64+trail;
                }
            }
            std::partial_sort(next.begin(),next.begin()+cap,next.end());
            seen.clear();
            int took=0;
            int grades[WIDTH]{};
            for(int i=0;i<cap&&took<width;i++) {
                const auto& h=next[i];
                if(!seen.insert(h.hash).second)continue;
                born[took]=apply(h,t);
                if(enabled&&percent) {
                    // division of the score from the base rank is not
                    // reversible. Recalculate only for admitted children.
                    int s=0;
                    if(strength) {
                        Obs x;
                        encode(h,x);
                        s=model->predict(x.data())*strength;
                        billing[0]++;
                    }
                    if(has_root) {
                        s+=root_mix*std::clamp(prior[address(h)],-4096,4096);
                        billing[1]++;
                    }
                    grades[took]=std::min(4000000,maxv[h.src]-s+debt[h.src]*percent/100);
                }
                took++;
            }
            tally[3]+=took;
            std::copy_n(born.begin(),took,pool.begin());
            std::copy_n(grades,took,debt);
            length=took;
        }
    }
};
}

extern "C" int price_steps(int count,const I *x,const J *weights,J *y) {
    if(count<1||!x||!weights||!y)return -1;
    Filter f;
    if(!f.load(weights))return -2;
    for(int i=0;i<count;i++)y[i]=f.predict(x+i*F);
    return 1;
}

extern "C" int search_steps(int batch,int n,int limit,int width,int mode,
        int strength,int percent,int keep,int root_mix,const U* src,const J *weights,
        const J* prior,J* answer,U* counts) {
    if(batch<1||batch>4096||n<2||n>MAX||limit<1||limit>DEPTH||width<1||width>WIDTH||
       (mode!=0&&mode!=1)||strength < -96||strength>96||root_mix < -96||root_mix>96||
       percent<0||percent>100||keep<0||keep>128||!src||!weights||!prior||!answer||!counts)return -1;
    Filter f;
    if(!f.load(weights))return -2;
    for(int i=0;i<batch;i++) {
        Guided q;
        q.n=n;q.width=width;q.mode=mode;q.limit=limit;
        q.strength=strength;q.percent=percent;q.keep=keep;q.root_mix=root_mix;
        q.model=&f;q.prior=prior;
        q.ans=answer;q.tally=counts;q.billing=counts+5;
        int ok=q.prepare(src);
        if(ok<0)return -3;
        if(ok)q.plan();
        else q.ans[0]=-1;
        src+=4*(n+4);
        prior+=n*(n-1)*10;
        answer+=4+3*DEPTH;
        counts+=7;
    }
    return 1;
}
